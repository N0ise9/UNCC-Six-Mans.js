"""Experimental ground policy. Offline only, separate from the v7 LAN driver."""
import torch
from torch import nn

from neural_features import POSITION, WIDTH
from neural_model import Agent


def guidance(rows):
    """Soft preferences for open runs, never substituted controller outputs.

    A committed carrier, aerial setup, challenge, kickoff or emergency keeps
    the original policy. For a route, prefer the selected pickup until it
    stops helping. Otherwise drive toward the intercept or supporting lane.
    """
    p = rows[:, POSITION]
    small, big = p[:, 25] < 0, p[:, 31] < 0
    pickup = small | big
    first = p[:, 0] > 0
    line = torch.where(first[:, None], p[:, 8:12], p[:, 14:18])
    line = torch.where(small[:, None], p[:, 20:24], line)
    line = torch.where(big[:, None], p[:, 26:30], line)
    forward, _, turn, gap = line.unbind(-1)
    speed = rows[:, 22:25].norm(dim=1)
    far = rows[:, 9:12].norm(dim=1) > 800/5200
    grounded = (rows[:, 35] > 0) & (rows[:, 36] == 0) & (rows[:, 21] < 45/5200)
    free = (grounded & far & (rows[:, 3] == 0) & (rows[:, 8] == 0) & (p[:, 19] == 0)
            & ((p[:, 13] < .25) | ~first) & (forward > .38) & (gap > 550/3200))
    active = grounded & (pickup | free)
    # A low tank while covering should last until the next challenge.
    rush = first | (gap > .59)
    burn = ((forward > .975) & (speed < .93) & (rows[:, 34] > 0)
            & torch.where(pickup, big & (gap > 500/3200) & (speed < .76),
                          rush & (first | (rows[:, 34] > .34)) & (gap > 750/3200)))
    return active, pickup, (turn > .35).long() - (turn < -.35).long(), burn


class NavigationAgent(Agent):
    """Learn the strength of route, speed and jump preferences from team returns."""
    uses_routes = True

    def __init__(self):
        super().__init__()
        self.navigation = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 5))
        nn.init.zeros_(self.navigation[-1].weight)
        nn.init.zeros_(self.navigation[-1].bias)

    @classmethod
    def from_baseline(cls, weights):
        model = cls()
        missing, extra = model.load_state_dict(weights, strict=False)
        if extra or set(missing) != {"navigation." + key for key in model.navigation.state_dict()}:
            raise ValueError("Expected an unmodified baseline controller")
        return model

    def forward(self, x):
        logits, values, future = super().forward(x)
        route = x[:, POSITION]
        prior = x[:, WIDTH + POSITION.start:WIDTH + POSITION.stop]
        active, pickup, steer, burn = guidance(x)
        # All effects enter the action distribution before sampling. The
        # same model supplies old probabilities, PPO updates and evaluation.
        tuning = self.navigation(torch.cat((route, prior), 1)).tanh()
        strength = active.float()
        throttle = strength * (1.5 + 2*tuning[:, 0])
        steering = strength * (1.8 + 2.5*pickup + 3*tuning[:, 1])
        jump = strength * (1.3 + 2*tuning[:, 2])
        boost = strength * torch.where(burn, 2.4 + 3*tuning[:, 3], -.6 + 1.5*tuning[:, 3])
        slide = strength * (1.2 + 2*tuning[:, 4])
        zero = torch.zeros_like(throttle)
        adjust = torch.stack((zero, zero, throttle,
                              steering*(steer < 0), steering*(steer == 0), steering*(steer > 0),
                              zero, zero, zero, zero, zero, zero, zero, zero, zero,
                              jump, zero, zero, zero, boost, zero, slide, zero, zero), dim=1)
        return logits + adjust.view(-1, 8, 3), values, future
