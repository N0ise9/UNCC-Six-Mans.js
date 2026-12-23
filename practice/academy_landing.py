"""Recovery-specific controls learned from verified practice flights."""
from math import pi

import numpy as np
import torch
from torch import nn

from academy_feedback import requirements
from neural_features import LEGACY_WIDTH, OBJECTIVES


FAMILY, TASK = OBJECTIVES["recovery"]


def _angles(states):
    # Local pitch, angle to horizontal momentum and roll, with their rates.
    x = states[:, LEGACY_WIDTH:]
    angle = x[:, [13, 12, 14]] * np.array([pi/2, pi, pi])
    rate = np.column_stack((x[:, 15], states[:, 33], x[:, 16])) * 6
    return np.stack((angle, rate), axis=-1)


def _flight(states):
    """Project a possible crossing of the ball's lane using current motion alone."""
    z, vz = states[:, 21]*5200, states[:, 24]*2300
    t = (vz + np.sqrt(vz**2 + 1300*np.maximum(0., z-160.))) / 650.
    offset = states[:, 9:11]*5200
    relative = states[:, 12:14]*6000 - states[:, 22:24]*2300
    delta = offset + relative*t[:, None]
    forward = states[:, 25:27]
    ahead = (forward * offset).sum(axis=1)
    gap = np.hypot(delta[:, 0], delta[:, 1])
    pitch = np.abs(states[:, LEGACY_WIDTH+13])*pi/2
    roll = np.abs(states[:, LEGACY_WIDTH+14])*pi
    spin = np.hypot(states[:, 31], states[:, 32])*6
    return np.column_stack((t, z/600, ahead/1000, gap/300, delta/300, roll*3, pitch*3,
                            spin/2, states[:, 34], states[:, 30])).clip(-2., 2.)


class Landing(nn.Module):
    """Learn air-axis response and when a burn improves the landing trajectory."""

    def __init__(self):
        super().__init__()
        # Constructing missing weights for a legacy model must not change
        # initialization of any other part of the policy.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(534)
            self.boost = nn.Sequential(nn.Linear(11, 24), nn.SiLU(), nn.Linear(24, 16),
                                       nn.SiLU(), nn.Linear(16, 1))
        self.register_buffer("moments", torch.zeros(3, 3, 3, dtype=torch.float64))
        self.register_buffer("gains", torch.zeros(3, 2, dtype=torch.float64))
        self.register_buffer("evidence", torch.zeros(3, dtype=torch.long))

    def fit(self, demos, skill, stage, optimizer):
        """Only new demonstrations passing every current requirement can teach."""
        verified = [r for r in demos if r["success"] and all(requirements(
            skill, stage, r["error"], r["seconds"], r["efficiency"], r["stability"]).values())]
        if not verified:
            return
        states = np.concatenate([r["states"] for r in verified])
        actions = np.concatenate([r["actions"] for r in verified])
        mask = (states[:, FAMILY] > 0) & (states[:, TASK] > 0) & (states[:, 35] == 0)
        if not mask.any():
            return
        states, actions = states[mask], actions[mask]
        # Fit the unsaturated response. A full stick gives a bound on the
        # requested correction but conceals how far beyond it the target was.
        moments = self.moments.cpu().numpy() * .98
        gains = self.gains.cpu().numpy().copy()
        for i, design in enumerate(_angles(states).transpose(1, 0, 2)):
            target = actions[:, i+2] - 1.
            usable = (np.abs(target) > .005) & (np.abs(target) < .98)
            rows = np.column_stack((design[usable], target[usable]))
            moments[i] += rows.T @ rows
            if len(rows) and np.linalg.eigvalsh(moments[i, :2, :2])[0] > .1:
                gains[i] = np.linalg.solve(moments[i, :2, :2] + .01*np.eye(2), moments[i, :2, 2])
        self.moments.copy_(torch.from_numpy(moments))
        self.gains.copy_(torch.from_numpy(gains))

        device = self.evidence.device
        inputs = torch.as_tensor(_flight(states), device=device, dtype=torch.float32)
        targets = torch.as_tensor(actions[:, 6:7], device=device, dtype=torch.float32)
        # Short avoidance burns are rare compared with the coasting frames.
        weight = targets.new_tensor(4.)
        for _ in range(12):
            loss = nn.functional.binary_cross_entropy_with_logits(self.boost(inputs), targets, pos_weight=weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        positives = int(actions[:, 6].sum())
        self.evidence.add_(self.evidence.new_tensor([len(verified), positives, len(actions)-positives]))

    @torch.inference_mode()
    def apply_to(self, states, choices):
        # Called on the frozen CPU copy after local or batched GPU prediction.
        selected = (states[:, FAMILY] > 0) & (states[:, TASK] > 0) & (states[:, 35] == 0)
        if not selected.any():
            return choices
        rows = states[selected]
        result = choices.astype(np.float32, copy=True)
        gains = self.gains.numpy()
        angles = _angles(rows)
        response = (angles * gains).sum(axis=2).clip(-1., 1.)
        # Coast at level roll instead of chasing a tiny residual through zero.
        level = (np.abs(angles[:, 2, 0]) < .03) & (np.abs(angles[:, 2, 1]) < .45)
        response[level, 2] = 0.
        for axis in range(3):
            if gains[axis].any():
                result[selected, axis+2] = 1. + response[:, axis]
        flights, burns, coast = self.evidence.tolist()
        if flights >= 240 and min(burns, coast) >= 32:
            result[selected, 6] = (self.boost(torch.from_numpy(_flight(rows))).numpy()[:, 0] > 0)
        return result
