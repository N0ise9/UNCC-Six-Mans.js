"""Driving practice for the policy, outside the on-policy match samples.

The directional exercise only asks which way to turn on an open floor.
Actual game situations must first pass a separate simulated route check.
Neither source can issue commands, decide a match or supply critic labels.
"""
from math import pi

import torch

from gpu_observations import History, observe
from league_exploration import STEERING_UPDATES as WARM_UPDATES
from league_senses import DeviceSenses
from league_symmetry import reflect, symmetry_loss
from match_policy import BASE_WIDTH


WARM_STEPS = 5
ROUTE_INTERVAL = 5  # coprime to the three rotating modes


@torch.no_grad()
def directions(device, count=512):
    """Random free turns, including misses, hard turns and straightening out."""
    cars = torch.zeros(count, 2, 19, device=device)
    ball = cars.new_zeros(count, 9)
    previous = cars.new_zeros(count, 2, 8)
    cars[..., 2] = 17.
    cars[..., 14] = 1.
    cars[..., 15] = 33.
    cars[..., 16:18] = 1.
    cars[:, 1, 1] = 4050.
    cars[:, 1, 10] = -1.
    car = cars[:, 0]
    car[:, 0].uniform_(-1450, 1450)
    car[:, 1].uniform_(-2000, 600)
    car[:, 15].uniform_(0, 100)
    yaw, bearing, distance, speed = torch.rand(4, count, device=device).unbind(0)
    yaw = yaw*(2*pi)
    bearing = (bearing*2.-1.)*pi
    # Otherwise nearly every example asks for full lock. Also teach
    # releasing the wheel near alignment, from either previous input.
    bearing[::5].mul_(.25/pi)
    distance = distance*1550.+650.
    car[:, 9], car[:, 10] = yaw.cos(), yaw.sin()
    car[:, 3:5] = car[:, 9:11]*(speed*1600.)[:, None]
    previous[:, 0, 0] = 1.
    previous[:, 0, 1].uniform_(-1., 1.)
    ball[:, 0] = car[:, 0]+distance*(yaw+bearing).cos()
    ball[:, 1] = car[:, 1]+distance*(yaw+bearing).sin()
    ball[:, 2] = 93.
    x = observe(cars, ball, cars.new_zeros(count, 34), previous, history=History(cars))
    DeviceSenses(cars).write(x, cars, ball)
    return x[:, 0], (4.*bearing).clamp(-1., 1.)


def anchor_cost(x, old, new):
    """Retain every other anchor. Permit different direct steering in open play."""
    axes = torch.distributions.kl_divergence(old[0], new[0])
    buttons = torch.distributions.kl_divergence(old[1], new[1])
    relearn = ((x[:, 11] > .5) & (x[:, 13] == 0) & (x[:, 26] == 0)
               & (x[:, BASE_WIDTH+36] < .5) & (x[:, 2]*2050. < 65.))
    steer = torch.where(relearn, .05*axes[:, 1], axes[:, 1])
    return axes[:, 0]+steer+axes[:, 2:].sum(-1)+buttons.sum(-1)


class Steering:
    def __init__(self, actor, age, routes):
        self.steps = WARM_STEPS if age < WARM_UPDATES else 0
        self.x, self.target = directions(actor.driver.bias.device)
        self.routes = None
        if routes is not None and len(routes[0]):
            x, steer = routes
            self.routes = torch.cat((x, reflect(x))), torch.cat((steer, -steer))

    @staticmethod
    def error(model, x, target):
        return (1.1*model(x)[:, 1].tanh()-target).square().mean()

    def practice(self, model):
        # The league runs this exercise only during the steering warmup.
        loss = .35*self.error(model, self.x, self.target)
        if self.routes is not None:
            loss = loss + .25*min(1., len(self.routes[0])/32.)*self.error(model, *self.routes)
        return loss

    @torch.enable_grad()
    def warm(self, actor):
        """Short supervised updates inside the same rollback and KL check as PPO."""
        if not self.steps:
            return
        x = self.x
        with torch.no_grad():
            base = x
            if actor.legacy_parent:
                base = x.clone()
                base[:, 113:197] = 0.
            frozen = actor.driver._distribution(actor.parent(base))
        for _ in range(self.steps):
            actor.optimizer.zero_grad(set_to_none=True)
            current = actor.driver._distribution(actor.model(x))
            loss = (.8*(current[0].loc[:, 1]-self.target).square().mean()
                    + actor.anchor_weight*anchor_cost(x, frozen, current).mean()
                    + .08*symmetry_loss(actor.model, x))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.model.parameters(), .75, error_if_nonfinite=True)
            actor.optimizer.step()
