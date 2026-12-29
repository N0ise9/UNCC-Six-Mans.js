"""Temporally coherent exploration for the learner's ground controls only."""
import torch


class DriveTrials:
    """Carry part of one sampled choice through up to 0.4 s of open play.

    The first wider draw is a real policy action. Later draws still have
    their own likelihood and can correct it. The blend is a deterministic
    function of sampled actions only, independent of the network weights.
    Never use these trials in a frozen opponent, promotion test or LAN.
    """
    LENGTH = 6

    def __init__(self, cars):
        self.left = torch.zeros_like(cars[..., 0], dtype=torch.int32)
        self.choice = torch.zeros_like(cars[..., :2])

    def begin(self, x, driving, scale):
        far = (x[..., 15]*8200).square() + (x[..., 16]*10400).square() > 450**2
        free = (driving & (x[..., 11] > .5) & (x[..., 13] == 0) & (x[..., 14] == 0)
                & (x[..., 27] == 0) & far)
        self.left.masked_fill_(~free, 0)
        # At .24 about one in twenty eligible starts. The schedule can
        # increase both how often and how far to explore on a plateau.
        return free & (self.left == 0) & (torch.rand_like(x[..., 0]) < .21*scale)

    def apply(self, command, start, chosen, demo):
        allowed = ~(chosen | demo.bool() | command[..., 5].bool())
        self.left.masked_fill_(start, self.LENGTH).masked_fill_(~allowed, 0)
        self.choice.copy_(torch.where(start[..., None], command[..., :2], self.choice))
        return self._blend(command, self.left > 0)

    def _blend(self, command, active):
        weight = active.float() * (.35 + .3*self.left/self.LENGTH)
        result = command.clone()
        # A hard countersteer, braking or acceleration can override the
        # blend immediately. All analog endpoints remain reachable.
        direct = command[..., :2]
        blend = weight[..., None]*((1.-direct.abs())*10.).clamp(0., 1.)
        result[..., :2] = torch.lerp(direct, self.choice, blend)
        return result

    def midpoint(self, command, enabled, cars, touched):
        stop = (~enabled | (cars[..., 16] < .5) | touched.bool().any(-1, keepdim=True)
                | command[..., 5].bool())
        self.left.masked_fill_(stop, 0)
        result = self._blend(command, self.left > 0)
        self.left.sub_(1).clamp_min_(0)
        return result
