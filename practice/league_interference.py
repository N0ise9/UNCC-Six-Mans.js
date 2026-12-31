"""Confirm unforced touches that take a clear goal away from the attacking team."""
import torch

from gpu_match import HZ


class Interference:
    def __init__(self, f):
        self.size = f.c // 2
        self.crossing = f.scores.new_full((f.n, 1), 4., dtype=torch.float32)
        self.pending = torch.zeros_like(f.touched, dtype=torch.int32)

    def reset(self):
        self.crossing.fill_(4.)
        self.pending.zero_()

    @staticmethod
    def arrival(forecast, t):
        # The shared physics path includes spin and bounces. Exclude marginal
        # calls near the posts or crossbar. Four seconds means no clear goal.
        path, _, goal = forecast[:3]
        central = goal & (t <= 1.) & (path[..., 0].abs() < 650.) & (path[..., 2] < 460.)
        return torch.where(central, t, 4.).amin(-1, keepdim=True)

    def step(self, f, x, active, collision, gap, previous, would_score, scoring, coast,
             forecast, t, initial=None):
        # A rollout boundary is not a match boundary. A replay handover can
        # open mid-flight, in which case the first observation supplies both
        # the actual incoming path and the defense's pre-touch intercept.
        arrival = self.crossing if initial is None else initial
        rival = 3.*x[..., 21] + 4.*x[..., 25]
        nearby = ((gap < 450.) & ~f.cars[..., 18].bool()).view(f.n, 2, self.size).any(-1)
        pressure = nearby.flip(-1).repeat_interleave(self.size, -1)
        open_net = (arrival <= 1.) & (rival > arrival+.20) & ~pressure
        touch = f.touched.bool()
        hits = touch.sum(-1, keepdim=True)
        solo = touch & (hits == 1)
        impulse = (f.ball[:, 3:6]-coast[:, 3:6]).norm(dim=-1, keepdim=True)
        # Require agreement between the original shot and a second projection
        # retaining its speed and spin at the new position. Never charge for
        # a shot which still scores via a different path.
        attacking = (previous & would_score).repeat_interleave(self.size, -1)
        changed = solo & attacking & open_net & (impulse > 180.)
        self.pending.masked_fill_(changed, HZ)

        # Give the play its entire original scoring window to recover. A
        # renewed shot, pass reception, contest or restart cancels the debit.
        # Follow-through by the same car cannot shift blame to its teammates.
        other = (hits > 0) & ~solo
        cancel = ~active | collision | other | scoring.any(-1, keepdim=True)
        self.pending.masked_fill_(cancel, 0)
        waiting = self.pending > 0
        debit = -.15*(self.pending == 1)
        self.pending.sub_(1).clamp_min_(0)
        self.crossing.copy_(self.arrival(forecast, t))
        return waiting, debit
