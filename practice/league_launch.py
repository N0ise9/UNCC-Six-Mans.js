"""Exercise the approved kickoff handoff on competitive-only fields.

The sampled cars remain fully autonomous. Only a supported taker can
supply a demonstration, and only after making an actual kickoff contact.
"""
import torch
from torch.nn import functional as F

from league_design_lessons import joint_raw, control_loss
from match_moves import SPAWNS, STATE, STEPS
from match_freedom import _parameters


class Launch:
    def __init__(self, moves, cleared, sides, size, *, mirror=False):
        device = sides.device
        self.lines = torch.tensor(SPAWNS, device=device)
        self.launches, _, _, self.w1, self.b1, self.w2, self.b2 = (
            torch.as_tensor(a, device=device, dtype=torch.float32) for a in moves)
        self.allowed = torch.empty_like(self.lines, dtype=torch.bool)
        self.set_allowed(cleared)
        # Use only the all-competitive fields. One team faces the saved
        # launch and the other takes it. Alternate colors on every restart.
        self.fields = sides.all(1)
        # The last competitive field is recorded for Brain. Use the same
        # kickoff handoff for both teams there as in the LAN learner.
        self.mirror = torch.zeros_like(self.fields)
        if mirror:
            self.mirror[-1] = True
        self.color = torch.arange(len(sides), device=device) % 2
        self.team = torch.arange(size*2, device=device)//size
        self.epsilon = self.launches.new_tensor([.02, .02, .002, .002, .002])
        self.row = torch.zeros((len(sides), size*2), device=device, dtype=torch.long)
        self.index = self.row.clone()
        self.fresh = torch.ones_like(self.fields)

    def set_allowed(self, cleared):
        self.allowed.copy_(self.allowed.new_tensor([not (cleared & (1 << i)) for i in range(len(SPAWNS))]))

    def reset(self):
        self.index.zero_()
        self.fresh.fill_(True)
        self.color.copy_(torch.arange(len(self.fields), device=self.fields.device) % 2)

    def command(self, x, opening, proposed):
        # Match Sequence.propose/choose on the main tick. A rejected or
        # finished launch cannot restart until a new kickoff.
        initial = self.fresh[:, None]
        line = (x[..., :1]*4100.).round()
        gap, row = (line-self.lines).abs().min(-1)
        take = (self.fields[:, None] & (self.mirror[:, None] | (self.color[:, None] == self.team)) & (opening == 0)
                & (gap <= 64) & (x[..., 3:6].norm(dim=-1)*2300. <= 300.) & self.allowed[row])
        self.row.copy_(torch.where(initial, row, self.row))
        index = torch.where(initial, torch.where(take, 0, STEPS), self.index)
        base = self.launches[self.row, index.clamp_max(STEPS-1)]
        phase = torch.stack((torch.ones_like(index), index/STEPS, index > 0), -1)
        obs = torch.cat((x[..., :STATE], base, phase), -1)
        out = F.linear(F.linear(obs, self.w1, self.b1).tanh(), self.w2, self.b2)
        using = (self.fields[:, None] & (index < STEPS) & x[..., 13].bool()
                 & base.bool().any(-1) & (out[..., 13] >= -5.5))
        self.index.copy_(torch.where(using, index+1, STEPS))
        mean, _, shift = _parameters(out, torch.tanh)
        full = mean.sign()*((mean.abs()-.85)/.15).clamp(0., 1.)
        adjustment = self.epsilon*mean+(1.-self.epsilon)*full
        axes = base[..., :5]
        moved = (axes+adjustment*(1.+axes.abs())).clamp(-1., 1.)
        command = torch.cat((moved, base[..., 5:] != (shift >= 8.)), -1)
        return torch.where(using[..., None], command, proposed), using

    def advance(self, restart):
        self.fresh.copy_(restart)
        self.color.copy_(torch.where(restart, 1-self.color, self.color))


def rehearse(student, rows, evidence):
    # Trace the current contact back through uninterrupted assisted
    # commands. Never teach the rival's success or a missed launch.
    assisted, hits, direct = torch.stack(evidence).unbind(-1)
    tick = torch.arange(len(rows), device=hits.device)[:, None]
    def next_tick(mask):
        return torch.where(mask, tick, len(rows)).flip(0).cummin(0).values.flip(0)
    successful = next_tick(hits) < next_tick(~assisted)
    times, cars = successful.nonzero(as_tuple=True)
    stats = dict(assistedKickoffHits=int(hits.sum()), directKickoffHits=int(direct.sum()),
                 kickoffCommands=0)
    if not len(cars):
        return stats
    pick = torch.arange(min(192, len(cars)), device=hits.device)*len(cars)//min(192, len(cars))
    times, cars = times[pick], cars[pick]
    # Avoid materializing a second copy of the 576-car rollout.
    def gather(name):
        selected, inverse = torch.unique(cars, return_inverse=True)
        return torch.stack([getattr(r, name).index_select(0, selected) for r in rows])[times, inverse]
    x, past, command = gather("x"), gather("past"), gather("a")
    student.check_fit()
    raw, hidden = student.model(x, past)
    fitted = joint_raw(student.model, hidden, raw, command[:, 5:])
    loss = control_loss(fitted, command, student.bias).sum(1).mean()
    student.update(loss, 2.e-6*min(1., len(pick)/48.))
    stats["kickoffCommands"] = len(pick)
    return stats
