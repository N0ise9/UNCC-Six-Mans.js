"""Assess high aerials on grounded starts in reactive mixed teams."""
import torch

from gpu_match import HZ
from league_passing import DELIVERY
from league_rewards import KEYS


@torch.no_grad()
def high_ball(mode, actors, high, rows, scores, credits, trajectory):
    """Credit the airborne first toucher only after a useful ball outcome."""
    n = len(actors)
    device = rows[0].x.device
    field = torch.arange(n, device=device)
    actor = torch.tensor(actors, device=device)
    ids = field*mode*2+actor
    tick = torch.arange(len(rows), device=device)[:, None]
    x = torch.stack([r.x[ids, :28] for r in rows])
    after = torch.cat((x[1:], trajectory["end"][None, ids, :28]))
    team = 1-2*(actor//mode)
    scores = torch.stack(scores)*team
    touch = trajectory["touches"].bool()
    mine = touch[:, field, actor] & (touch.sum(-1) == 1)
    active, terminal = (torch.stack([getattr(r, k)[ids] for r in rows])
                        for k in ("active", "terminal"))
    # Stop at the first interruption, including a goal by a different car.
    valid = active & ((terminal | ~active | scores.ne(0)).long().cumsum(0) == 0)
    first = torch.where(touch.any(-1), tick, len(rows)).amin(0)
    eligible = torch.tensor(high, device=device) & (x[0, :, 26] == 0.) & active[0]
    before = valid & (tick < first)
    jump = torch.stack([(r.a[ids, 5] > .5) | (r.refined[ids] & (r.b[ids, 5] > .5)) for r in rows])
    launch = before & jump & (x[..., 11] > .5) & (x[..., 2]*2050. < 55.)
    lift = before & (x[..., 11] < .5) & (x[..., 5] > .08)
    climbed = (launch.cumsum(0) > 0) & lift
    height = 2050.*(x[..., 2]+x[..., 17])
    hit = ((tick == first) & mine & valid & (tick <= 2*HZ) & (x[..., 11] < .5)
           & (x[..., 2]*2050. >= 500.) & (height >= 700.) & (climbed.sum(0) >= 3))
    me = torch.stack(credits)[:, field, actor]
    cut = (me[..., KEYS.index("rotation")] < 0) & (tick <= first)
    # Another car moving the ball later cannot validate a glancing hit.
    no_other = (touch.any(-1).long().cumsum(0) == 1)
    travel = 5200.*(after[..., 1]+2*after[..., 16]-x[..., 1]-2*x[..., 16])
    path = (tick >= first) & (tick < first+HZ) & valid & no_other
    forward = (travel*path).sum(0) >= 320.
    impact = (after[..., 19]-x[..., 19])*6000.
    driven = (hit & (impact > 220.) & (me[..., KEYS.index("touch")] > 0.)).any(0)
    created = (path & ((me[..., KEYS.index("shot")] > 0.) |
                       (me[..., KEYS.index("save")] > 0.))).any(0)
    # Pass/assist credit requires a verified reception. It can arrive after
    # the teammate's touch, but never after another release by the learner.
    unique = (touch[:, field, actor].long().cumsum(0) == 1)
    passed = (valid & unique & ((me[..., KEYS.index("pass")] >= DELIVERY) |
                                (me[..., KEYS.index("assist")] > 0.))).any(0)
    safe = ~((scores < 0) & (tick <= first+HZ)).any(0) & ~(path & (after[..., 27] > .5)).any(0)
    # The first flight can look useful even when the same driver then
    # spoils the shot. Its confirmation can arrive after the travel check.
    spoiled = (valid & (tick >= first) & (tick <= first+2*HZ)
               & (me[..., KEYS.index("shot")] < 0.)).any(0)
    safe &= ~spoiled
    success = eligible & hit.any(0) & ~cut.any(0) & safe & (created | passed | (driven & forward))
    # Prefer the takeoff and ascent, never boost expenditure or a jump alone.
    preference = .035*(success & before & (launch.cumsum(0) > 0))
    return tuple(torch.stack((success.sum(), eligible.sum())).tolist()), preference
