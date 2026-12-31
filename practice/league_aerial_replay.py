"""Extra imitation weight for the lead-in and flight of useful replay aerials."""
import torch

import league_play_targets as play
from league_reconstruction import _links


@torch.no_grad()
def emphasize(rows, actions, decisions, portion, counters):
    """Use future evidence only to weight existing labels, never as an input.

    Work before slicing the replay overlap. Each launch, and each weighted
    control, is counted only in the chunk that owns its timestamp.
    """
    n, seats = actions.shape[:2]
    car = rows[:, 16:].reshape(n, seats, 21)
    t = rows[:, 0]
    i = torch.arange(n, device=rows.device)[:, None]
    continuous = torch.cat((torch.zeros_like(i[:1], dtype=torch.bool), _links(rows)))
    segment = (~continuous).long().cumsum(0)
    height = car[..., 2]
    jump = actions[..., 5]
    edge = (jump == 1) & (jump.roll(1, 0) == 0) & (height < 55.) & continuous
    last = torch.where(edge, i, -1).cummax(0).values
    key = last.clamp_min(0)
    launch = ((height.roll(1, 0) < 55.) & (height >= 55.) & (car[..., 5] > 80.)
              & continuous & (last >= 0) & (t[:, None]-t[key] <= .25)
              & (segment[key, 0] == segment) & (rows[:, 6:7] == 0))
    # First possible contact across the whole field. A challenge by two
    # nearby cars is not enough to assign an aerial to either player.
    gap = (car[..., :3]-rows[:, None, 7:10]).norm(dim=-1)
    contact, possible = play.impacts(rows, gap)
    hit = play._next(possible, i[:, 0], n).clamp_max(n-1)
    end = torch.where((height < 55.) | ~continuous, i, n).flip(0).cummin(0).values.flip(0)
    # The existing outcome targets observe 350 ms of isolated ball travel.
    # Index 13:17 is team-oriented travel xyz and improvement vs incoming.
    start = play.LABELS + 13
    forward, gain = decisions[..., start+1], decisions[..., start+3]
    kept, cleared = decisions[..., -2:].unbind(-1)
    # A gap or reset after the collision also breaks the evidence. Travel
    # and a teammate's subsequent possession have different endpoints.
    after = torch.searchsorted(t.contiguous(), t+.35).clamp_max(n-1)
    uninterrupted = segment == segment[after]
    following = play._next(possible, i[:, 0], n).roll(-1).clamp_max(n-1)
    useful = (uninterrupted & (((forward > .10) & (gain > .08)) | (cleared == 1))
              | ((kept == 1) & (segment == segment[following])))
    elevated = (rows[:, 9:10] >= 400.) & (height >= 260.)
    success = (launch & (contact & elevated & useful)[hit] & (end > hit[:, None])
               & ((t[hit]-t)[:, None] <= 2.) & (segment[hit] == segment))
    # Mark the command interval before takeoff and the flight up to (but
    # excluding) the collision. The controls after contact didn't cause it.
    next_launch = torch.where(success, i, n).flip(0).cummin(0).values.flip(0)
    nxt = next_launch.clamp_max(n-1)
    prep = ((next_launch < n) & (t[nxt]-t[:, None] <= .55) & (segment[nxt, 0] == segment))
    flight = torch.where(success, hit[:, None], -1).cummax(0).values > i
    high = success & (rows[hit, 9:10] >= 700.)
    high_prep = prep & high.gather(0, nxt)
    high_flight = torch.where(high, hit[:, None], -1).cummax(0).values > i
    decisions[..., play.PRIORITY].add_(2.*prep + 1.5*flight + (high_prep | high_flight))
    values = torch.stack((success[portion].sum(), high[portion].sum(), (prep | flight)[portion].sum()))
    for name, count in zip(("launches", "high", "frames"), values.tolist(), strict=True):
        counters[name] += count
