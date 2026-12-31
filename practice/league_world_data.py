"""Causal starting states, the first 200 ms of commands and measured futures."""
from typing import NamedTuple

import torch

from gpu_match import HZ
from league_branches import COPIES
from league_fuel import DEMO
from league_play_targets import impacts
from league_reconstruction import _links


HORIZONS = (.4, 1., 2.)
_STEPS = tuple(round(t*HZ) for t in HORIZONS)
_PREFIX = 3  # Three 15 Hz decisions with a second control halfway through each.


class Samples(NamedTuple):
    x: torch.Tensor
    past: torch.Tensor
    actions: torch.Tensor  # [sample, six control slots, eight inputs], NaN if unknown
    motion: torch.Tensor   # [sample, horizon, 13], NaN beyond a cut
    touch: torch.Tensor    # first contact after prefix: none/self/ally/rival, -1 unknown


def _origins(ticks, seats, limit, device):
    # Stratify over the whole span, cycling seats even if the stride would
    # otherwise pick one driver's controls repeatedly. No draws from PPO's RNG.
    n = min(limit, ticks*seats)
    i = torch.arange(n, device=device)
    return i*ticks//n, i % seats


def _touch(hits, possible, field, seat, start, end, valid):
    """An ambiguous first hit masks the result even if a later touch is clear."""
    n, _, count = hits.shape
    tick = torch.arange(n, device=hits.device)
    # Work along the short, contiguous time dimension on the GPU.
    event = torch.where(possible.T, tick, n).flip(1).cummin(1).values.flip(1)
    first = event[field, start.clamp_max(n-1)]
    struck = hits[first.clamp_max(n-1), field]
    who = struck.long().argmax(-1)
    kind = torch.where(who == seat, 1, torch.where(who//(count//2) == seat//(count//2), 2, 3))
    kind = kind.masked_fill(struck.sum(-1) != 1, -1)
    seen = (first[:, None] <= end) & (start[:, None] < n)
    return torch.where(seen, kind[:, None], 0).masked_fill(~valid, -1)


def _commands(values):
    return torch.cat((values[..., :5].clamp(-1., 1.), values[..., 5:].clamp(0., 1.)), -1)


@torch.no_grad()
def replay(batch, frames, start, *, limit=512):
    """Sample only inside this batch. Native controls have already been aligned."""
    x = batch.x
    count = (frames.shape[1]-16)//21
    if (count not in (2, 4, 6) or start < 0 or start % count or len(x) % count
            or start+len(x) > len(frames)*count or limit < 1):
        raise ValueError("Expected complete replay seats and a positive sample limit")
    n, offset = len(x)//count, start//count
    if not n:
        return Samples(x[:0], batch.history[:0], x.new_empty(0, 6, 8), x.new_empty(0, 3, 13),
                       x.new_empty(0, 3, dtype=torch.long))
    rows = torch.as_tensor(frames[offset:offset+n], dtype=x.dtype, device=x.device)
    tick, seat = _origins(n, count, limit, x.device)
    # Native demo/respawn gaps start a new segment. A gap longer than every
    # target makes clock searches safe across segment, score and time resets.
    stamps = (rows[:, 0]*10000.).round().long()
    linked = _links(rows).squeeze(-1)
    if x.shape[1] > DEMO:
        demo = x[:, DEMO].view(n, count).bool().any(-1)
        linked &= ~(demo[1:] | demo[:-1])
    dt = torch.where(linked, stamps.diff(), 30000)
    clock = torch.cat((stamps.new_zeros(1), dt.cumsum(0)))
    now = clock[tick]
    wanted = now[:, None]+clock.new_tensor([round(k*10000/(2*HZ)) for k in range(6)]
                                            + [round(t*10000) for t in HORIZONS])
    after = torch.searchsorted(clock, wanted).clamp_max(n-1)
    before = (after-1).clamp_min(0)
    later = clock[after]-wanted
    chosen = torch.where(wanted-clock[before] < later, before, after)
    # A partly recorded horizon must never masquerade as a completed one.
    valid = (later[:, 6:] >= 0) & (later[:, 6:] <= 551)
    selected = valid.any(1).nonzero().flatten()
    tick, seat, valid = tick[selected], seat[selected], valid[selected]
    now, chosen = now[selected], chosen[selected]
    slots, end = chosen[:, :6], chosen[:, 6:]
    idx = tick*count+seat
    actions = batch.actions[slots*count+seat[:, None]]
    actions = _commands(actions).masked_fill((clock[slots] >= now[:, None]+2000)[..., None], torch.nan)

    cars = rows[:, 16:].reshape(n, count, 21)
    actor = cars[tick, seat]
    car_delta = cars[end, seat[:, None]]-actor[:, None]
    ball_delta = rows[end, 7:13]-rows[tick, None, 7:13]
    sign = 1.-2.*(seat >= count//2).float()
    side = torch.stack((sign, sign, torch.ones_like(sign)), -1).repeat(1, 2)[:, None]
    motion = torch.cat((car_delta[..., :6]*side/2300., car_delta[..., 13:14]/100.,
                        ball_delta*side/6000.), -1).masked_fill(~valid[..., None], torch.nan)

    # A replay has no exact collision event. Demand a corroborating impulse
    # and a unique nearby car. Never turn an unclear contest into a negative.
    hits, possible = impacts(rows, (cars[..., :3]-rows[:, None, 7:10]).norm(dim=-1))
    first = torch.searchsorted(clock, now+2000, right=True)
    last = after[selected, 6:]-(later[selected, 6:] > 0).long()
    touch = _touch(hits[:, None], possible[:, None], torch.zeros_like(seat), seat, first, last, valid)
    return Samples(x[idx], batch.history[idx], actions, motion, touch)


def _gather(rows, n):
    """Gather stratified origins without copying the entire rollout history."""
    seats = len(rows[0].x)
    inputs, past = [], []
    cursor = 0
    for t, row in enumerate(rows):
        end = ((t+1)*n+len(rows)-1)//len(rows)
        while cursor < end:
            start = cursor % seats
            size = min(end-cursor, seats-start)
            inputs.append(row.x[start:start+size])
            past.append(row.past[start:start+size])
            cursor += size
    return torch.cat(inputs), torch.cat(past)


@torch.no_grad()
def sim(rows, mode, info=None, *, limit=1024):
    """Use executed simulation commands. Preserve whole four-way groups in order."""
    if not rows or mode not in (1, 2, 3) or limit < 1:
        raise ValueError("Expected a rollout, team size and positive sample limit")
    first = rows[0]
    n, seats, count = len(rows), len(first.x), 2*mode
    device = first.x.device
    if seats % count:
        raise ValueError("Incomplete simulation roster")
    if info is not None:
        if (info.mode != mode or len(info.actors)*COPIES*count != seats
                or any(not 0 <= car < count for car in info.actors)):
            raise ValueError("Branch origins do not match the simulation")
        actors = torch.as_tensor(info.actors, device=device).repeat_interleave(COPIES)
        slot = torch.arange(len(actors), device=device)*count+actors
        tick = torch.zeros_like(slot)
        x, past = first.x[slot], first.past[slot]
        rows = rows[:_STEPS[-1]+1]
        n = len(rows)
    else:
        if n <= _STEPS[0]:
            return Samples(first.x[:0], first.past[:0], first.a.new_empty(0, 6, 8),
                           first.a.new_empty(0, 3, 13), first.a.new_empty(0, 3, dtype=torch.long))
        stop = n-max(h for h in _STEPS if h < n)
        tick, slot = _origins(stop, seats, limit, device)
        x, past = _gather(rows[:stop], len(slot))

    state = torch.stack([r.x[:, :21] for r in rows])
    active = torch.stack([r.active for r in rows]).view(n, -1, count).all(-1)
    terminal = torch.stack([r.terminal for r in rows]).view(n, -1, count).any(-1)
    kickoff = state[:, ::count, 13].bool()
    # A scored goal resets the field even when the regulation match continues
    # and terminal is false. An earlier cut never poisons a later fresh start.
    cut = terminal[:-1] | ~active[:-1] | ~active[1:] | (kickoff[1:] & ~kickoff[:-1])
    segment = torch.cat((terminal[:1]*0, cut)).cumsum(0)
    field = slot//count
    future = tick[:, None]+tick.new_tensor(_STEPS)
    end = future.clamp_max(n-1)
    linked = segment[end, field[:, None]] == segment[tick, field][:, None]
    valid = (future < n) & linked & active[tick, field][:, None]

    # Both sampled commands can exceed the physical range. If the midpoint
    # was suppressed, the simulator kept the first command for that half.
    at = tick[:, None]+torch.arange(_PREFIX, device=device)
    command = at.clamp_max(n-1), slot[:, None]
    a = torch.stack([r.a for r in rows])[command]
    b = torch.stack([r.b for r in rows])[command]
    refine = torch.stack([r.refined for r in rows])[command]
    actions = _commands(torch.stack((a, torch.where(refine[..., None], b, a)), 2).flatten(1, 2))
    actions.masked_fill_(~valid.any(1)[:, None, None], torch.nan)

    # Both teams already see their own attacking direction as positive y.
    delta = state[end, slot[:, None]]-x[:, None, :21]
    car = delta[..., :3]*x.new_tensor((4100., 5200., 2050.))
    ball = car+delta[..., 15:18]*x.new_tensor((8200., 10400., 2050.))
    motion = torch.cat((car/2300., delta[..., 3:6], delta[..., 10:11], ball/6000.,
                        delta[..., 18:21]), -1).masked_fill(~valid[..., None], torch.nan)
    hits = state[..., 14].view(n, -1, count).bool()
    touch = _touch(hits, hits.any(-1), field, slot % count, tick+_PREFIX+1, end, valid)
    if info is None:
        use = valid.any(1).nonzero().flatten()
        return Samples(*(v[use] for v in (x, past, actions, motion, touch)))
    return Samples(x, past, actions, motion, touch)
