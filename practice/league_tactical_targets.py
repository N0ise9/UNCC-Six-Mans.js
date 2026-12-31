"""Measured futures at one-second intervals, in the initial driver's frame.

Targets are [sample, deadline, 13]. Channels 0:6 hold car and ball XYZ
displacements / 2300 and / 6000. First and second contacts (6:8) are
none/self/ally/rival, control (8) and goals (9) are neutral/us/them.
10:13 are the three original opponent tokens, other/closing/withdrawing.
NaN means unknown. None of these values belong in the driver's inputs.
"""
import torch

from gpu_match import HZ


HORIZONS = (1., 2., 3., 4.)
WIDTH = 13


def _next(events):
    n = len(events)
    index = torch.arange(n, device=events.device)
    return torch.where(events.T, index, n).flip(1).cummin(1).values.flip(1)


def _contacts(hits, possible, field, seat, tick, last):
    """Contiguous contact by one car is one hit. A new hitter needs no gap."""
    n, _, count = hits.shape
    unique = hits.sum(-1) == 1
    continuation = torch.zeros_like(possible)
    continuation[1:] = (unique[1:] & unique[:-1] & (hits[1:] & hits[:-1]).any(-1))
    events = _next(possible & ~continuation)
    first = events[field, (tick+1).clamp_max(n-1)]
    second = events[field, (first+1).clamp_max(n-1)]
    # An event at the very last sample has no possible successor.
    second = second.masked_fill(first >= n-1, n)
    indices = torch.stack((first, second), -1)
    at = indices.clamp_max(n-1), field[:, None]
    who = hits[at].long().argmax(-1)
    ally = who//(count//2) == seat[:, None]//(count//2)
    kind = torch.where(who == seat[:, None], 1., torch.where(ally, 2., 3.))
    seen = indices[:, None] <= last[..., None]
    # A later clean hit cannot repair an unidentified first touch.
    unclear = (seen & ~unique[at][:, None]).long().cumsum(2) > 0
    return torch.where(seen, kind[:, None], 0.).masked_fill(unclear, torch.nan)


def _last(mask):
    clock = torch.arange(len(mask), device=mask.device)
    return torch.where(mask.movedim(0, -1), clock, -1).cummax(-1).values.movedim(-1, 0)


def _possession(cars, balls, hits, possible, clock, boundary, field, seat, last):
    """Require a unique touch and continuous, uncontested close control."""
    n, _, count = hits.shape
    gap = cars[..., :3]-balls[:, :, None, :3]
    relative = cars[..., 3:6]-balls[:, :, None, 3:6]
    near = (gap.square().sum(-1) <= 290.**2) & (relative.square().sum(-1) <= 750.**2)
    contest = near.view(n, -1, 2, count//2).any(-1).all(-1)
    solo = hits & (hits.sum(-1, keepdim=True) == 1)
    # Regaining proximity after losing the ball needs a fresh touch. A tap
    # by the current controller does not restart the hold period.
    lost = ~near | (boundary | contest)[..., None] | (possible[..., None] & ~solo)
    release = _last(lost)
    held = _last(solo) > release
    since = (_last(~held)+1).clamp_max(n-1)
    live = held & (clock[:, None, None]-clock[since] >= 2./HZ-.0001)
    owners = live[last, field[:, None]]
    on_blue, on_orange = owners.unflatten(-1, (2, count//2)).any(-1).unbind(-1)
    us = torch.where(seat[:, None] < count//2, on_blue, on_orange)
    result = torch.where(us, 1., torch.where(on_blue | on_orange, 2., 0.))
    # A close car following an unexplained impulse may actually be
    # controlling it. Never teach a loose ball just because identity is lost.
    unclear = possible & ~solo.any(-1)
    suspect = unclear[..., None].expand_as(near).gather(0, release.clamp_min(0))
    uncertain = (near & suspect & ~held).any(-1) & ~contest
    return result.masked_fill(uncertain[last, field[:, None]] & (result == 0.), torch.nan)


def _labels(cars, balls, hits, possible, clock, boundary, tokens, field, tick,
            direction, last, valid, before, finish, final_ball):
    seat = tokens[:, 0]
    fields = field[:, None]
    sign = direction[seat, None]
    driver = finish[torch.arange(len(field), device=field.device), :, seat]
    car = (driver-cars[tick, field, seat, :3][:, None])*sign/2300.
    ball = (final_ball-balls[tick, field, :3][:, None])*sign/6000.
    contacts = _contacts(hits, possible, field, seat, tick, last)
    control = _possession(cars, balls, hits, possible, clock, boundary, field, seat, last)

    # Each opponent's own movement over the final ~200ms, projected onto
    # its line to the ball. A ball rolling at a parked car isn't a challenge.
    start = cars[before, fields, :, :3]
    axis = balls[before, fields, None, :3]-start
    move = finish-start
    projection = (axis*move).sum(-1)/axis.norm(dim=-1).clamp_min(1.)
    threshold = (.5*move.norm(dim=-1)).clamp_min(60.)
    behavior = torch.where(projection > threshold, 1., torch.where(projection < -threshold, 2., 0.))
    rivals = tokens[:, 3:6]
    labels = behavior.gather(2, rivals[:, None].expand(-1, len(HORIZONS), -1).clamp_min(0))
    labels.masked_fill_(rivals[:, None] < 0, torch.nan)
    goals = torch.full_like(control, torch.nan)
    result = torch.cat((car, ball, contacts, control[..., None], goals[..., None], labels), -1)
    return result.masked_fill(~valid[..., None], torch.nan)


def replay(cars, rows, hits, possible, impulse, clock, tick, tokens, direction):
    # The reader omits goal frames. Scoring labels come exclusively from
    # explicit simulator events, never inferred from a restart in a replay.
    wanted = clock[tick, None]+clock.new_tensor([round(t*10000) for t in HORIZONS])
    end = torch.searchsorted(clock, wanted).clamp_max(len(clock)-1)
    before = torch.searchsorted(clock, wanted-2000).clamp_max(len(clock)-1)
    late = clock[end]-wanted
    valid = (late >= 0) & (late <= 551) & ~((late > 0) & impulse[end])
    last = (end-(late > 0).long()).clamp_min(0)
    fraction = (1.-late/(clock[end]-clock[last]).clamp_min(1)).clamp(0., 1.)[..., None]
    finish = torch.lerp(cars[last, :, :3], cars[end, :, :3], fraction[..., None])
    final_ball = torch.lerp(rows[last, 7:10], rows[end, 7:10], fraction)
    boundary = torch.cat((torch.ones_like(clock[:1], dtype=torch.bool), clock.diff() > 551))
    return _labels(cars[:, None, :, :6], rows[:, None, 7:13], hits[:, None], possible[:, None],
                   clock.float()/10000., boundary[:, None], tokens, torch.zeros_like(tick), tick,
                   direction, last, valid, before, finish, final_ball)


def sim(cars, balls, hits, clock, segment, active, tokens, field, tick, direction, goals):
    n = len(cars)
    future = tick[:, None]+tick.new_tensor([round(h*HZ) for h in HORIZONS])
    fields = field[:, None]
    end = future.clamp_max(n-1)
    intact = segment[end, fields] == segment[tick, field][:, None]
    valid = (future < n) & intact & active[tick, field][:, None]
    before = (future-round(.2*HZ)).clamp_max(n-1)
    boundary = torch.cat((torch.ones_like(active[:1]), segment.diff(dim=0) != 0))
    result = _labels(cars, balls, hits, hits.any(-1), clock, boundary, tokens, field, tick,
                     direction, end, valid, before, cars[end, fields, :, :3], balls[end, fields, :3])
    if goals is not None:
        # Event t results from action t, i.e. it occurs by observation t+1.
        # Score only the first goal before a cut. It remains known even
        # when all later states have already reset to the next kickoff.
        first = _next(goals != 0)[field, tick]
        at = first.clamp_max(n-1)
        live = (first < n) & active[tick, field] & (segment[at, field] == segment[tick, field])
        occurred = live[:, None] & (first[:, None] < future)
        outcome = goals[at, field]*direction[tokens[:, 0], 1]
        kind = torch.where(outcome == 1., 1., torch.where(outcome == -1., 2., torch.nan))
        # The last action has an observed score even without a final pose.
        # Beyond that point censor positives and negatives alike. Keeping
        # only early goals in shorter rollouts would inflate the hazard.
        covered = (future <= n) & (occurred | (intact & active[tick, field][:, None]))
        result[..., 9] = torch.where(occurred, kind[:, None], 0.).masked_fill(~covered, torch.nan)
    return result
