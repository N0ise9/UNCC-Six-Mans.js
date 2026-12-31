"""Four paired simulated continuations of a real, legal ground approach.

Only the reset pose and clock enter the simulator. Recorded future behavior
helps select situations, never supplies actions, critic targets or rewards.
"""
from typing import NamedTuple

import numpy as np
import torch

from league_design_sim import EXPLORE_TICKS, legal_resets, reset_states, spaced_resets
from league_replay_defense import plays
from gpu_match import HZ


COPIES = 4
GROUPS = 64 // COPIES
KINDS = ("air", "jump", "boost", "handbrake")
TACTICAL = ("replayDefense", "replayAttack", "replayPressure")
LOOKAHEAD = EXPLORE_TICKS + HZ


class Branches(NamedTuple):
    mode: int
    actors: tuple  # local seat per group, blue first
    origins: tuple  # native reset row
    kinds: tuple
    observed: tuple  # None for tactical starts, otherwise mechanic observed in source

    @property
    def review_kinds(self):
        return tuple(k if k in TACTICAL else "ground" for k in self.kinds)


def _situations(frames, pick):
    """Find onset windows. Every cut inserts a gap longer than our longest lookahead."""
    cars = frames[:, 16:].reshape(len(frames), -1, 21)
    dt = np.diff(frames[:, 0].astype(np.float64))
    cut = ((dt <= 0.) | (dt > .055) | (np.diff(frames[:, 2]) != 0.)
           | (np.diff(frames[:, 4:7], axis=0) != 0.).any(1))
    time = np.r_[0., np.where(cut, 8., dt).cumsum()]
    low = np.searchsorted(time, time[pick]+.25-.0001)
    high = np.searchsorted(time, time[pick]+2.+.0001)
    covered = (time[high-1]-time[pick] >= 1.945)[:, None]

    def counts(mask, first, stop):
        total = np.zeros((len(mask)+1, *mask.shape[1:]), np.int32)
        np.cumsum(mask, axis=0, out=total[1:])
        return total[stop]-total[first]

    buttons = cars[..., 16:19]
    rising = np.zeros_like(buttons, dtype=bool)
    rising[1:] = (buttons[1:] == 1.) & (buttons[:-1] == 0.) & ~cut[:, None, None]
    delta = frames[:, None, 7:10]-cars[..., :3]
    distance = np.linalg.norm(delta, axis=-1)
    # A replay jump alone is not evidence of an aerial approach. Check for
    # a physical climb and a high ball meeting, or a sustained air carry.
    high_meeting = ((cars[..., 2] >= 135.) & (frames[:, 9:10] >= 180.) & (distance < 300.))
    launch = np.zeros_like(high_meeting)
    launch[1:] = ((cars[:-1, :, 2] < 55.) & (cars[1:, :, 2] >= 55.)
                  & (cars[1:, :, 5] > 80.) & ~cut[:, None])
    soon = np.searchsorted(time, time+1.35, side="right")
    meetings = counts(high_meeting, np.arange(len(time)), soon)
    airborne = launch & (meetings > 0)
    carry = launch & (meetings >= 4)

    now = cars[pick]
    gap = distance[pick]
    speed = np.linalg.norm(now[..., 3:5], axis=-1)
    fuel = now[..., 13]
    closing = (now[..., 3:6]*delta[pick]).sum(-1)/gap.clip(1.)
    height = frames[pick, 9:10]
    vz = frames[pick, 12:13]
    rising_ball = (height >= 170.) | (vz > 300.)
    approach = (gap <= 3800.) & ((closing >= 120.) | (gap < 1300.))
    air = approach & (fuel >= 8.) & (rising_ball | (gap < 1400.))
    eligible = dict(air=air, jump=approach, boost=(fuel > 3.) & (speed < 2200.),
                    handbrake=speed >= 350.)
    triggers = counts(rising, low, high) > 0
    # A negative comparison needs known releases throughout the opportunity.
    # Missing input packets never certify a player's decision to stay down.
    absent = counts(buttons != 0., pick, high) == 0
    positive = {"air": counts(airborne, low, high) > 0}
    negative = {"air": (absent[..., 0] & (counts(launch, pick, high) == 0)
                        & rising_ball & covered)}
    for i, name in enumerate(KINDS[1:]):
        positive[name] = triggers[..., i]
        negative[name] = absent[..., i] & covered
    # Use the same starting conditions for both sides of a comparison. A
    # launch must still lie ahead, not be underway in the reset packet.
    for i, name in enumerate(KINDS):
        eligible[name] &= buttons[pick, :, max(0, i-1)] == 0.
        positive[name] &= eligible[name]
        negative[name] &= eligible[name]
    features = np.stack(np.broadcast_arrays(gap/1000., speed/1000., fuel/50., closing/1000.,
                                           height/500., vz/1000.), axis=-1)
    return positive, negative, counts(carry, low, high) > 0, features


def _choose(frames, pick, seed, focus, limit):
    yes, no, carries, features = _situations(frames, pick)
    rng = np.random.default_rng(seed)
    # Avoid choosing the same recorded takeoff several times just because
    # multiple preceding reset frames were legal.
    time = frames[pick, 0]
    used = np.zeros(len(pick), bool)
    chosen = []

    def take(mask, kind, observed, match=None):
        i, seat = np.nonzero(mask & ~used[:, None])
        if not len(i):
            return None
        if match is not None:
            cost = np.square(features[i, seat]-match).sum(-1)
            index = int((cost+rng.random(len(i))*.1).argmin())
        else:
            preferred = np.flatnonzero(carries[i, seat]) if kind == "air" and observed else ()
            index = rng.choice(preferred) if len(preferred) else rng.integers(len(i))
        start, actor = i[index], seat[index]
        used[:] |= np.abs(time-time[start]) < 2.
        chosen.append((int(pick[start]), int(actor), kind, observed))
        return features[start, actor]

    order = list(KINDS)
    if focus:
        order = [focus]*3 + [k for k in order if k != focus]
    while len(chosen) < limit:
        before = len(chosen)
        for kind in order:
            source = take(yes[kind], kind, True)
            if len(chosen) == limit:
                break
            take(no[kind], kind, False, source)
            if len(chosen) == limit:
                break
        if len(chosen) == before:
            break
    return chosen


@torch.no_grad()
def prepare(frames, seed, device, *, targeted=False, focus=None, defense=False):
    """Return ((state, clock), info) or None if no legal approaches exist."""
    if focus is not None and focus not in KINDS:
        raise ValueError("Unknown rehearsal focus")
    if not len(frames):
        return None
    legal = legal_resets(frames)
    groups = []
    if defense:
        # Reserve at least half the slots for paired mechanics. Pass only
        # current and past observations to the tactical sampler.
        limit = 2 if targeted else 4
        groups = [(i, seat, kind, None) for i, seat, kind in
                  plays(frames, legal, limit=limit, chances=limit, seed=seed)]
    pick = spaced_resets(frames, legal, len(frames), seed)
    if pick is not None:
        for origin, *_ in groups:
            pick = pick[np.abs(frames[pick, 0]-frames[origin, 0]) >= 2.]
        if len(pick):
            groups.extend(_choose(frames, pick, seed, focus if targeted else None, GROUPS-len(groups)))
    if not groups:
        return None
    source, actors, kinds, observed = zip(*groups, strict=True)
    info = Branches(int(frames[0, 1]), actors, source, kinds, observed)
    # Transfer only the selected origins, never every qualifying frame.
    initial = tuple(v.repeat_interleave(COPIES, dim=0) for v in
                    reset_states(frames, np.asarray(source), device))
    return initial, info


def _contrast(rewards, values, valid):
    """Compare one second of decisions and one second of matched follow-up.

    The peer comparison requires a difference in realized rewards. Only the
    critic check bootstraps at the horizon, and never across a terminal.
    The ordinary PPO returns still include the entire continuation.
    """
    limit = min(len(rewards), LOOKAHEAD)
    step = torch.arange(limit, device=rewards.device)
    weight = .996**step[:, None]
    terms = rewards[:limit].masked_fill(~valid[:limit], 0.)*weight
    returns = terms.flip(0).cumsum(0).flip(0)/weight
    group = returns.view(len(step), -1, COPIES)
    alive = valid[:limit].view_as(group)
    remaining = alive.sum(-1, keepdim=True)-1
    peer = (group.sum(-1, keepdim=True)-group)/remaining.clamp_min(1)
    relative = (group-peer).masked_fill(~alive | (remaining < 1), 0.).flatten(1)
    # A lucky branch in a bad position must also beat its critic baseline.
    # If the peer and critic disagree, leave the ordinary PPO signal alone.
    residual = returns-values[:limit]
    if len(values) > limit:
        future = values[limit].masked_fill(~valid[limit], 0.)
        residual = residual+future*(.996**limit)/weight
    residual.masked_fill_(~valid[:limit], 0.)
    magnitude = (.10*torch.minimum(relative.abs(), residual.abs())).clamp_max(.02)
    change = (magnitude*relative.sign()*(relative*residual > 0))[:EXPLORE_TICKS]
    spread = (group[0].masked_fill(~alive[0], -torch.inf).amax(-1)
              -group[0].masked_fill(~alive[0], torch.inf).amin(-1))
    return change, (spread > 1e-5).sum(), (relative[0] > 1e-5).sum()


def _air_stats(rows, info, ids, valid):
    """Read measured outcomes from the next pre-action state, never the replay."""
    if "air" not in info.kinds:
        return (ids.new_zeros(()),)*6
    cars = 2*info.mode
    field = torch.stack([row.x[:, :21] for row in rows])
    x = field.index_select(1, ids)
    air = torch.tensor([k == "air" for k in info.kinds], device=x.device).repeat_interleave(COPIES)
    tick = torch.arange(len(rows), device=x.device)[:, None]
    def last(mask):
        return torch.where(mask, tick, -1).cummax(0).values

    jumps = (torch.stack([row.a[:, 5] for row in rows]).index_select(1, ids) > .5)
    jumps |= ((torch.stack([row.b[:, 5] for row in rows]).index_select(1, ids) > .5)
              & torch.stack([row.refined for row in rows]).index_select(1, ids))
    ground = x[..., 11] > .5
    launch = torch.zeros_like(ground)
    launch[1:] = ground[:-1] & jumps[:-1] & ~ground[1:] & (x[1:, :, 5] > 0.)
    launch &= valid & air & (tick <= 2*HZ+2)
    first = launch & (launch.long().cumsum(0) == 1)
    flight = valid & (last(first) > last(ground))
    offset = x[..., 15:18]*x.new_tensor([8200., 10400., 2050.])
    gap = offset.norm(dim=-1)
    height = x[..., 2]*2050.
    velocity = x[..., 3:6]*2300.
    ball = x[..., 18:21]*6000.
    approach = (velocity*offset).sum(-1) > 150.*gap
    high = flight & (height >= 135.) & (height+offset[..., 2] >= 180.)
    attempt = high & approach & (gap <= 2200.)
    attempted = last(attempt) >= 0
    other = field.view(len(rows), -1, cars, field.shape[-1])
    teams = torch.arange(cars, device=x.device) // info.mode
    rival = teams != teams[ids % cars, None]
    distances = (other[..., 15:18]*x.new_tensor([8200., 10400., 2050.])).norm(dim=-1)
    active = torch.stack([row.active for row in rows]).view_as(distances)
    pressure = ((distances <= 1100.) & rival & active).any(-1)

    unique = (x[..., 14] > .5) & ((other[..., 14] > .5).sum(-1) == 1)
    uncontested = ~((other[..., 14] > .5).any(-1) & ~unique)
    close = valid & uncontested & (gap <= 300.) & ((ball-velocity).norm(dim=-1) < 750.)
    carry = (attempted & high & close & (offset[..., 2] > 35.)
             & (ball[..., 1] > 250.) & (velocity[..., 1] > 0.))
    contacts = (carry & unique).long().cumsum(0)
    start = last(~carry)
    run = contacts-contacts.gather(0, start.clamp_min(0))
    # Four consecutive airborne readings and two distinct physics contacts.
    completed = carry & (tick-start >= 4) & (run >= 2)
    pressured = (attempt & pressure & (completed.cumsum(0) == completed.long())).any(0)
    follow = last(completed & (completed.long().cumsum(0) == 1))
    retained = (follow >= 0) & (last(~close) < follow) & (tick-follow >= 4)
    return (air.sum(), attempted[-1].sum(), completed.any(0).sum(), retained.any(0).sum(),
            pressured.sum(), (completed.any(0) & pressured).sum())


@torch.no_grad()
def analyze(rows, info):
    """Return a raw actor-advantage correction plus integer diagnostic counts."""
    if not rows or not info.actors or len(info.actors) != len(info.kinds):
        raise ValueError("Missing branch decisions")
    device = rows[0].earned.device
    cars = 2*info.mode
    actors = torch.tensor(info.actors, device=device).repeat_interleave(COPIES)
    ids = torch.arange(len(actors), device=device)*cars+actors
    if rows[0].earned.shape != (len(ids)*cars,) or any(not 0 <= i < cars for i in info.actors):
        raise ValueError("Branch roster differs from rollout")
    active, terminal, reward, value = (
        torch.stack([getattr(row, k) for row in rows]).index_select(1, ids)
        for k in ("active", "terminal", "earned", "value"))
    # Include the terminating outcome itself. A respawn cannot inherit credit.
    ended = ~active | terminal
    valid = active & (ended.cumsum(0) == ended.long())
    change, diverged, better = _contrast(reward, value, valid)
    adjustment = reward.new_zeros(len(rows), rows[0].earned.numel())
    adjustment[:len(change)].index_copy_(1, ids, change)
    keys = ("diverged", "better", "opportunities", "attempts", "completed", "retained",
            "pressureAttempts", "pressureCompleted")
    counts = torch.stack((diverged, better, *_air_stats(rows, info, ids, valid))).tolist()
    stats = dict(groups=len(info.actors), observed=info.observed.count(True),
                 contrasts=info.observed.count(False))
    for kind in TACTICAL:
        if kind in info.kinds:
            stats[kind] = info.kinds.count(kind)
    stats.update(zip(keys, counts, strict=True))
    return adjustment.flatten(), stats
