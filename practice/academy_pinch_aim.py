"""Fit airborne turns from a bounded bank of verified pinch controls."""
from dataclasses import replace
from math import atan2, cos, hypot, remainder, sin, tau
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from academy_pinch import SKILLS, _axis, _preview, aim
from academy_strikers import _pose
from neural_features import OBJECTIVES


CAPACITY = 192
MIN_EXAMPLES = 24


def _frame(x):
    f = _pose(x)
    yaw = f.me.yaw
    pitch = atan2(x[27], hypot(x[25], x[26]))
    roll = atan2(x[29]*cos(yaw)-x[28]*sin(yaw), x[30]/cos(pitch))
    return replace(f, me=replace(f.me, grounded=False, pitch=pitch, roll=roll))


def _design(frame):
    # Mirror across the attack axis. Compare time to the surface, initial
    # rotation error, attack angle and relative motion in each lane.
    car = frame.me
    vx, vy, vz = car.vel
    dx, dy, dz = (x-y for x, y in zip(frame.ball, car.pos))
    side = 1 if frame.ball[0] > 0 else -1
    return [side*remainder(atan2(vy, vx)-car.yaw, tau)*4.,
            dy/300., side*dx/300., dz/300., side*frame.velocity[0]/150.,
            frame.velocity[1]/200., (vz-frame.velocity[2])/400., abs(frame.ball[0])/500.]


def _sample(skill, row):
    start = row["states"][0]
    family, task = OBJECTIVES[skill]
    if not (start[family] and start[task]) or start[8] or start[35] or start[36]:
        return None
    hits = np.flatnonzero(row["states"][:, 8])
    actions = row["actions"][:hits[0] if len(hits) else None]
    turn = actions[:, 3]-1.
    pivot = np.flatnonzero(turn*turn[0] < 0.)
    if not len(pivot) or not 2 <= pivot[0] <= 4:
        return None
    boosts = np.flatnonzero(actions[:, 6])
    delay = int(boosts[0]) if len(boosts) else 20
    roll = np.sign(turn[0])*(actions[0, 4]-1.)
    return (*_design(_frame(start)), int(pivot[0]), abs(turn[0]), abs(turn[pivot[0]]),
            delay, actions[0, 2]-1., roll)


class PinchAim(nn.Module):
    """Keep a small rotating set of turn profiles per objective without retaining any replay."""

    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(len(SKILLS), dtype=torch.long))
        self.register_buffer("recent", torch.full((len(SKILLS), CAPACITY), -1, dtype=torch.long))
        self.register_buffer("profiles", torch.zeros(len(SKILLS), CAPACITY, 14, dtype=torch.float64))

    @staticmethod
    def upgrade(weights, prefix):
        """Profiles recorded before roll control used a neutral roll axis."""
        key = prefix+"profiles"
        profiles = weights.get(key)
        if profiles is not None and profiles.shape[-1] == 13:
            weights[key] = torch.nn.functional.pad(profiles, (0, 1))

    def fit(self, key, demos, skill, stage):
        i = SKILLS.index(key)
        count = int(self.examples[i])
        seen = self.recent[i].cpu().numpy().copy()
        profiles = self.profiles[i].cpu().numpy().copy()
        for row in demos:
            if (not direct_instructor(row) or not row["success"]
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            fingerprint = crc32(row["states"][0, 9:36].tobytes())
            if fingerprint in seen:
                continue
            sample = _sample(key, row)
            if sample is None:
                continue
            profiles[count % CAPACITY] = sample
            seen[count % CAPACITY] = fingerprint
            count += 1
        self.recent[i].copy_(torch.from_numpy(seen))
        self.profiles[i].copy_(torch.from_numpy(profiles))
        self.examples[i].fill_(count)


def _candidates(frame, bank, skill=None):
    target = _design(frame)
    distances = np.sum((bank[:, :8]-target)**2, axis=1)
    nearest = np.argsort(distances)
    for i in nearest[:96]:
        yield tuple(bank[i, 8:])
    # A harder entry can require a longer turn than any in the bank.
    # Keep the learned pitch, yaw and boost together while checking a
    # neighboring brake time or a slightly stronger counter-rotation.
    for i in nearest[:48]:
        k, turn, brake, delay, tilt, roll = bank[i, 8:]
        delta = abs(target[0])-abs(bank[i, 0])
        if abs(delta) > .20:
            yield max(2., min(4., k+1 if delta > 0 else k-1)), turn, brake, delay, tilt, roll
        yield k, turn, max(.02, brake-.17), delay, tilt, roll
        yield k, turn, min(1., brake+.17), delay, tilt, roll
        if roll:
            yield k, turn, brake, delay, tilt, -roll

    # A Kuxir squeeze has to score on the initial strike. A one-tick
    # difference to the wall can change both the depth and elevation of
    # that strike. Keep a verified yaw profile as the starting point and
    # vary the edge of contact, boost onset and counter-turn together.
    # Only reached when the cheaper transferred profiles fall short.
    if skill == "kuxir":
        neighbors = nearest[:36]
        for n in range(540):
            k, turn, brake, delay, pitch, roll = bank[neighbors[n % len(neighbors)], 8:]
            if n % 2:
                k = 2 if abs(target[0]) < 1.08 else 3
            # Different cycles keep the axes from moving in lockstep.
            yield (k, max(.73, min(1., turn + ((n*.29311) % 1.-.5)*.32)),
                   max(.01, min(1., brake + ((n*.754877) % 1.-.5)*1.5)),
                   (n//2) % 8 if n % 3 else delay,
                   max(-1., min(1., pitch + ((n*.424458) % 1.-.5)*1.2)),
                   max(-1., min(1., roll + ((n*.618033) % 1.-.5)*1.8)))
    elif skill == "wall_pinch":
        # Any qualifying wall squeeze can seed the local refinement.
        yield from _retimed(frame, bank)


def _retimed(frame, bank):
    # At a difficult angle, vary both turn lengths at each boost
    # onset. Keep each trial centered on a verified release.
    neighbors = np.argsort(np.sum((bank[:, :8]-_design(frame))**2, axis=1))[:35]
    for n in range(384):
        k, turn, brake, delay, pitch, roll = bank[neighbors[n % len(neighbors)], 8:]
        yield (k if n % 5 == 0 else 2 + n % 2,
               max(.70, min(1., turn + ((n*.29311) % 1.-.5)*.46)),
               max(.01, min(1., brake + ((n*.754877) % 1.-.5)*1.6)),
               delay if n % 3 == 1 else (n//2) % 8,
               max(-1., min(1., pitch + ((n*.424458) % 1.-.5)*1.5)),
               max(-1., min(1., roll + ((n*.618033) % 1.-.5)*1.85)))


def _trim(skill, frame, path):
    """Correct one control interval at a time on an otherwise legal squeeze."""
    if not path or skill not in ("wall_pinch", "ground_pinch"):
        return path
    heading = atan2(frame.me.vel[1], frame.me.vel[0])
    initial = _preview(frame, skill, heading, path)
    if not initial or initial[0] <= 2.:
        return path
    error = initial[0]
    # Shifting a whole yaw or pitch pulse can lose the squeeze. Keep the
    # learned run-up and only retain changes verified by the same physics.
    for step in (1., .5, .22, .08, .035, .012, .004, .001):
        axes = ("boost", "roll", "pitch", "yaw") if step == 1. else ("roll", "pitch", "yaw")
        for axis in axes:
            for i in range(8):
                base = getattr(path[i], axis)
                changes = (not base,) if axis == "boost" else (_axis(base+step), _axis(base-step))
                for value in changes:
                    if value == base:
                        continue
                    trial = path.copy()
                    trial[i] = replace(path[i], **{axis: value})
                    forecast = _preview(frame, skill, heading, trial)
                    if forecast and forecast[1] and forecast[0] < error:
                        path, error = trial, forecast[0]
                        if error <= 1.75:
                            return path
    return path


def plan_pinches(actor, states):
    model = getattr(getattr(actor, "actor", actor), "pinch", None)
    if not isinstance(model, PinchAim):
        return None
    plans = {}
    for i, skill in enumerate(SKILLS):
        family, task = OBJECTIVES[skill]
        if int(model.examples[i]) < MIN_EXAMPLES:
            continue
        bank = model.profiles[i, :int(model.examples[i])].cpu().numpy()
        for index, x in enumerate(states):
            if not (x[family] and x[task]) or x[8] or x[35] or x[36]:
                continue
            frame = _frame(x)
            # A Kuxir needs an actual goal. Refine the closest shot before
            # trying a different edge and favor goals by 4.8 s to give
            # recovering defenders less time to intercept.
            path = aim(skill, frame, _candidates(frame, bank, skill),
                       goal_ticks=72 if skill == "kuxir" else 90,
                       alternatives=_retimed(frame, bank) if skill == "kuxir" else None)
            if path:
                plans[index] = family, task, _trim(skill, frame, path)
    if not plans:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in plans:
                continue
            family, task, path = plans[i]
            if tick >= len(path) or x[8] or x[35] or x[36] or not (x[family] and x[task]):
                del plans[i]
                continue
            cmd = path[tick]
            action[:] = (1., 1., 1.+cmd.pitch, 1.+cmd.yaw, 1.+cmd.roll, 0., cmd.boost, 0.)
    return apply
