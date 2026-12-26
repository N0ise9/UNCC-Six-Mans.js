"""Fit launch and release timings from successful airborne carries."""
from dataclasses import replace
from math import atan2, hypot
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_bump import aim, _axis
from academy_feedback import direct_instructor, requirements
from academy_strikers import _pose
from arena import Car
from neural_features import OBJECTIVES


FAMILY, TASK = OBJECTIVES["air_bump"]
CAPACITY = 192


def observed(x):
    if not (x[FAMILY] and x[TASK] and x[35]) or x[8] or x[36]:
        return None
    frame = _pose(x)
    # The three opponent slots follow two teammates, sorted by distance.
    for start in (76, 95, 114):
        row = x[start:start+19]
        if not row[18] or row[17]:
            continue
        pos = tuple(v+5200.*float(p) for v, p in zip(frame.me.pos, row[:3]))
        if pos[1] > 4500 and hypot(*row[3:6]) < .001:
            keeper = Car(1, 1, pos, (0., 0., 0.), atan2(row[7], row[6]), float(row[15])*100.)
            return replace(frame, others=(keeper,))
    return None


def features(frame):
    m, v = frame.me, frame.velocity
    pace = hypot(*m.vel[:2])
    return [pace/200., (pace-hypot(*v[:2]))/40., frame.ball[2]/60.,
            v[2]/50., (frame.others[0].pos[1]-m.pos[1])/500.]


class BumpAim(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(1, dtype=torch.long))
        self.register_buffer("recent", torch.full((CAPACITY,), -1, dtype=torch.long))
        self.register_buffer("profiles", torch.zeros(CAPACITY, 10, dtype=torch.float64))

    def fit(self, demos, skill, stage):
        count = int(self.examples[0])
        stamps = self.recent.cpu().numpy().copy()
        bank = self.profiles.cpu().numpy().copy()
        for row in demos:
            if (not direct_instructor(row) or not row["success"] or row["error"] > 2.
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            x, actions = row["states"][0], row["actions"]
            stamp = crc32(x[9:36].tobytes())
            frame = observed(x)
            if frame is None or stamp in stamps:
                continue
            jumps = np.flatnonzero(actions[:, 5])
            boost = np.flatnonzero(actions[:, 6])
            dive = np.flatnonzero(actions[:, 2] < .5)
            if not (jumps.size and boost.size and dive.size and jumps[0]+2 < len(actions)):
                continue
            start = jumps[0]
            slot = count % CAPACITY
            bank[slot] = (*features(frame), start, boost[0], actions[start, 2]-1.,
                          actions[start+2, 2]-1., dive[0])
            stamps[slot] = stamp
            count += 1
        self.recent.copy_(torch.from_numpy(stamps))
        self.profiles.copy_(torch.from_numpy(bank))
        self.examples.fill_(count)


def proposals(frame, bank):
    gaps = np.sum((bank[:, :5]-features(frame))**2, axis=1)
    order = np.argsort(gaps)
    # Retarget the closest successful aerial, then vary its fine pitch and
    # flight timing for a different closing speed or goalkeeper depth.
    nearby = bank[order[gaps[order] < gaps[order[0]]+1.5], 5:]
    seen = set()
    for sample in nearby:
        profile = tuple(sample)
        if profile not in seen:
            seen.add(profile)
            yield profile
    start, boost, lift, brake, dive = nearby[0]
    for n in (0, 1, -1):
        for trim in (0., .02, -.02, .04, -.04, .06, .09, .125, -.12, -.18):
            for shift in (0, -1, 1, -2, 2, -3, 3):
                profile = (start, boost+n, lift, _axis(brake+trim), dive+shift)
                if profile not in seen:
                    seen.add(profile)
                    yield profile


def plan_bumps(actor, states):
    model = getattr(getattr(actor, "actor", actor), "bump_aim", None)
    if not isinstance(model, BumpAim) or int(model.examples[0]) < 24:
        return None
    bank = model.profiles[:int(model.examples[0])].cpu().numpy()
    paths = {}
    for i, x in enumerate(states):
        frame = observed(x)
        if frame:
            path = aim(frame, frame.others[0], proposals(frame, bank))
            if path:
                paths[i] = path
    if not paths:
        return None

    def apply(rows, actions, indices, tick):
        for x, a, i in zip(rows, actions, indices, strict=True):
            if i not in paths:
                continue
            if x[36] or not (x[FAMILY] and x[TASK]):
                del paths[i]
            elif tick >= len(paths[i]):
                # Release thrust at the bump and let the ball finish.
                a[:] = (1., 1., 1., 1., 1., 0., 0., 0.)
            else:
                cmd = paths[i][tick]
                a[:] = (1.+cmd.throttle, 1.+cmd.steer, 1.+cmd.pitch, 1., 1., cmd.jump, cmd.boost, 0.)
    return apply
