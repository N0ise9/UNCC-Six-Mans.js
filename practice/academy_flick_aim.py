"""Transfer verified catch, jump and dodge timings to new moving carries."""
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from academy_flick import FLICKS, aim, lead
from academy_pressure_aim import _frame as _pressure_frame
from academy_strikers import _pose
from neural_features import OBJECTIVES


CAPACITY = 192
# Verified instructor repairs of failed practice carries survive the
# fast turnover of the general bank. Keep only their control parameters.
REPAIRS = 48
FIELDS = 14


def _features(frame):
    m = frame.me
    x, y, z = (a-b for a, b in zip(frame.ball, m.pos))
    return (x/24., y/18., z/55., frame.velocity[0]/55.,
            (m.vel[1]-frame.velocity[1])/70., m.vel[1]/180.)


def _sample(key, row):
    x = row["states"][0]
    family, task = OBJECTIVES[key]
    if not (x[family] and x[task] and x[35]) or x[8] or x[36]:
        return
    actions = row["actions"]
    jumps = np.flatnonzero(actions[:, 5])
    hits = np.flatnonzero(row["states"][:, 8])
    if len(jumps) < 2 or not len(hits):
        return
    lift, dodge = int(jumps[0]), int(jumps[-1])
    hold = lift-int(hits[0])
    burn = int(np.count_nonzero(actions[lift:dodge, 6]))
    side = 1.-float(actions[dodge, 3])
    if hold < 3 or not burn or dodge-lift < 2:
        return
    frame = _pose(x)
    correction = float(actions[0, 1])-1.-lead(frame)
    pedal = float(actions[0, 0])-1.
    windup = (float(actions[lift-1, 1])-1.)*side
    return (*_features(frame), correction, row["flickBalance"], burn, side, hold, dodge-lift, pedal, windup)


class FlickAim(nn.Module):
    """Bounded practice evidence, separate for each release technique."""
    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(len(FLICKS), dtype=torch.long))
        self.register_buffer("recent", torch.full((len(FLICKS), CAPACITY), -1, dtype=torch.long))
        self.register_buffer("profiles", torch.zeros(len(FLICKS), CAPACITY, FIELDS, dtype=torch.float64))
        self.register_buffer("corrections", torch.zeros(len(FLICKS), dtype=torch.long))
        self.register_buffer("repairs", torch.zeros(len(FLICKS), REPAIRS, FIELDS, dtype=torch.float64))

    @staticmethod
    def upgrade(weights, prefix):
        old = weights.get(prefix+"profiles")
        if old is not None and old.shape[-1] == 12:
            # Earlier profiles used the default pedal and no takeoff steer.
            profiles = torch.nn.functional.pad(old, (0, 2))
            profiles[..., 12] = 2.  # Outside [-1,1] means use the approach controller.
            weights[prefix+"profiles"] = profiles
            weights[prefix+"corrections"] = old.new_zeros(len(FLICKS), dtype=torch.long)
            weights[prefix+"repairs"] = old.new_zeros(len(FLICKS), REPAIRS, FIELDS)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self.upgrade(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def fit(self, key, demos, skill, stage, *, trials=()):
        i = FLICKS.index(key)
        count = int(self.examples[i])
        seen = self.recent[i].cpu().numpy().copy()
        profiles = self.profiles[i].cpu().numpy().copy()
        corrections = int(self.corrections[i])
        repairs = self.repairs[i].cpu().numpy().copy()
        for index, row in enumerate(demos):
            if ("flickBalance" not in row or not direct_instructor(row) or not row["success"]
                    or row["error"] > 2.
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            stamp = crc32(row["states"][0, 9:36].tobytes())
            if stamp in seen:
                continue
            profile = _sample(key, row)
            if profile is None or not np.isfinite(profile).all():
                continue
            profiles[count % CAPACITY] = profile
            seen[count % CAPACITY] = stamp
            count += 1
            # Extra rehearsal rows have no paired learner attempt. An
            # unseen test never enters either bank.
            if index < len(trials):
                attempt = trials[index]
                if ((not attempt["success"] or attempt["error"] > 2.)
                        and np.array_equal(attempt["states"][0], row["states"][0])):
                    repairs[corrections % REPAIRS] = profile
                    corrections += 1
        self.corrections[i].fill_(corrections)
        self.repairs[i].copy_(torch.from_numpy(repairs))
        self.examples[i].fill_(count)
        self.recent[i].copy_(torch.from_numpy(seen))
        self.profiles[i].copy_(torch.from_numpy(profiles))


def _candidates(frame, bank, repairs=None):
    features = _features(frame)
    nearest = np.argsort(np.sum((bank[:, :6]-features)**2, axis=1))
    profiles = bank[nearest[:36], 6:].tolist()
    if repairs is not None and len(repairs):
        closest = np.argsort(np.sum((repairs[:, :6]-features)**2, axis=1))
        for i, idx in enumerate(closest[:6]):
            profiles.insert(3*i+1, repairs[idx, 6:].tolist())
    yield from profiles
    profiles = [p[:6] for p in profiles]
    # A softer feed often lands farther back on the hood. Every top-level
    # example may use the same release time, leaving the shorter approaches
    # without a match. Probe the adjacent hold with each learned launch.
    for steer, balance, burn, side, hold, dodge in profiles[:18]:
        yield steer, balance, burn, side, hold+1, dodge
        if hold > 3:
            yield steer, balance, burn, side, hold-1, dodge
    # Reflect the learned launch across the ball line, then search either
    # side of the catch when the new pass falls between known approaches.
    for steer, balance, burn, side, hold, dodge in profiles[:18]:
        yield -steer, balance, burn, -side, hold, dodge
    for offset in (-.055, .055, -.11, .11):
        for steer, balance, burn, side, hold, dodge in profiles[:16]:
            yield steer+offset, balance, burn, side, hold, dodge


def plan_flicks(actor, states):
    model = getattr(getattr(actor, "actor", actor), "flick_aim", None)
    if not isinstance(model, FlickAim):
        return None
    plans = {}
    for i, key in enumerate(FLICKS):
        count = int(model.examples[i])
        if count < 24:
            continue
        family, task = OBJECTIVES[key]
        bank = model.profiles[i, :count].cpu().numpy()
        repairs = model.repairs[i, :int(model.corrections[i])].cpu().numpy()
        for j, x in enumerate(states):
            if not (x[family] and x[task] and x[35]) or x[8] or x[36]:
                continue
            frame = _pressure_frame(x, all_rivals=True)
            path = aim(key, frame, _candidates(frame, bank, repairs))
            if path:
                plans[j] = family, task, path
    if not plans:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in plans:
                continue
            family, task, path = plans[i]
            if tick >= len(path) or x[36] or not (x[family] and x[task]):
                del plans[i]
                continue
            cmd = path[tick]
            action[:] = (1.+cmd.throttle, 1.+cmd.steer, 1.+cmd.pitch, 1.+cmd.yaw, 1.+cmd.roll,
                         cmd.jump, cmd.boost, cmd.handbrake)
    return apply
