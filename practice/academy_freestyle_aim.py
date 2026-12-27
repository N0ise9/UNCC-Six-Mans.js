"""Transfer compact timing and steering fits from verified dash demonstrations."""

from math import atan2, degrees, hypot
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from academy_finishing import _inputs, _reset
from academy_strikers import _pose
from arena import Controls
from neural_features import OBJECTIVES


DASHES = ("horse_dash", "hel_jump", "sonic_flip")
CAPACITY = 192
FIELDS = 32


def _speed(x):
    return hypot(x[22], x[23])*2300.


def _timing(key, row):
    x, y = row["states"], row["actions"]
    jumps = np.flatnonzero(y[:, 5])
    if len(jumps) != (2 if key == "hel_jump" else 4) or np.any(np.diff(jumps) < 2):
        return None
    # Pitch changes are relative to the first jump. Hold the final
    # command through the landing instead of storing an entire replay.
    lift = int(jumps[0])
    pitch = y[lift:, 2] - 1.
    edges = np.r_[0, np.flatnonzero(np.diff(pitch))+1]
    if len(edges) > 8:
        return None
    profile = np.zeros(FIELDS)
    profile[:2] = _speed(x[0]), lift
    profile[2:6] = -1.
    profile[2:2+len(jumps)] = jumps-lift
    profile[6:14] = 100.
    profile[6:6+len(edges)] = edges
    profile[14:14+len(edges)] = pitch[edges]
    if key == "hel_jump":
        lean, burn = np.flatnonzero(y[:, 4]-1.), np.flatnonzero(y[:, 6])
        if not len(lean) or not len(burn) or lift < 2:
            return None
        profile[22:29] = (y[0, 0]-1., y[lift-1, 0]-1., lean[0]-lift,
                          lean[-1]-lift, y[lean[0], 4]-1., burn[0]-lift, _speed(x[lift]))
    elif key == "sonic_flip":
        # Fit feedback from unsaturated steering samples. Store gains,
        # not the original steering sequence for a different heading.
        steer = y[:lift, 1].astype(float)-1.
        moving = np.flatnonzero(steer)
        if len(moving):
            stop = moving[-1]+1
            use = moving[np.abs(steer[moving]) < .999]
            design = np.column_stack((np.arctan2(x[use, 25], x[use, 26]), x[use, 33]*6.))
            gains, _, rank, _ = np.linalg.lstsq(design, steer[use], rcond=None)
            if rank == 2:
                profile[22:25] = stop, *gains
    return profile


class FreestyleAim(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(len(DASHES), dtype=torch.long))
        self.register_buffer("recent", torch.full((len(DASHES), CAPACITY), -1, dtype=torch.long))
        self.register_buffer("profiles", torch.zeros(len(DASHES), CAPACITY, FIELDS, dtype=torch.float64))

    def fit(self, key, demos, skill, stage):
        i = DASHES.index(key)
        count = int(self.examples[i])
        seen = self.recent[i].cpu().numpy().copy()
        bank = self.profiles[i].cpu().numpy().copy()
        family, task = OBJECTIVES[key]
        for row in demos:
            if (not direct_instructor(row) or not row["success"] or row["error"] > 2.
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            start = row["states"][0]
            if not (start[family] and start[task] and start[35]) or start[8] or start[36]:
                continue
            stamp = crc32(start[9:36].tobytes())
            if stamp in seen:
                continue
            profile = _timing(key, row)
            if profile is None or not np.isfinite(profile).all():
                continue
            bank[count % CAPACITY] = profile
            seen[count % CAPACITY] = stamp
            count += 1
        self.profiles[i].copy_(torch.from_numpy(bank))
        self.recent[i].copy_(torch.from_numpy(seen))
        self.examples[i].fill_(count)


def _command(p, tick, hel):
    t = tick-int(p[1])
    jump = t >= 0 and t in p[2:6]
    edge = np.searchsorted(p[6:14], t, side="right") - 1
    pitch = p[14+edge] if edge >= 0 else 0.
    if not hel:
        return Controls(throttle=1., pitch=pitch, jump=jump)
    pedal = p[22] if tick == 0 else p[23] if t == -1 else 0.
    roll = p[26] if p[24] <= t <= p[25] else 0.
    return Controls(throttle=pedal, pitch=pitch, roll=roll, jump=jump, boost=t >= p[27])


def _drift(frame, profile):
    """Compare observed launch-plane drift after the low backward dodge."""
    arena, car = _reset(frame)
    dodge = int(profile[1]+profile[3])
    for tick in range(dodge+40):
        cmd = _command(profile, tick, True)
        car.set_controls(_inputs(cmd))
        arena.step(8)
        if tick <= dodge:
            continue
        state = car.get_state()
        if state.pos.z > 300 and state.vel.z > 220 and state.has_flip_or_jump() and not state.is_on_ground:
            forward = state.rot_mat.forward
            v = state.vel
            norm = max(.001, hypot(forward.x, forward.y))
            lateral = abs(v.x*forward.y-v.y*forward.x)/norm
            ahead = (v.x*forward.x+v.y*forward.y)/norm
            return degrees(atan2(lateral, hypot(ahead, v.z)))
    return 180.


def _adapt(profile, speed):
    # Match the demonstrated takeoff speed. At 15 Hz one decision of
    # braking takes about 230 uu/s off, coasting about 34. A short final
    # throttle pulse trims the remainder before the suspension unloads.
    target = profile[28]
    brake = speed-target > 195.
    after = speed-(230. if brake else 34.)
    coast = max(0, int(np.ceil((after-target)/34.)))
    pedal = max(0., min(1., (target-(after-34.*coast))/84.))
    trial = profile.copy()
    trial[1] = 2+coast
    trial[22] = -1. if brake else 0.
    trial[23] = float(np.float32(1.+max(.02, pedal)))-1.
    return trial


def _hel(x, bank, order):
    # A few units of extra speed can change which wheels reach the pitch
    # after the dodge. Test neighboring launch timings and adjust the final
    # pedal for the difference between the demonstrated and actual run-up.
    frame = _pose(x)
    speed = _speed(x)
    best, choice = float("inf"), bank[order[0]]
    for idx in order[:8]:
        p = bank[idx]
        # A very light pedal releases engine braking. Try that boundary
        # explicitly when the nearest launch still slides off its axis.
        trim = p.copy()
        trim[23] = .125 if p[23] else float(np.float32(1.02))-1.
        for trial in (p, trim, _adapt(p, speed)):
            drift = _drift(frame, trial)
            if drift < best:
                best, choice = drift, trial
                if best < 1.:
                    return choice
    return choice


def plan_freestyle(actor, states):
    model = getattr(getattr(actor, "actor", actor), "freestyle_aim", None)
    if not isinstance(model, FreestyleAim):
        return None
    plans = {}
    for i, key in enumerate(DASHES):
        count = int(model.examples[i])
        if count < 24:
            continue
        family, task = OBJECTIVES[key]
        bank = model.profiles[i, :count].cpu().numpy()
        align = None
        if key == "sonic_flip":
            measured = bank[bank[:, 22] > 0.]
            if len(measured):
                align = np.median(measured[:, 22:25], axis=0)
        for j, x in enumerate(states):
            if not (x[family] and x[task] and x[35]) or x[8] or x[36]:
                continue
            order = np.argsort(np.abs(bank[:, 0]-_speed(x)))
            row = _hel(x, bank, order) if key == "hel_jump" else bank[order[0]]
            plans[j] = key, row, align
    if not plans:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, index in zip(rows, actions, indices, strict=True):
            if index not in plans:
                continue
            key, p, align = plans[index]
            family, task = OBJECTIVES[key]
            t = tick-int(p[1])
            if t > max(p[2:6])+40 or x[36] or not (x[family] and x[task]):
                del plans[index]
                continue
            cmd = _command(p, tick, key == "hel_jump")
            steer = 0.
            if align is not None and tick < align[0]:
                steer = max(-1., min(1., align[1]*atan2(x[25], x[26])+align[2]*x[33]*6.))
            action[:] = (1.+cmd.throttle, 1.+steer, 1.+cmd.pitch, 1., 1.+cmd.roll, cmd.jump, cmd.boost, 0.)
    return apply
