"""Fit separate countersteer, boost and jump timings from verified practice."""
from dataclasses import replace
from math import atan2
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from academy_pressure import Approach, HORIZON, PRESSURE, Timing, direction, opponent
from academy_strikers import _pose
from arena import Car
from neural_features import OBJECTIVES


def _frame(row, *, all_rivals=False):
    frame = _pose(row)
    # The first two 19-value car slots are teammates. Head-on contests
    # use the closest rival. A developing play can involve all three.
    rivals = []
    for index in range(3 if all_rivals else 1):
        start = 76 + 19*index
        x = row[start:start+19]
        if not x[18] or x[17]:
            continue
        pos = tuple(a + float(b)*5200. for a, b in zip(frame.me.pos, x[:3]))
        rivals.append(Car(2*index+1, 1, pos, tuple(float(v)*2300. for v in x[3:6]),
                          atan2(x[7], x[6]), float(x[15])*100.))
    return replace(frame, others=tuple(rivals))


def _design(frame):
    lead = abs(frame.me.pos[0]-frame.ball[0])/450.
    rival = opponent(frame)
    pace = -rival.vel[1]/850. if rival else 0.
    return np.array([1., lead, -frame.velocity[1]/660., pace, lead**2])


def _first(mask):
    ticks = np.flatnonzero(mask)
    return int(ticks[0]) if len(ticks) else HORIZON


def _sample(name, row):
    states, actions = row["states"], row["actions"]
    family, task = OBJECTIVES[name]
    x = states[0]
    if not (x[family] and x[task] and x[35]) or x[8] or x[36]:
        return
    frame = _frame(x)
    # Release and drive out after a corner strike. Exclude the entire
    # follow-through from fitting the controls that made the strike.
    actions = actions[:_first(states[:, 8])]
    if len(actions) < 3:
        return
    steer = direction(frame)*(actions[:, 1]-1.)
    switch = _first((steer != steer[1]) & (np.arange(len(steer)) >= 2))
    if switch >= len(steer) or np.any(steer[switch:] != steer[-1]):
        return
    # Re-entry follows the observed touch. Do not fit an absolute jump
    # time from a particular attacker's approach.
    burn, jump = ((HORIZON, HORIZON) if name == "fake_challenge" else
                  (_first(actions[:, 6]), _first(actions[:, 5])))
    brake = HORIZON if name == "fake_challenge" else _first(actions[:, 0] < 1.)
    timing = (switch, round(float(steer[-1]), 4), burn, jump, brake)
    return timing, np.append(_design(frame), steer[1]), float(steer[0])


class PressureAim(nn.Module):
    """Small regression per observed timing. Keep no trajectories or seeds."""

    def __init__(self):
        super().__init__()
        skills, modes = len(PRESSURE), 24
        self.register_buffer("examples", torch.zeros(skills, dtype=torch.long))
        self.register_buffer("recent", torch.full((skills, 512), -1, dtype=torch.long))
        self.register_buffer("profiles", torch.zeros(skills, modes, 5, dtype=torch.float64))
        self.register_buffer("moments", torch.zeros(skills, modes, 6, 6, dtype=torch.float64))
        self.register_buffer("initial", torch.zeros(skills, modes, dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(skills, modes, 5, dtype=torch.float64))

    def fit(self, name, demos, skill, stage):
        i = PRESSURE.index(name)
        count = int(self.examples[i])
        buffers = (self.recent, self.profiles, self.moments, self.initial, self.weights)
        arrays = [buf[i].cpu().numpy().copy() for buf in buffers]
        seen, profiles, moments, initial, weights = arrays
        index = {tuple(p): j for j, p in enumerate(profiles) if moments[j, 0, 0]}
        updated = set()
        for row in demos:
            if (not direct_instructor(row) or not row["success"] or row["error"] > 2.
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            key = crc32(row["states"][0, 9:133].tobytes())
            if key in seen:
                continue
            sample = _sample(name, row)
            if sample is None:
                continue
            timing, vector, start = sample
            if timing not in index and len(index) == len(profiles):
                continue
            j = index.setdefault(timing, len(index))
            profiles[j] = timing
            moments[j] += np.outer(vector, vector)
            initial[j] += start
            seen[count % len(seen)] = key
            updated.add(j)
            count += 1
        if not updated:
            return
        for j in updated:
            m = moments[j]
            weights[j] = np.linalg.solve(m[:-1, :-1]+.01*np.eye(5), m[:-1, -1])
        if not np.isfinite(weights).all():
            raise ValueError("Invalid pressure steering fit")
        for buf, array in zip(buffers, arrays, strict=True):
            buf[i].copy_(torch.from_numpy(array))
        self.examples[i] = count

    def plan(self, name, frame):
        i = PRESSURE.index(name)
        if int(self.examples[i]) < 24:
            return None
        counts = self.moments[i, :, 0, 0].cpu().numpy()
        weights = self.weights[i].cpu().numpy() @ _design(frame)
        profiles = []
        for j in np.argsort(-counts):
            if not counts[j]:
                break
            switch, exit_turn, burn, jump, brake = self.profiles[i, int(j)].tolist()
            timing = Timing(int(switch), exit_turn, int(burn), int(jump))
            initial = float(self.initial[i, int(j)])/counts[j] if name == "challenge" else None
            profiles.append((timing, int(brake), weights[j], initial))
        return Approach(name, frame, profiles) if profiles else None


def plan_pressure(actor, states):
    model = getattr(getattr(actor, "actor", actor), "pressure", None)
    if not isinstance(model, PressureAim):
        return None
    plans = {}
    for i, x in enumerate(states):
        if x[8] or x[36] or not x[35]:
            continue
        for name in PRESSURE:
            family, task = OBJECTIVES[name]
            if x[family] and x[task]:
                frame = _frame(x)
                if name != "corner_clear" and not frame.others:
                    continue
                plan = model.plan(name, frame)
                if plan:
                    plans[i] = plan
    if not plans:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            driver = plans.get(i)
            if driver is None:
                continue
            family, task = OBJECTIVES[driver.name]
            if x[36] or not (x[family] and x[task]):
                del plans[i]
                continue
            cmd = driver.drive(replace(_frame(x), touched=bool(x[8])), tick)
            if cmd is None:
                del plans[i]
            else:
                action[:] = (1.+cmd.throttle, 1.+cmd.steer, 1.+cmd.pitch, 1., 1., cmd.jump, cmd.boost, 0.)
    return apply
