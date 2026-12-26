"""Learn carry timing, pedal, boost and steering from verified practice only."""
from collections import Counter
from dataclasses import replace
from math import atan2, cos, hypot, remainder, sin, tau
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_carry import CARRIES, aim, heading, intercept
from academy_feedback import direct_instructor, requirements
from academy_strikers import _pose
from neural_features import OBJECTIVES


def _start(x, key):
    family, task = OBJECTIVES[key]
    if (not (x[family] and x[task]) or x[8] or x[36]
            or bool(x[35]) != (key == "ground_air") or x[10] < .025):
        return None
    frame = _pose(x)
    yaw = frame.me.yaw
    pitch = atan2(x[27], hypot(x[25], x[26]))
    roll = atan2((cos(yaw)*x[29]-sin(yaw)*x[28])*cos(pitch), x[30])
    return replace(frame, me=replace(frame.me, grounded=bool(x[35]), pitch=pitch, roll=roll))


def _profile(frame, actions):
    boost = np.flatnonzero(actions[:, 6])
    if not len(boost):
        return
    start = int(boost[0])
    if frame.me.grounded:
        jumps = np.flatnonzero(actions[:, 5])
        if not len(jumps) or jumps[0]+5 >= len(actions):
            return
        jump = int(jumps[0])
        delta = remainder(heading(frame)-frame.me.yaw, tau)
        if abs(delta) < .01:
            return
        return (jump-intercept(frame), actions[0, 0]-1., actions[jump, 2]-1.,
                actions[jump+5, 2]-1., start-jump, (actions[0, 1]-1.)/delta)
    if start+1 < len(actions):
        return start, 0., actions[start, 2]-1., actions[start+1, 2]-1., 0., 0.


class CarryAim(nn.Module):
    """Keep only recent successful motor parameters, never assessment fields."""
    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(len(CARRIES), dtype=torch.long))
        self.register_buffer("recent", torch.full((len(CARRIES), 512), -1, dtype=torch.long))
        self.register_buffer("profiles", torch.zeros(len(CARRIES), 512, 6, dtype=torch.float64))

    def fit(self, key, demos, skill, stage):
        i = CARRIES.index(key)
        count = int(self.examples[i])
        seen = self.recent[i].cpu().numpy().copy()
        profiles = self.profiles[i].cpu().numpy().copy()
        for row in demos:
            if (not direct_instructor(row) or not row["success"] or row["error"] > 2.
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            x = row["states"][0]
            stamp = crc32(x[9:36].tobytes())
            if stamp in seen:
                continue
            frame = _start(x, key)
            if frame is None:
                continue
            sample = _profile(frame, row["actions"])
            if sample is None or not np.isfinite(sample).all():
                continue
            profiles[count % len(seen)] = sample
            seen[count % len(seen)] = stamp
            count += 1
        self.examples[i].fill_(count)
        self.recent[i].copy_(torch.from_numpy(seen))
        self.profiles[i].copy_(torch.from_numpy(profiles))


def _lines(stats):
    # Bound the number of forecasts even when every recorded fine-control
    # combination is distinct.
    ranked = [profile for profile, _ in Counter(map(tuple, stats[:, :5].tolist())).most_common(48)]
    # Try individual learned combinations first. Recombine observed timings
    # with other successful pitch corrections for unfamiliar approach speeds.
    strokes = list(dict.fromkeys((pulse, brake) for _, _, pulse, brake, _ in ranked))[:12]
    options = dict.fromkeys(ranked)
    for n, pedal, _, _, delay in ranked:
        for pulse, brake in strokes:
            options[n, pedal, pulse, brake, delay] = None
    # Changing approach speed can put the preferred launch between two
    # control frames. Test adjacent decisions with the observed pedal and
    # stick combinations rather than copying a complete start.
    # A high-level bank can contain only the nominal takeoff tick.
    # Leave the normal search order intact and widen the fallback by
    # one more decision for unusually early or late returns.
    original = tuple(options)
    for distance in (1, 2):
        for n, pedal, pulse, brake, delay in original:
            for delta in (distance, -distance):
                options[n+delta, pedal, pulse, brake, delay] = None
    return options


def plan_carries(actor, states):
    model = getattr(getattr(actor, "actor", actor), "carry_aim", None)
    if not isinstance(model, CarryAim):
        return None
    paths = {}
    for i, key in enumerate(CARRIES):
        count = int(model.examples[i])
        if count < 24:
            continue
        data = model.profiles[i, :count].cpu().numpy()
        gain = float(np.median(data[:, -1]))
        choices = _lines(data)
        for j, x in enumerate(states):
            frame = _start(x, key)
            if frame is None:
                continue
            offset = intercept(frame) if frame.me.grounded else 0
            profiles = ((int(n)+offset, pedal, lift, brake, int(delay))
                        for n, pedal, lift, brake, delay in choices)
            paths[j] = key, aim(frame, profiles, gain)
    if not paths:
        return None

    def apply(rows, actions, indices, tick):
        for row, action, i in zip(rows, actions, indices, strict=True):
            if i not in paths:
                continue
            key, path = paths[i]
            family, task = OBJECTIVES[key]
            if tick >= len(path) or row[36] or not (row[family] and row[task]):
                del paths[i]
                continue
            cmd = path[tick]
            action[:] = (1.+cmd.throttle, 1.+cmd.steer, 1.+cmd.pitch, 1.+cmd.yaw,
                         1., cmd.jump, cmd.boost, 0.)
    return apply
