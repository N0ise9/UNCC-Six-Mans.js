"""Fit flight controls to verified practice without retaining complete plays."""
from dataclasses import replace
from math import atan2, cos, hypot, pi, sin
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from academy_flight import FLIGHTS, aim
from academy_strikers import _pose
from arena import Car
from neural_features import OBJECTIVES


def _start(x, key):
    family, task = OBJECTIVES[key]
    if (not (x[family] and x[task]) or x[8] or x[36]
            or bool(x[35]) != (key in ("fast_aerial", "wall_shot")) or x[10] < .1):
        return None
    frame = _pose(x)
    if key == "wall_shot":
        # All three opposing slots are relative to the observer. The most
        # distant defender can intercept the shot after it crosses the field.
        rivals = []
        for start in range(76, 133, 19):
            row = x[start:start+19]
            if row[18] and not row[17]:
                pos = tuple(a + float(b)*5200. for a, b in zip(frame.me.pos, row[:3]))
                vel = tuple(float(v)*2300. for v in row[3:6])
                rivals.append(Car(len(rivals)+1, 1, pos, vel, atan2(row[7], row[6]),
                                  float(row[15])*100., grounded=bool(row[16])))
        frame = replace(frame, others=tuple(rivals))
    yaw = frame.me.yaw
    pitch = atan2(x[27], hypot(x[25], x[26]))
    roll = atan2((cos(yaw)*x[29]-sin(yaw)*x[28])*cos(pitch), x[30])
    return replace(frame, me=replace(frame.me, grounded=bool(x[35]), pitch=pitch, roll=roll))


def _features(frame):
    car = frame.me
    x, y, z = frame.ball
    vx = frame.velocity[0]
    t = (y-car.pos[1]-155.)/1550.
    lead = x-car.pos[0] + (vx-car.vel[0])*t
    return np.array([1., t-.8, lead/100., x/600., vx/200., car.vel[0]/350.,
                     car.yaw-pi/2, car.roll, (z-car.pos[2])/800.])


class FlightAim(nn.Module):
    def __init__(self):
        super().__init__()
        n = len(FLIGHTS)
        self.register_buffer("examples", torch.zeros(n, dtype=torch.long))
        self.register_buffer("recent", torch.full((n, 512), -1, dtype=torch.long))
        self.register_buffer("moments", torch.zeros(n, 12, 12, dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(n, 9, 3, dtype=torch.float64))

    def fit(self, key, demos, skill, stage):
        i = FLIGHTS.index(key)
        count = int(self.examples[i])
        seen = self.recent[i].cpu().numpy().copy()
        samples = []
        for row in demos:
            if ("flightAim" not in row or not direct_instructor(row) or not row["success"]
                    or row["error"] > 2. or not all(requirements(skill, stage, row["error"],
                             row["seconds"], row["efficiency"], row["stability"]).values())):
                continue
            x = row["states"][0]
            stamp = crc32(x[9:36].tobytes())
            if stamp in seen:
                continue
            frame = _start(x, key)
            if frame is None:
                continue
            samples.append((*_features(frame), *row["flightAim"]))
            seen[count % len(seen)] = stamp
            count += 1
        if samples:
            design = np.asarray(samples, dtype=np.float64)
            moments = self.moments[i].cpu().numpy() + design.T @ design
            weights = np.linalg.solve(moments[:9, :9]+.03*np.eye(9), moments[:9, 9:])
            if not np.isfinite(weights).all():
                raise ValueError("Invalid aerial approach fit")
            self.moments[i].copy_(torch.from_numpy(moments))
            self.weights[i].copy_(torch.from_numpy(weights))
            self.recent[i].copy_(torch.from_numpy(seen))
            self.examples[i].fill_(count)


def plan_flights(actor, states):
    model = getattr(getattr(actor, "actor", actor), "flight_aim", None)
    if not isinstance(model, FlightAim):
        return None
    paths = {}
    for i, key in enumerate(FLIGHTS):
        if int(model.examples[i]) < 24:
            continue
        weights = model.weights[i].cpu().numpy()
        for row, x in enumerate(states):
            frame = _start(x, key)
            if frame is None:
                continue
            turn, tilt, bank = _features(frame) @ weights
            # Forecast only the trained maneuver from observed car and ball
            # state. No access to the instructor, scenario seed or grading.
            paths[row] = key, aim(frame, key, turn, tilt, bank)
    if not paths:
        return None

    def apply(rows, actions, indices, tick):
        for row, action, i in zip(rows, actions, indices, strict=True):
            if i not in paths:
                continue
            key, path = paths[i]
            family, task = OBJECTIVES[key]
            if tick >= len(path) or row[8] or row[36] or not (row[family] and row[task]):
                del paths[i]
                continue
            cmd = path[tick]
            action[:] = (1.+cmd.throttle, 1.+cmd.steer, 1.+cmd.pitch, 1.+cmd.yaw, 1.+cmd.roll,
                         cmd.jump, cmd.boost, 0.)
    return apply
