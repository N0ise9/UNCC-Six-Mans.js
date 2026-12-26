"""Learn strike timings and continuous steering separately from successful practice.

Mixing the steering for a short jump with the timing of a longer dodge can
spoil both. Each observed timing has its own fit. No practice field, random
seed or completed trajectory is retained by this model.
"""
from math import atan2, remainder, tau
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from academy_finishing import refine
from arena import Car, Controls, Frame
from neural_features import OBJECTIVES


FINISHERS = ("power_shot", "flip_shot", "hook_shot")
HORIZON = 18
MODES = 12
FEATURES = 11


def _pose(row):
    """Reconstruct only visible state, with either team attacking positive Y."""
    def vec(start, scale):
        return tuple(float(v)*scale for v in row[start:start+3])

    pos = vec(19, 5200.)
    car = Car(0, 0, pos, vec(22, 2300.), atan2(row[26], row[25]), float(row[34])*100.,
              angular=vec(31, 6.))
    ball = tuple(a+b for a, b in zip(pos, vec(9, 5200.)))
    return Frame(0., car, (), ball, vec(12, 6000.), spin=vec(15, 6.))


def _design(frame):
    """Mirror approaches and learn the steering needed to lead a moving ball."""
    car = frame.me
    x, y, _ = frame.ball
    vx, vy, _ = frame.velocity
    dx, dy = x-car.pos[0], y-car.pos[1]
    lead = dx + .5*vx
    angle = remainder(atan2(dy+.5*vy, lead)-car.yaw, tau)
    sign = 1. if angle >= 0 else -1.
    depth = (dy-1050.)/450.
    across = sign*lead/250.
    target = sign*(x+.5*vx)/550.
    features = np.array([1., depth, depth*depth, across, target, sign*vx/180.,
                         abs(angle), depth*across, depth*target, depth*abs(angle), vy/650.])
    return sign, features


def _motion(row):
    # The first state reporting contact is the observation *after* impact.
    hits = np.flatnonzero(row["states"][:, 8])
    if not len(hits) or not 0 < hits[0] <= HORIZON:
        return None
    actions = row["actions"][:hits[0]]
    turning = np.flatnonzero(abs(actions[:, 1]-1.) > 1.e-5)
    if (not len(turning) or turning[-1]+1 != len(turning)
            or np.ptp(actions[turning, 1]) > 1.e-5 or not np.isfinite(actions).all()):
        return None
    # Group by the actual turn, jump, pitch and boost timing before impact.
    # No labels from coasting or celebrating while the shot travels.
    motion = np.zeros((HORIZON, 8), dtype=np.float32)
    motion[:len(actions)] = actions
    motion[:len(actions), :5] -= 1.
    motion[turning, 1] = 1.
    motion[len(actions):, (0, 6)] = actions[-1, 0]-1., actions[-1, 6]
    return motion, float(actions[0, 1]-1.)


class Strikers(nn.Module):
    def __init__(self):
        super().__init__()
        shape = (len(FINISHERS), MODES)
        self.register_buffer("count", torch.zeros(shape, dtype=torch.long))
        self.register_buffer("recent", torch.full((len(FINISHERS), 512), -1, dtype=torch.long))
        self.register_buffer("motion", torch.zeros(*shape, HORIZON, 8))
        self.register_buffer("moments", torch.zeros(*shape, FEATURES+1, FEATURES+1, dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(*shape, FEATURES, dtype=torch.float64))

    def fit(self, name, demos, skill, stage):
        index = FINISHERS.index(name)
        family, task = OBJECTIVES[name]
        count = self.count[index].cpu().numpy().copy()
        seen = self.recent[index].cpu().numpy().copy()
        motions = self.motion[index].cpu().numpy().copy()
        samples = {}
        for row in demos:
            if (not row["success"] or not direct_instructor(row)
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            x = row["states"][0]
            if not (x[family] and x[task] and x[35] and not x[8]):
                continue
            key = crc32(x[9:36].tobytes())
            if key in seen:
                continue
            result = _motion(row)
            if result is None:
                continue
            motion, turn = result
            slots = np.flatnonzero((motion == motions).all(axis=(1, 2)) | (count == 0))
            if not len(slots):
                continue
            k = int(slots[0])
            seen[int(count.sum()) % len(seen)] = key
            count[k] += 1
            motions[k] = motion
            sign, features = _design(_pose(x))
            samples.setdefault(k, []).append(np.append(features, sign*turn))
        for k, rows in samples.items():
            mat = np.asarray(rows)
            moments = self.moments[index, k].cpu().numpy() + mat.T @ mat
            weights = np.linalg.solve(moments[:-1, :-1] + .005*np.eye(FEATURES), moments[:-1, -1])
            if not np.isfinite(weights).all():
                raise ValueError("Non-finite strike calibration")
            self.moments[index, k].copy_(torch.from_numpy(moments))
            self.weights[index, k].copy_(torch.from_numpy(weights))
        if samples:
            self.count[index].copy_(torch.from_numpy(count))
            self.recent[index].copy_(torch.from_numpy(seen))
            self.motion[index].copy_(torch.from_numpy(motions))


def plan_finishes(actor, states):
    """Forecast the learner's own calibrated run-ups in isolated physics."""
    model = getattr(getattr(actor, "actor", actor), "strikers", None)
    if not isinstance(model, Strikers):
        return None
    plans = {}
    for index, name in enumerate(FINISHERS):
        family, task = OBJECTIVES[name]
        active = np.flatnonzero((states[:, family] > 0) & (states[:, task] > 0) & (states[:, 8] == 0)
                                & (states[:, 35] > 0) & (states[:, 10] > 0) & (states[:, 23] > 0))
        if not len(active):
            continue
        counts = model.count[index].cpu().numpy()
        if counts.sum() < 24:
            continue
        options = []
        for k in np.argsort(-counts):
            if not counts[k]:
                break
            motion = [Controls(*a[:5], *(bool(v) for v in a[5:])) for a in model.motion[index, k].tolist()]
            options.append((motion, model.weights[index, k].cpu().numpy()))
        for i in active:
            frame = _pose(states[i])
            sign, features = _design(frame)
            choices = [(path, sign*float(features @ weights)) for path, weights in options]
            prediction = refine(frame, name, choices, strict=True)
            if prediction is not None:
                plans[i] = family, task, prediction
    if not plans:
        return None

    def apply(x, actions, indices, tick):
        if tick >= HORIZON:
            return
        for state, action, i in zip(x, actions, indices, strict=True):
            if i not in plans:
                continue
            family, task, path = plans[i]
            if state[8] or state[36] or not (state[family] and state[task]):
                del plans[i]
                continue
            c = path[tick]
            action[:] = (1.+c.throttle, 1.+c.steer, 1.+c.pitch, 1.+c.yaw, 1.+c.roll,
                         c.jump, c.boost, c.handbrake)
    return apply
