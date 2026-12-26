"""Fit rebound approach and jump timing from qualified practice only."""
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from academy_rebound import Return, aim, approach
from academy_strikers import _pose
from neural_features import OBJECTIVES


FAMILY, TASK = OBJECTIVES["trajectory"]


def _features(frame):
    # Mirror the two walls. Faster crosses can reach the car before the
    # second bounce. The angle to goal changes with depth independently.
    x, y, z = frame.ball
    speed = abs(frame.velocity[0])
    return (1., (speed-1570.)/250., max(0., speed-1620.)/230.,
            (abs(x)-3240.)/110., abs(x)/(5120.-y), frame.velocity[2]/100.)


def _sample(row):
    states, actions = row["states"], row["actions"]
    x = states[0]
    if not (x[FAMILY] and x[TASK] and x[35]) or x[8]:
        return None
    start = _pose(x)
    side = 1 if start.ball[0] > 0 else -1
    turns = np.flatnonzero(side*states[:, 12] < 0.)
    if not len(turns) or not 0 < turns[0] < len(states)-1:
        return None
    n = int(turns[0])
    cut = row["reboundCut"]
    samples = []
    launch = previous = None
    for state, action in zip(states[n:], actions[n:], strict=True):
        frame = _pose(state)
        m = frame.me
        eta, angle = approach(1, side, cut, m.pos, m.vel[1], m.yaw, frame.ball, frame.velocity)
        if action[5] and launch is None:
            # Takeoff lies between the final grounded decision and the
            # first jump. Do not count later frames holding the button.
            launch = eta if previous is None else .5*(previous+eta)
        previous = eta
        if state[35] and abs(action[1]-1.) < .999:
            samples.append((angle, m.angular[2], action[1]-1.))
    if launch is None or not samples:
        return None
    turn = -side*float((actions[:n, 1]-1.).mean())
    pedal = float(actions[n:, 0].max()-1.)
    return (*_features(start), cut), samples, (turn, pedal, launch)


class ReboundAim(nn.Module):
    """Keep small least-squares statistics instead of storing full trajectories."""

    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.tensor(0))
        self.register_buffer("recent", torch.full((512,), -1, dtype=torch.long))
        self.register_buffer("cuts", torch.zeros(7, 7, dtype=torch.float64))
        self.register_buffer("turns", torch.zeros(3, 3, dtype=torch.float64))
        self.register_buffer("motion", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(8, dtype=torch.float64))

    def fit(self, demos, skill, stage):
        count = int(self.examples)
        seen = self.recent.cpu().numpy().copy()
        cuts, turns, motion = [], [], []
        for row in demos:
            if (not row["success"] or not direct_instructor(row) or "reboundCut" not in row
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            key = crc32(row["states"][0, 9:36].tobytes())
            if key in seen:
                continue
            sample = _sample(row)
            if sample is None:
                continue
            seen[count % len(seen)] = key
            count += 1
            cuts.append(sample[0])
            turns.extend(sample[1])
            motion.append(sample[2])
        if not cuts:
            return
        weights = []
        for buffer, samples, ridge in ((self.cuts, cuts, .03), (self.turns, turns, 1.e-8)):
            mat = np.asarray(samples, dtype=np.float64)
            moments = buffer.cpu().numpy() + mat.T @ mat
            fit = np.linalg.solve(moments[:-1, :-1] + ridge*np.eye(len(moments)-1), moments[:-1, -1])
            if not np.isfinite(fit).all():
                raise ValueError("Non-finite rebound calibration")
            buffer.copy_(torch.from_numpy(moments))
            weights.extend(fit)
        self.examples.fill_(count)
        self.recent.copy_(torch.from_numpy(seen))
        self.weights.copy_(self.weights.new_tensor(weights))
        self.motion.add_(self.motion.new_tensor(np.sum(motion, axis=0)))


def plan_returns(actor, states):
    model = getattr(getattr(actor, "actor", actor), "rebound", None)
    if not isinstance(model, ReboundAim) or int(model.examples) < 24:
        return None
    *weights, gain, damping = model.weights.tolist()
    turn, pedal, launch = (model.motion / model.examples).tolist()
    if not (0. < gain < 24. and -3. < damping < 0. and .2 < turn <= 1. and 0. < pedal <= 1.):
        return None
    # Refine a learned timing by whole controller decisions. High ramp
    # rebounds can require a much earlier jump to meet the falling ball.
    timings = [launch + i/15 for i in (0, 1, -1, 2, -2, 3, 4, 5, 6, 7, 8) if launch + i/15 > 0.]
    lines = {}
    for i, x in enumerate(states):
        if not (x[FAMILY] and x[TASK] and x[35]) or x[8]:
            continue
        frame = _pose(x)
        side = 1 if frame.ball[0] > 0 else -1
        if side*frame.velocity[0] <= 500. or frame.ball[1] >= 5120.:
            continue
        cut = float(np.dot(_features(frame), weights))
        line = aim(frame, Return(side, cut, launch, gain, damping, turn, pedal), timings)
        if line:
            lines[i] = line
    if not lines:
        return None

    def apply(rows, actions, indices):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in lines:
                continue
            if x[8] or x[36] or not (x[FAMILY] and x[TASK]):
                del lines[i]
                continue
            command = lines[i](_pose(x))
            action[:] = (1.+command.throttle, 1.+command.steer, 1., 1., 1., command.jump, 0., 0.)
    return apply
