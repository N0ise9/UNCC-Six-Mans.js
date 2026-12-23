"""Calibrate how to aim and unwind a ground strike from qualifying practice."""
from math import atan2, hypot

import numpy as np
import torch
from torch import nn

import academy_strike
from academy_feedback import requirements
from neural_features import OBJECTIVES

FAMILY, TASK = OBJECTIVES["ground"]


def _observe(row):
    # Team-relative car pose, velocity, heading and ball motion. This is the
    # learner's own observation, with no simulation handle or scenario ID.
    x, y = float(row[19])*5200., float(row[20])*5200.
    return (x, y, float(row[22])*2300., float(row[23])*2300., atan2(row[26], row[25]),
            float(row[33])*6., float(row[34])*100., x+float(row[9])*5200., y+float(row[10])*5200.,
            float(row[12])*6000., float(row[13])*6000.)


def _alignment(data):
    x, y, u, v, _, _, _, bx, by, vx, _ = data
    # The shot angle at the ball, momentum across that line, and drift
    # all affect how far around the ball a driver should initially steer.
    return np.array([(bx-x)/max(100., by-y), bx/max(100., 5120.-by),
                     u/max(1., hypot(u, v)), vx/500.])


class Shooting(nn.Module):
    """Persist small normal equations for steering response and preferred cut."""

    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.tensor(0))
        self.register_buffer("steering", torch.zeros(3, 3, dtype=torch.float64))
        self.register_buffer("cuts", torch.zeros(5, 5, dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(6, dtype=torch.float64))

    def fit(self, demos, skill, stage):
        turns, offsets = [], []
        for row in demos:
            if (not row["success"] or "approach" not in row or row.get("proposals", 1) != 1
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            first = row["states"][0]
            if not (first[FAMILY] and first[TASK]):
                continue
            cut, arc = row["approach"]
            for x, a in zip(row["states"], row["actions"], strict=True):
                if x[35] and abs(a[1]-1.) < .9999:
                    angle, rate, _ = academy_strike.bearing(_observe(x), cut, arc)
                    turns.append((angle, rate, a[1]-1.))
            offsets.append((*_alignment(_observe(first)), cut*(1.+arc)/2.15))
        if not turns:
            return
        params = []
        for values, target, decay in ((turns, self.steering, 1.e-8), (offsets, self.cuts, .01)):
            data = np.asarray(values, dtype=np.float64)
            moments = target.cpu().numpy() + data.T @ data
            weights = np.linalg.solve(moments[:-1, :-1] + decay*np.eye(len(moments)-1), moments[:-1, -1])
            if not np.isfinite(weights).all():
                raise ValueError("Non-finite shooting calibration")
            target.copy_(torch.from_numpy(moments))
            params.extend(weights)
        self.weights.copy_(torch.tensor(params, dtype=torch.float64))
        self.examples += len(offsets)


def plan_shots(actor, states):
    """Each fresh approach has its own forecast. Controls still react to observed drift."""
    shooting = getattr(getattr(actor, "actor", actor), "shooting", None)
    if not isinstance(shooting, Shooting) or int(shooting.examples) < 24:
        return None
    gain, damping, *offsets = shooting.weights.tolist()
    if not (0. < gain <= 25. and -5. <= damping < 0.):
        return None
    lines = {}
    for i, row in enumerate(states):
        if row[FAMILY] and row[TASK] and row[35] and not row[8]:
            data = _observe(row)
            cut = float(_alignment(data) @ offsets)
            lines[i] = academy_strike.plan(data, (gain, damping), max(-150., min(150., cut)))
    if not lines:
        return None

    def drive(x, actions, indices):
        for state, action, i in zip(x, actions, indices, strict=True):
            if i in lines and state[FAMILY] and state[TASK] and state[35] and not state[8]:
                # The policy retains the pedal, jump, handbrake and air axes.
                steer, boost = lines[i].drive(_observe(state))
                action[1], action[6] = 1.+steer, boost
    return drive
