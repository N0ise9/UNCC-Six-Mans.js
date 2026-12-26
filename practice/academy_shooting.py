"""Calibrate how to aim and unwind a ground strike from qualifying practice."""
from math import atan2, hypot

import numpy as np
import torch
from torch import nn

import academy_strike
from academy_feedback import direct_instructor, requirements
from neural_features import OBJECTIVES

SHOTS = ("ground", "direction", "placement")


def _open_side(row):
    # Rival positions in the observation are relative to the learner and
    # sorted by distance. The central defender marks the closed lane.
    rivals = [row[19]+row[i] for i in range(76, 133, 19) if row[i+18]]
    return (-1 if min(rivals, key=abs) > 0 else 1) if rivals else 0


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

    def __init__(self, name="ground"):
        super().__init__()
        self.name = name
        self.family, self.task = OBJECTIVES[name]
        self.register_buffer("examples", torch.tensor(0))
        self.register_buffer("steering", torch.zeros(3, 3, dtype=torch.float64))
        self.register_buffer("cuts", torch.zeros(5, 5, dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(6, dtype=torch.float64))

    def fit(self, demos, skill, stage):
        turns, offsets = [], []
        for row in demos:
            if (not row["success"] or "approach" not in row or not direct_instructor(row, allow_missing=True)
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            first = row["states"][0]
            if not (first[self.family] and first[self.task]):
                continue
            cut, arc = row["approach"]
            for x, a in zip(row["states"], row["actions"], strict=True):
                if x[35] and not x[8] and x[13]*6000 < 600 and abs(a[1]-1.) < .9999:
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
    model = getattr(actor, "actor", actor)
    lines = {}
    for name in SHOTS:
        shooting = getattr(model, "shooting" if name == "ground" else name+"_aim", None)
        if not isinstance(shooting, Shooting) or int(shooting.examples) < 24:
            continue
        gain, damping, *offsets = shooting.weights.tolist()
        if not (0. < gain <= 25. and -5. <= damping < 0.):
            continue
        family, task = OBJECTIVES[name]
        for i, row in enumerate(states):
            if row[family] and row[task] and row[35] and not row[8]:
                data = _observe(row)
                side = 0 if name == "ground" else _open_side(row)
                if name != "ground" and not side:
                    continue
                cut = float(_alignment(data) @ offsets)
                line = academy_strike.plan(data, (gain, damping), max(-150., min(150., cut)),
                                           skill=name, side=side)
                lines[i] = line, family, task
    if not lines:
        return None

    def drive(x, actions, indices):
        for state, action, i in zip(x, actions, indices, strict=True):
            if i not in lines:
                continue
            line, family, task = lines[i]
            if state[family] and state[task] and state[35] and not state[8] and state[13]*6000 < 600:
                # The policy retains the pedal, jump, handbrake and air axes.
                steer, boost = line.drive(_observe(state))
                action[1], action[6] = 1.+steer, boost
    return drive
