"""Learn fine throttle, steering and boost timing from qualified dribbles."""
import numpy as np
import torch
from torch import nn

from academy_feedback import requirements
from neural_dribble import geometry
from neural_features import OBJECTIVES


DRIBBLES = ("ground_dribble", "bounce_dribble")


def _features(states, bounce):
    rows = [geometry(bounce, x[9]*5200, x[10]*5200, (x[11]+x[21])*5200,
                     x[12]*6000, x[13]*6000, x[14]*6000, x[22]*2300, x[23]*2300,
                     x[25], x[26], x[33]*6) for x in states[:, :34].astype(np.float64)]
    return tuple(map(np.asarray, zip(*rows)))


class Dribble(nn.Module):
    """Calibrate independent control gains for a hood carry and a timed pop."""

    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(2, dtype=torch.long))
        self.register_buffer("drive", torch.zeros(2, 5, 5, dtype=torch.float64))
        self.register_buffer("steer", torch.zeros(2, 4, 4, dtype=torch.float64))
        self.register_buffer("gains", torch.zeros(2, 7, dtype=torch.float64))
        self.register_buffer("burst", torch.tensor([-1., 2.]))

    def fit(self, key, demos, skill, stage):
        i = DRIBBLES.index(key)
        family, task = OBJECTIVES[key]
        rows = [r for r in demos if r["success"] and r.get("proposals", 1) == 1
                and r["states"][0, family] and r["states"][0, task]
                and all(requirements(skill, stage, r["error"], r["seconds"],
                                     r["efficiency"], r["stability"]).values())]
        if not rows:
            return
        states = np.concatenate([r["states"] for r in rows])
        actions = np.concatenate([r["actions"] for r in rows])
        drive, steer, close = _features(states, i == 1)
        gains = []
        for axis, features, buffer in ((0, drive, self.drive), (1, steer, self.steer)):
            # Saturated inputs don't identify a response gain.
            label = actions[:, axis] - 1.
            data = np.column_stack((features, label))[np.abs(label) < .9999]
            moments = buffer[i].cpu().numpy() + data.T @ data
            fit = np.linalg.solve(moments[:-1, :-1] + np.eye(features.shape[1])*1.e-8,
                                  moments[:-1, -1])
            if not np.isfinite(fit).all():
                raise ValueError("Invalid dribble calibration")
            gains.extend(fit)
            buffer[i].copy_(torch.from_numpy(moments))
        self.gains[i].copy_(torch.tensor(gains, dtype=torch.float64))
        self.examples[i] += len(rows)
        if i == 1:
            # Learn the boost boundary on approach. Ignore early demands
            # that were met on throttle alone before the drop.
            burn = actions[:, 6] > 0
            demand = actions[:, 0] - 1.
            self.burst[0] = float(demand[close & ~burn].max(initial=float(self.burst[0])))
            self.burst[1] = float(demand[close & burn].min(initial=float(self.burst[1])))

    def apply(self, states, choices):
        family = OBJECTIVES[DRIBBLES[0]][0]
        ground = (states[:, family] > 0) & (states[:, 35] > 0)
        if not ground.any():
            return
        for i, key in enumerate(DRIBBLES):
            use = ground & (states[:, OBJECTIVES[key][1]] > 0)
            if not use.any() or int(self.examples[i]) < 24:
                continue
            drive, steer, close = _features(states[use], i == 1)
            gains = self.gains[i].cpu().numpy()
            throttle = drive @ gains[:4]
            choices[use, 0] = 1. + throttle.clip(-1., 1.)
            choices[use, 1] = 1. + (steer @ gains[4:]).clip(-1., 1.)
            if i == 1 and float(self.burst[1]) <= 1.:
                choices[use, 6] = close & (throttle > float(self.burst.mean()))
