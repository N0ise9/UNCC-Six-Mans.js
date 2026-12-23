"""Learn continuous crossing-ball catches from verified practice trajectories."""
import numpy as np
import torch
from torch import nn

from academy_feedback import requirements
from academy_steering import _relative
from neural_features import OBJECTIVES


FAMILY, TASK = OBJECTIVES["catch"]


def _features(x):
    ahead, side, speed, _, drift, closing, yaw = _relative(x)
    # The forward vector includes roof pitch. Remove that projection for
    # the planar velocity bound, including after suspension compression.
    flat = np.maximum(.01, np.hypot(x[:, 25], x[:, 26]))
    ahead, closing = ahead/flat, closing/flat
    height, vz = 5200.*(x[:, 11] + x[:, 21]), 6000.*x[:, 14]
    # Project to roof height and keep a short response horizon while the
    # ball is resting on the car. All inputs come from the current decision.
    eta = np.maximum(.168, (vz + np.sqrt(vz*vz + 1300.*np.maximum(0., height-147.)))/650.)
    duration = np.maximum(.049, eta*eta)
    drive = np.column_stack(((ahead - eta*closing)/duration, 1./duration))
    steer = np.column_stack((np.arctan2(drift + side/eta, speed), yaw))
    limit = np.clip((427.-closing)*.016, 0., 1.)
    return drive, steer, limit


class Catch(nn.Module):
    """Fit the throttle response, catch point, steering gain and yaw damping."""

    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.tensor(0))
        self.register_buffer("moments", torch.zeros(2, 3, 3, dtype=torch.float64))
        self.register_buffer("gains", torch.zeros(2, 2, dtype=torch.float64))

    def fit(self, demos, skill, stage):
        rows = [r for r in demos if r["success"] and r.get("proposals", 1) == 1
                and r["states"][0, FAMILY] and r["states"][0, TASK]
                and all(requirements(skill, stage, r["error"], r["seconds"],
                                     r["efficiency"], r["stability"]).values())]
        if not rows:
            return
        x = np.concatenate([r["states"] for r in rows])
        y = np.concatenate([r["actions"] for r in rows])[:, :2] - 1.
        drive, steer, limit = _features(x)
        # Clipping hides the requested input and would bias the learned
        # gain. Keep only unclipped labels on the wheels for each axis.
        free = ((y[:, 0] > .0001) & (y[:, 0] < limit-.0001), np.abs(y[:, 1]) < .9999)
        for i, features in enumerate((drive, steer)):
            data = np.column_stack((features, y[:, i]))[free[i] & (x[:, 35] > 0)].astype(np.float64)
            moments = self.moments[i].cpu().numpy() + data.T @ data
            fit = np.linalg.solve(moments[:2, :2] + 1.e-8*np.eye(2), moments[:2, 2])
            if not np.isfinite(fit).all():
                raise ValueError("Invalid Catch calibration")
            self.moments[i].copy_(torch.from_numpy(moments))
            self.gains[i].copy_(torch.from_numpy(fit))
        self.examples += len(rows)

    def apply(self, states, choices):
        use = (states[:, FAMILY] > 0) & (states[:, TASK] > 0) & (states[:, 35] > 0)
        if not use.any() or int(self.examples) < 24:
            return
        drive, steer, limit = _features(states[use])
        gains = self.gains.cpu().numpy()
        choices[use, 0] = 1. + np.clip(drive @ gains[0], 0., limit)
        choices[use, 1] = 1. + np.clip(steer @ gains[1], -1., 1.)
