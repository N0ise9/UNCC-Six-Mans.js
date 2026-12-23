"""Fit continuous steering from qualified ground approaches during practice."""
import numpy as np
import RocketSim as rs
import torch
from torch import nn

from academy_feedback import requirements
from neural_features import OBJECTIVES, V3_WIDTH


ROUTES = ("boost", "small_pads")
PER_STEP = rs.RLConst.BOOST_USED_PER_SECOND / 15.


def _features(key, x):
    # All positions and orientation vectors are in the team's attack frame.
    fx, fy = x[:, 25], x[:, 26]
    if key == "small_pads":
        # Look through the centre line. The ball is off to the side and is
        # not the steering target while driving through successive pads.
        dx, dy = -5200.*x[:, 19], 370.
    else:
        dx, dy = x[:, 9], x[:, 10]
    bearing = np.arctan2(fx*dy - fy*dx, fx*dx + fy*dy)
    return np.column_stack((bearing, x[:, 33]*6.))


class Routes(nn.Module):
    """Estimate the response to angle and turn rate independently for each task."""

    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(len(ROUTES), dtype=torch.long))
        self.register_buffer("moments", torch.zeros(len(ROUTES), 3, 3, dtype=torch.float64))
        self.register_buffer("gains", torch.zeros(len(ROUTES), 2, dtype=torch.float64))
        self.register_buffer("burst", torch.tensor(0))
        self.register_buffer("reserve", torch.tensor(100.))

    def fit(self, key, demos, skill, stage):
        i = ROUTES.index(key)
        family, task = OBJECTIVES[key]
        rows = [r for r in demos if r["success"] and r.get("proposals", 1) == 1
                and r["states"][0, family] and r["states"][0, task]
                and all(requirements(skill, stage, r["error"], r["seconds"],
                                     r["efficiency"], r["stability"]).values())]
        if not rows:
            return
        x = np.concatenate([r["states"] for r in rows])
        turn = np.concatenate([r["actions"][:, 1] for r in rows]) - 1.
        # Full lock is a clipped label. It does not reveal the gain.
        usable = (x[:, 35] > 0) & (np.abs(turn) < .9999)
        data = np.column_stack((_features(key, x), turn))[usable].astype(np.float64)
        moments = self.moments[i].cpu().numpy() + data.T @ data
        fit = np.linalg.solve(moments[:2, :2] + 1.e-8*np.eye(2), moments[:2, 2])
        if not np.isfinite(fit).all():
            raise ValueError("Invalid route steering calibration")
        self.moments[i].copy_(torch.from_numpy(moments))
        self.gains[i].copy_(torch.from_numpy(fit))
        self.examples[i] += len(rows)
        if key == "boost":
            # Learn an envelope for a single continuous burn. A pad pickup
            # cannot inflate the original allowance or lower the reserve.
            burst, reserve = int(self.burst), float(self.reserve)
            for row in rows:
                on = np.flatnonzero(row["actions"][:, 6])
                if len(on) < 2 or on[-1]-on[0]+1 != len(on):
                    continue
                burst = max(burst, len(on))
                left = 100.*float(row["states"][0, 34]) - len(on)*PER_STEP
                reserve = min(reserve, left)
            self.burst.fill_(burst)
            self.reserve.fill_(reserve)

    def steer(self, states, choices):
        for i, key in enumerate(ROUTES):
            family, task = OBJECTIVES[key]
            use = (states[:, family] > 0) & (states[:, task] > 0) & (states[:, 35] > 0)
            if use.any() and int(self.examples[i]) >= 24:
                values = _features(key, states[use]) @ self.gains[i].cpu().numpy()
                choices[use, 1] = 1. + values.clip(-1., 1.)


def plan_burst(actor, states):
    """Bound the policy's requested burst using only verified practice and the opening tank."""
    routes = getattr(getattr(actor, "actor", actor), "routes", None)
    family, task = OBJECTIVES["boost"]
    active = (states[:, family] > 0) & (states[:, task] > 0)
    if (not active.any() or not isinstance(routes, Routes)
            or int(routes.examples[0]) < 24 or int(routes.burst) < 2):
        return None
    affordable = np.floor((states[:, 34]*100. - float(routes.reserve) + 1.e-4)/PER_STEP)
    remaining = np.minimum(affordable, int(routes.burst))

    def limit(x, actions, indices):
        # Norm still decides when to start and can release sooner. Do not
        # start a second burst or a pulse shorter than the minimum burn.
        previous = x[:, V3_WIDTH+6] > 0
        rows = np.asarray(indices)
        use = active[rows] & (x[:, family] > 0) & (x[:, task] > 0)
        ticks = remaining[rows]
        actions[use & (ticks < np.where(previous, 1, 2)), 6] = 0
        remaining[rows] = np.where(previous & (actions[:, 6] == 0), 0, ticks-actions[:, 6])
    return limit
