"""Fit continuous steering and yaw from qualified approaches during practice."""
import numpy as np
import RocketSim as rs
import torch
from torch import nn

from academy_feedback import requirements
from academy_intercept import intercept_features
from neural_features import OBJECTIVES, V3_WIDTH


ROUTES = ("boost", "small_pads", "boost_steal", "avoid_demo", "demo")
# Keep the first two calibration rows in their historical checkpoint order.
_AXES = tuple((key, 1) for key in ROUTES) + (("avoid_demo", 3),)
PER_STEP = rs.RLConst.BOOST_USED_PER_SECOND / 15.


def _features(key, x):
    # All positions and orientation vectors are in the team's attack frame.
    if key == "demo":
        return intercept_features(x)
    fx, fy = x[:, 25], x[:, 26]
    if key == "small_pads":
        # Look through the centre line. The ball is off to the side and is
        # not the steering target while driving through successive pads.
        dx, dy = -5200.*x[:, 19], 370.
    elif key == "boost_steal":
        dx = np.copysign(3072., x[:, 19]) - 5200.*x[:, 19]
        dy = 4096. - 5200.*x[:, 20]
    else:
        dx, dy = x[:, 9], x[:, 10]
    bearing = np.arctan2(fx*dy - fy*dx, fx*dx + fy*dy)
    return np.column_stack((bearing, x[:, 33]*6.))


def _active(x, key, axis):
    active = (x[:, 35] > 0) if axis == 1 else (x[:, 35] == 0)
    if key in ("demo", "avoid_demo"):
        active &= (x[:, 94] > 0) & (x[:, 93] == 0)
    if key == "avoid_demo":
        # The policy handles the threat. Fit only the turn back to the
        # ball once the nearest pursuer has gone past us.
        active &= x[:, 77] >= 0
    return active


class Routes(nn.Module):
    """Estimate the response to angle and turn rate independently for each task."""

    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(len(_AXES), dtype=torch.long))
        self.register_buffer("moments", torch.zeros(len(_AXES), 3, 3, dtype=torch.float64))
        self.register_buffer("gains", torch.zeros(len(_AXES), 2, dtype=torch.float64))
        self.register_buffer("burst", torch.tensor(0))
        self.register_buffer("reserve", torch.tensor(100.))

    def upgrade(self, state_dict, prefix):
        # Earlier checkpoints contain exactly two routes. Leave other shapes
        # to PyTorch's strict validation instead of covering up corrupt data.
        fields = ("examples", "moments", "gains")
        if all(prefix+k in state_dict and state_dict[prefix+k].shape == getattr(self, k)[:2].shape
               for k in fields):
            for k in fields:
                old = state_dict[prefix+k]
                expanded = old.new_zeros(getattr(self, k).shape)
                expanded[:2].copy_(old)
                state_dict[prefix+k] = expanded

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self.upgrade(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def fit(self, key, demos, skill, stage):
        family, task = OBJECTIVES[key]
        rows = [r for r in demos if r["success"] and r.get("proposals", 1) == 1
                and r["states"][0, family] and r["states"][0, task]
                and all(requirements(skill, stage, r["error"], r["seconds"],
                                     r["efficiency"], r["stability"]).values())]
        if not rows:
            return
        x = np.concatenate([r["states"] for r in rows])
        for i, (route, axis) in enumerate(_AXES):
            if route != key:
                continue
            turn = np.concatenate([r["actions"][:, axis] for r in rows]) - 1.
            # Full lock is a clipped label. It does not reveal the gain.
            usable = _active(x, key, axis) & (np.abs(turn) < .9999)
            if not usable.any():
                continue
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
        for i, (key, axis) in enumerate(_AXES):
            family, task = OBJECTIVES[key]
            use = (states[:, family] > 0) & (states[:, task] > 0)
            if not use.any():
                continue
            use &= _active(states, key, axis)
            if use.any() and int(self.examples[i]) >= 24:
                values = _features(key, states[use]) @ self.gains[i].cpu().numpy()
                choices[use, axis] = 1. + values.clip(-1., 1.)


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
