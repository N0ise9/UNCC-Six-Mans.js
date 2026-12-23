"""Learn approach and follow-through separately from verified rolling-ball practice."""
import numpy as np
import torch
from torch import nn

from academy_feedback import requirements
from neural_features import OBJECTIVES, V3_WIDTH

POSSESSION = ("pacing", "control")


def _motion(x):
    dx, dy = 5200.*x[:, 9], 5200.*x[:, 10]
    u, v = 2300.*x[:, 22], 2300.*x[:, 23]
    vx, vy = 6000.*x[:, 12], 6000.*x[:, 13]
    speed = np.hypot(u, v)
    scale = np.maximum(480., v)
    lead = np.column_stack((dx/scale, (vx-u)/scale, x[:, 33]*6.))
    align = np.column_stack((np.arctan2(vx, vy)-np.arctan2(u, v), x[:, 33]*6.))
    accel = np.maximum(8., (1600.-1.03*speed)/15.)
    return lead, align, dy, v-vy, speed-np.hypot(vx, vy), accel


class Possession(nn.Module):
    """Fit steering gains and desired closing speeds on both sides of impact."""

    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(2, dtype=torch.long))
        self.register_buffer("moments", torch.zeros(2, 2, 4, 4, dtype=torch.float64))
        self.register_buffer("steer", torch.zeros(2, 2, 3, dtype=torch.float64))
        self.register_buffer("targets", torch.zeros(2, 2, 2, dtype=torch.float64))

    def fit(self, key, demos, skill, stage):
        family, task = OBJECTIVES[key]
        i = POSSESSION.index(key)
        rows = [r for r in demos if r["success"] and r.get("proposals", 1) == 1
                and r["states"][0, family] and r["states"][0, task]
                and all(requirements(skill, stage, r["error"], r["seconds"],
                                     r["efficiency"], r["stability"]).values())]
        if not rows:
            return
        following = np.concatenate([np.maximum.accumulate(r["states"][:, 8]) for r in rows]) > 0
        x = np.concatenate([r["states"] for r in rows])
        pedal, turn = (np.concatenate([r["actions"][:, :2] for r in rows])-1.).T
        lead, align, gap, closing, slip, accel = _motion(x)
        for j, features in enumerate((lead, align)):
            valid = (following == j) & (x[:, 35] > 0)
            free = valid & (np.abs(turn) < .9999)
            data = np.column_stack((features, turn))[free].astype(np.float64)
            n = data.shape[1]
            m = self.moments[i, j, :n, :n]
            moment = m.cpu().numpy() + data.T @ data
            gain = np.linalg.solve(moment[:-1, :-1] + 1.e-8*np.eye(n-1), moment[:-1, -1])
            if not np.isfinite(gain).all():
                raise ValueError("Invalid possession calibration")
            m.copy_(torch.from_numpy(moment))
            self.steer[i, j, :n-1].copy_(torch.from_numpy(gain))
            # Only invert controls in the proportional range. Coasting,
            # full throttle and the low-speed pedal floor hide the target.
            if not j:
                use = valid & (pedal > -.9999) & (pedal < 0.) & (gap < 400.)
                values = closing + 160.*pedal - 15. - 1.65*(gap-165.)
            else:
                use = valid & (pedal > .116) & (pedal < .9999)
                values = slip + accel*pedal
            self.targets[i, j, 0] += values[use].sum(dtype=np.float64)
            self.targets[i, j, 1] += use.sum()
        self.examples[i] += len(rows)


def plan_possession(actor, states):
    """Remember actual contacts per car, including after a practice retry diverges."""
    model = getattr(getattr(actor, "actor", actor), "possession", None)
    if not isinstance(model, Possession):
        return None
    active = []
    for i, key in enumerate(POSSESSION):
        family, task = OBJECTIVES[key]
        mask = (states[:, family] > 0) & (states[:, task] > 0)
        if not mask.any() or int(model.examples[i]) < 24:
            continue
        totals = model.targets[i].cpu().numpy()
        if (totals[:, 1] < 8).any():
            continue
        active.append((key, mask, model.steer[i].cpu().numpy(), totals[:, 0]/totals[:, 1]))
    if not active:
        return None
    touched = np.zeros(len(states), bool)
    drives = np.zeros(len(states), np.int32)

    def follow(x, actions, indices):
        rows = np.asarray(indices)
        drives[rows] += touched[rows] & (x[:, V3_WIDTH] > .1)
        touched[rows] |= x[:, 8] > 0
        for key, mask, gains, targets in active:
            family, task = OBJECTIVES[key]
            use = mask[rows] & (x[:, family] > 0) & (x[:, task] > 0) & (x[:, 35] > 0)
            if not use.any():
                continue
            lead, align, gap, closing, slip, accel = _motion(x[use])
            after = touched[rows[use]]
            steer = np.where(after, align @ gains[1, :2], lead @ gains[0])
            excess = closing - np.minimum(680., targets[0] + 1.65*(gap-165.))
            approach = np.where(excess > 15., (15.-excess)/160., excess <= -37.)
            pedal = (targets[1]-slip)/accel
            if key == "pacing":
                floor = np.where(drives[rows[use]] < 2, .105, .016)
                pedal = np.where(slip < 1., np.maximum(floor, pedal), 0.)
            else:
                pedal = np.maximum(.115, pedal)
            actions[use, 0] = 1. + np.clip(np.where(after, pedal, approach), -1., 1.)
            actions[use, 1] = 1. + np.clip(steer, -1., 1.)
    return follow
