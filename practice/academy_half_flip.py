"""Learn the reverse approach and half-flip controls from clean practice runs."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from academy_feedback import requirements
from neural_features import OBJECTIVES, V3_WIDTH


FAMILY, TASK = OBJECTIVES["half_flip"]


def plan_flip(actor, states):
    pilot = getattr(actor, "actor", actor)
    head = getattr(pilot, "half_flip", None)
    return head.plan(states) if isinstance(head, HalfFlip) else None


def _pose(x, side):
    # Cluster by observed motion and the previous jump button. History length
    # separates the first few ground adjustments, then saturates in flight.
    return np.column_stack((x[:, 35], x[:, 6], x[:, 21]*52, x[:, 24]*8,
                            x[:, 26], x[:, 27], x[:, 28]*side, x[:, 30],
                            x[:, V3_WIDTH+5], x[:, V3_WIDTH+12]*3))


def _approach(x, side, entry):
    return np.column_stack((np.arctan2(x[:, 25], -x[:, 26])*side,
                            x[:, 33]*6*side, entry, np.ones(len(x))))


@dataclass
class FlipPlan:
    policy: "HalfFlip"
    side: np.ndarray
    entry: np.ndarray

    def apply(self, states, actions, indices):
        side = self.side[indices]
        active = (side != 0) & (states[:, FAMILY] > 0) & (states[:, TASK] > 0)
        if not active.any():
            return
        x, side = states[active], side[active]
        pose = _pose(x, side)
        centres = self.policy.centres.cpu().numpy()[:int(self.policy.length)]
        distances = np.square(pose[:, None] - centres).sum(axis=2)
        nearest = distances.argmin(axis=1)
        # Unexpected orientations or a missed takeoff stay with the main
        # policy. Never progress through a sequence by elapsed time alone.
        known = distances.min(axis=1) < .09
        result = self.policy.responses.cpu().numpy()[nearest].copy()
        align = self.policy.align.cpu().numpy()[nearest]
        design = _approach(x, side, self.entry[indices][active])
        result[align, 1] = 1. + (design[align] @ self.policy.gains.cpu().numpy()).clip(-1., 1.)
        result[:, [1, 3, 4]] = 1. + (result[:, [1, 3, 4]]-1.)*side[:, None]
        result[:, 5:] = (result[:, 5:] >= .5)
        actions[np.flatnonzero(active)[known]] = result[known].clip(0., 2.)


class HalfFlip(nn.Module):
    """Centroids for each physical phase and a calibrated steering response."""

    def __init__(self):
        super().__init__()
        self.register_buffer("centres", torch.zeros(40, 10))
        self.register_buffer("responses", torch.zeros(40, 8))
        self.register_buffer("align", torch.zeros(40, dtype=torch.bool))
        self.register_buffer("length", torch.tensor(0))
        self.register_buffer("examples", torch.tensor(0))
        self.register_buffer("moments", torch.zeros(5, 5, dtype=torch.float64))
        self.register_buffer("gains", torch.zeros(4, dtype=torch.float64))

    def fit(self, demos, skill, stage):
        # Match the phases of the primary demonstration only. Alternative
        # timing still teaches the general policy through ordinary training.
        rows = [r for r in demos if r["success"] and r.get("proposals", 1) == 1
                and r["states"][0, FAMILY] and r["states"][0, TASK]
                and all(requirements(skill, stage, r["error"], r["seconds"],
                                     r["efficiency"], r["stability"]).values())]
        if not rows:
            return
        lengths = [len(r["states"]) for r in rows]
        n = int(self.length) or max(lengths, key=lengths.count)
        rows = [r for r in rows if len(r["states"]) == n]
        if n > len(self.centres) or not rows:
            return
        x = np.stack([r["states"] for r in rows])
        a = np.stack([r["actions"] for r in rows])
        side = np.where(x[:, 0, 25] > 0, 1., -1.)
        a[:, :, [1, 3, 4]] = 1. + (a[:, :, [1, 3, 4]]-1.)*side[:, None, None]
        flat = x.reshape(-1, x.shape[-1])
        pose = _pose(flat, side.repeat(n)).reshape(len(rows), n, -1)
        # Full steering reveals only a bound. Fit the inverse response on
        # unsaturated turns while the wheels are still driving backwards.
        steering = a[:, :, 1]-1.
        align = (x[:, :, 35] > 0) & (x[:, :, 26] < 0) & (np.abs(steering) > .0001)
        usable = align & (np.abs(steering) < .9999)
        design = _approach(flat, side.repeat(n), x[:, 0, 23].repeat(n))
        sample = np.column_stack((design, steering.ravel()))[usable.ravel()]
        moments = self.moments.cpu().numpy() + sample.T @ sample
        fit = np.linalg.solve(moments[:4, :4] + 1.e-8*np.eye(4), moments[:4, 4])
        if not np.isfinite(fit).all():
            raise ValueError("Invalid half-flip calibration")
        self.moments.copy_(torch.from_numpy(moments))
        self.gains.copy_(torch.from_numpy(fit))
        self.length.fill_(n)
        self.examples.add_(len(rows))
        share = len(rows)/int(self.examples)
        for target, data in ((self.centres, pose), (self.responses, a)):
            target[:n].lerp_(target.new_tensor(data.mean(axis=0)), share)
        self.align[:n].logical_or_(self.align.new_tensor(align.any(axis=0)))

    def plan(self, x):
        if int(self.examples) < 48:
            return None
        active = (x[:, FAMILY] > 0) & (x[:, TASK] > 0) & (x[:, 35] > 0) & (x[:, 26] < 0)
        if active.any():
            side = np.where(x[:, 25] > 0, 1., -1.)
            return FlipPlan(self, side*active, x[:, 23].copy())
