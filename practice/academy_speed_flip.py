"""Learn the run-up, diagonal dodge and exit from verified Speed Flip practice."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from neural_features import OBJECTIVES, V3_WIDTH


FAMILY, TASK = OBJECTIVES["speed_flip"]
LATERAL = [1, 3, 4]  # Steering, yaw and roll change sign across the centre line.


def _side(x):
    return np.where(x[:, 25] > 0, -1., 1.)


def _turn(x):
    return np.column_stack((np.arctan2(-x[:, 25], x[:, 26]), x[:, 33]*6.))


def _pose(x, side):
    # A mirrored dodge has the same height, fall speed and pitch, but the
    # opposite roll and yaw. Prior steering distinguishes tire contact from
    # the nearly level drive out immediately after it.
    return np.column_stack((x[:, 35], x[:, 6], x[:, 21]*52., x[:, 24]*8.,
                            x[:, 27], x[:, 28]*side, x[:, 30], x[:, 33]*side,
                            x[:, V3_WIDTH+1]*side, x[:, V3_WIDTH+5]))


@dataclass
class Sprint:
    run: np.ndarray
    side: np.ndarray
    gains: np.ndarray
    centres: np.ndarray
    responses: np.ndarray

    def apply(self, states, actions, indices, tick):
        run, side = self.run[indices], self.side[indices]
        active = (side != 0) & (states[:, FAMILY] > 0) & (states[:, TASK] > 0)
        if not active.any():
            return
        # The learned ground turn is continuous. Leave one interval to
        # settle the wheels, then take off at the learned approach length.
        drive = tick <= run
        result = self.responses[np.clip(tick-run+2, 0, 2)].copy()
        known = drive & (states[:, 35] > 0) & (states[:, 21]*5200. < 35) & (states[:, 23] > 0)
        flying = active & ~drive
        if flying.any():
            pose = _pose(states[flying], side[flying])
            distances = np.square(pose[:, None] - self.centres).sum(axis=2)
            # Only observed motion can select the dodge, cancel and landing
            # responses. Unfamiliar poses stay with the base neural policy.
            known[flying] = distances.min(axis=1) < .09
            result[flying] = self.responses[3 + distances.argmin(axis=1)]
        result[:, LATERAL] = 1. + (result[:, LATERAL]-1.)*side[:, None]
        align = tick < run-1
        result[align, 1] = 1. + (_turn(states[align]) @ self.gains).clip(-1., 1.)
        result[:, 5:] = result[:, 5:] >= .5
        use = active & known
        actions[use] = result[use].clip(0., 2.)


class SpeedFlip(nn.Module):
    """Online steering regression and a small set of mirrored pose prototypes."""

    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.tensor(0))
        self.register_buffer("moments", torch.zeros(3, 3, dtype=torch.float64))
        self.register_buffer("gains", torch.zeros(2, dtype=torch.float64))
        # Observed entry speed ranges for each legal takeoff step.
        self.register_buffer("slow", torch.full((8,), 2.))
        self.register_buffer("fast", torch.full((8,), -2.))
        self.register_buffer("centres", torch.zeros(40, 10))
        self.register_buffer("responses", torch.zeros(43, 8))
        self.register_buffer("length", torch.tensor(0))

    def fit(self, demos, skill, stage):
        rows = []
        for row in demos:
            if (not row["success"] or not direct_instructor(row, allow_missing=True)
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            x, a = row["states"], row["actions"]
            if not (x[0, FAMILY] and x[0, TASK] and x[0, 35]):
                continue
            presses = np.flatnonzero(np.diff(a[:, 5], prepend=0.) > 0)
            if len(presses) == 2 and 2 <= presses[0] < len(self.slow):
                rows.append((x, a, int(presses[0])))
        if not rows:
            return
        # Align on actual takeoff. Slower starts need a longer acceleration
        # phase and should never shift the release or cancel in the average.
        lengths = [len(a)-run-1 for x, a, run in rows]
        n = int(self.length) or max(lengths, key=lengths.count)
        rows = [r for r, length in zip(rows, lengths) if length == n]
        if not rows or not 0 < n <= len(self.centres):
            return
        speeds = self.slow.cpu().numpy().copy(), self.fast.cpu().numpy().copy()
        samples, poses, actions = [], [], []
        for x, a, run in rows:
            speeds[0][run] = min(speeds[0][run], x[0, 23])
            speeds[1][run] = max(speeds[1][run], x[0, 23])
            # Full lock gives only a bound on the turn, not a steering gain.
            turn = np.column_stack((_turn(x[:run-1]), a[:run-1, 1]-1.))
            samples.append(turn[np.abs(turn[:, 2]) < .9999])
            side = _side(x[:1])
            poses.append(_pose(x[run+1:], side))
            response = a[run-2:].copy()
            response[:, LATERAL] = 1. + (response[:, LATERAL]-1.)*side
            actions.append(response)
        samples = np.concatenate(samples).astype(np.float64)
        moments = self.moments.cpu().numpy() + samples.T @ samples
        fit = np.linalg.solve(moments[:2, :2] + 1.e-8*np.eye(2), moments[:2, 2])
        if not np.isfinite(fit).all():
            raise ValueError("Invalid speed-flip calibration")
        self.moments.copy_(torch.from_numpy(moments))
        self.gains.copy_(torch.from_numpy(fit))
        self.slow.copy_(torch.from_numpy(speeds[0]))
        self.fast.copy_(torch.from_numpy(speeds[1]))
        self.length.fill_(n)
        self.examples.add_(len(rows))
        share = len(rows) / int(self.examples)
        for target, data in ((self.centres, poses), (self.responses, actions)):
            average = np.mean(data, axis=0)
            target[:len(average)].lerp_(target.new_tensor(average), share)

    def plan(self, x):
        if int(self.examples) < 48:
            return None
        active = (x[:, FAMILY] > 0) & (x[:, TASK] > 0) & (x[:, 35] > 0) & (x[:, 23] > 0)
        if active.any():
            speed = x[:, 23, None]
            distance = np.maximum(self.slow.cpu().numpy()-speed, speed-self.fast.cpu().numpy())
            return Sprint(distance.argmin(axis=1), _side(x)*active, self.gains.cpu().numpy(),
                          self.centres.cpu().numpy()[:int(self.length)], self.responses.cpu().numpy())


def plan_sprint(actor, states):
    head = getattr(getattr(actor, "actor", actor), "speed_flip", None)
    return head.plan(states) if isinstance(head, SpeedFlip) else None
