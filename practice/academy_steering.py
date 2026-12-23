"""Decode analog controls and learn steering from ground intercepts."""
import numpy as np
import torch
from torch import nn

from neural_features import OBJECTIVES


DT = 1. / 15
FEATURES = 9
FAMILY, TASK = OBJECTIVES["car_control"]
SLIDE_FAMILY, SLIDE_TASK = OBJECTIVES["powerslide"]
OBJECTIVE_KEYS = tuple(OBJECTIVES.values())


def analog_axes(choices, logits):
    """Decode adjacent soft labels for all five axes, even on the first play."""
    values = logits[:, :5]
    prob = np.exp(values - values.max(axis=2, keepdims=True))
    prob /= prob.sum(axis=2, keepdims=True)
    negative, neutral, positive = np.moveaxis(prob, 2, 0)
    side = np.maximum(negative, positive)
    opposite = np.minimum(negative, positive)
    # A fractional label combines neutral and exactly one direction.
    # Keep decisive endpoints exact, and don't average opposite inputs
    # into a spurious small turn or apply roll noise on a level landing.
    # Near an endpoint require particularly clear direction, so e.g. a
    # deliberate 2.5% brake survives but a faint two-sided wobble does not.
    weaker = np.minimum(neutral, side)
    blend = (weaker > .08) & (opposite < .08) & (opposite < .5*side)
    blend |= (weaker > .01) & (opposite < .15*weaker)
    decoded = choices.astype(np.float32)
    if blend.any():
        signed = np.where(negative > positive, -side, side) / (neutral + side)
        decoded[:, :5][blend] = 1. + signed[blend]
    return decoded


def _relative(x):
    # Ball offset, ball velocity and car velocity in the car's horizontal frame.
    c, s = x[:, 25], x[:, 26]

    def local(index, scale):
        a, b = x[:, index] * scale, x[:, index + 1] * scale
        return c*a + s*b, c*b - s*a

    ahead, side = local(9, 5200)
    forward, lateral = local(22, 2300)
    roll, drift = local(12, 6000)
    return ahead, side, forward, lateral, drift, forward - roll, x[:, 33]*6


def _features(x, observed=None):
    """Learn from the offset actually reached. At runtime request a led intercept."""
    ahead, side, speed, slip, drift, closing, yaw = _relative(x)
    usable = ((ahead > 140) & (ahead < 650) & (np.abs(side) < .28*ahead)
              & (speed > 1200) & (closing > 600) & (x[:, 35] > 0))
    remaining = np.maximum(120., ahead - DT*closing)
    if observed is not None:
        # A transition is useful for learning the steering response even if
        # the eventual attempt misses. Never use a collision as a turn label.
        target = _relative(observed)[1]
        usable &= (np.abs(target) < .35*remaining) & (observed[:, 35] > 0) & (observed[:, 8] == 0)
    else:
        # Estimate when the nose reaches the ball, allowing for acceleration
        # during the run-up. The car must already be aligned on the last frame
        # BEFORE contact. Blend adjacent predictions at an uncertain tick edge.
        travel = np.maximum(0., ahead - 145.)
        ticks = 2*travel / (np.maximum(1., closing) + np.sqrt(closing**2 + 2*980*travel)) / DT
        extra = np.maximum(0., np.floor(ticks) - 1)
        extra = np.where(np.abs(ticks - 2) < .09, .5 + (ticks - 2)/.18, extra)
        target = -drift * DT * extra
        usable &= ticks > .94

    # How fast would the sightline have to rotate over the next decision?
    # Fit both turn-in and unwind. Steering authority varies with speed
    # and the angle subtended by a given lateral movement varies with range.
    turn = (side + (drift - slip)*DT - target) / remaining / DT
    base = np.stack((turn, yaw, slip/100.), axis=1)
    design = np.concatenate((base, base*((speed-1750)/500.)[:, None],
                             base*(300./remaining - 1)[:, None]), axis=1)
    return design, usable


class Steering(nn.Module):
    """An inverse dynamics model fitted by regularized least squares on practice transitions."""

    def __init__(self):
        super().__init__()
        self.register_buffer("weights", torch.zeros(FEATURES, dtype=torch.float64))
        self.register_buffer("moments", torch.zeros(FEATURES + 1, FEATURES + 1, dtype=torch.float64))
        # Historical counters remain part of certified checkpoint state.
        # They never gate a prediction or require new practice examples.
        self.register_buffer("analog_examples", torch.zeros(len(OBJECTIVE_KEYS), dtype=torch.int64))
        self.register_buffer("axis_examples", torch.zeros(len(OBJECTIVE_KEYS), 5, dtype=torch.int64))

    def fit(self, trials):
        pairs = [r for r in trials if len(r["states"]) >= 2]
        if not pairs:
            return
        states = np.concatenate([r["states"][:-1] for r in pairs])
        following = np.concatenate([r["states"][1:] for r in pairs])
        actions = np.concatenate([r["actions"][:-1] for r in pairs])
        design, mask = _features(states, following)
        mask &= (actions[:, 5] == 0) & (actions[:, 7] == 0)
        if not mask.any():
            return
        # Keep only the small sufficient statistics. Old transitions decay
        # as the policy changes. A straight drive alone cannot calibrate turns.
        data = np.column_stack((design[mask], actions[mask, 1] - 1.)).astype(np.float64)
        moments = .97 * self.moments.cpu().numpy() + data.T @ data
        self.moments.copy_(torch.from_numpy(moments))
        if moments[-1, -1] >= 20.:
            fit = np.linalg.solve(moments[:-1, :-1] + .05*np.eye(FEATURES), moments[:-1, -1])
            if not np.isfinite(fit).all():
                raise ValueError("Non-finite Car control steering calibration")
            self.weights.copy_(torch.from_numpy(fit))

    def apply_to(self, states, choices, logits=None):
        if logits is not None:
            choices = analog_axes(choices, logits)
        # Apply learned straight-line intercept calibration only to appropriate
        # tasks after grip returns, not to arbitrary aim/air/rotation objectives.
        selected = (((states[:, FAMILY] > 0) & (states[:, TASK] > 0)) |
                    ((states[:, SLIDE_FAMILY] > 0) & (states[:, SLIDE_TASK] > 0)))
        if not selected.any():
            return choices
        weights = self.weights.cpu().numpy()
        if not weights.any():
            return choices
        design, usable = _features(states)
        mask = selected & usable & (choices[:, 5] == 0) & (choices[:, 7] == 0)
        if mask.any():
            choices = choices.astype(np.float32)
            choices[mask, 1] = 1. + np.clip(design[mask] @ weights, -1., 1.)
        return choices
