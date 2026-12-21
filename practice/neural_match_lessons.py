"""Bounded imitation from successful alternatives. Never used for driving."""
from collections import deque

import numpy as np
import torch

from neural_air_lessons import AirLessons
from neural_features import INPUTS
from neural_ground_lessons import GroundLessons


class MatchLessons:
    def __init__(self):
        self.air = AirLessons()
        self.ground = GroundLessons()
        self.paths = deque(maxlen=128)

    def practice(self, generation, actor, rng, counts, check):
        self.air.practice(rng, counts)
        if generation % 2:
            self.ground.practice(actor, rng, counts, check)

    @torch.inference_mode()
    def branches(self, n, rng, actor):
        if len(self.paths) < 6:
            return None
        # Offer the launch, a steering decision and the rest of the flight.
        # Keep the original frame before each button change, even mid-play.
        launches, other = [], []
        for x, y in self.paths:
            for i in range(len(x)):
                pulse = y[i, 5] == 1 if i == 0 else y[i, 5] != y[i-1, 5]
                (launches if pulse else other).append((x[i], y[i]))
        rng.shuffle(launches)
        rng.shuffle(other)
        rows = launches[:n//2] + other[:n - min(n//2, len(launches))]
        x, y = map(np.stack, zip(*rows))
        # Preserve the sequence but stop coaching controls the learner now
        # chooses itself. Never copy targets back into the stored examples.
        action = actor.action_logits(torch.from_numpy(x)).argmax(-1).numpy()
        y[y == action] = -1
        inputs = np.zeros((n, INPUTS), np.float32)
        targets = np.full((n, 8), -1, np.int64)
        ids = rng.sample(range(n), len(rows))
        inputs[ids], targets[ids] = x, y
        return inputs, targets

    def sample(self, batches, rng, actor):
        return (("air", 4, self.air.sample(4 * batches, rng)),
                ("ground", 4, self.ground.sample(4 * batches, rng)),
                ("branch", 4, self.branches(4 * batches, rng, actor)))


def report(c):
    return {name: {k: c[f"{name}_{k}"] for k in fields.split()} for name, fields in (
        ("air", "attempts verified momentum frames used"),
        ("ground", "tries wide fixed rows used"),
        ("branch", "cases attempts verified frames used"),
        ("reserve", "decisions"))}
