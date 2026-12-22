"""Bounded imitation from successful alternatives. Never used for driving."""
from collections import deque

import numpy as np
import torch

from neural_air_execution import play
from neural_air_lessons import AirLessons, HEIGHTS, encode_flight
from neural_features import INPUTS
from neural_finishing import Examples as FinishingExamples
from neural_ground_lessons import GroundLessons
from neural_high_air import HighAir
from neural_model import NeuralTeam
from neural_pursuit import Races
from neural_refuel import RefuelLessons
from neural_save_lessons import SaveLessons


class MatchLessons:
    def __init__(self, *, gameplay=False, finishing=False, routes=False):
        self.gameplay = gameplay
        self.routes = routes
        self.finishing = FinishingExamples() if finishing else None
        self.air = AirLessons()
        self.loft = HighAir()
        self.retained = deque(maxlen=96)
        self.ground = GroundLessons()
        self.saves = SaveLessons()
        self.pursuit = Races()
        self.cover = Races()
        self.refuel = RefuelLessons()
        self.paths = deque(maxlen=128)

    def practice(self, generation, actor, rng, counts, check):
        race = self.air.practice(rng, counts)
        if race:
            self.keep(race, actor, counts)
        self.loft.practice(actor, rng, counts, check)
        if generation % 2:
            self.ground.practice(actor, rng, counts, check)
        else:
            self.saves.practice(actor, rng, counts, check)
            self.refuel.practice(actor, rng, counts, check)
        if generation % 4 == 1:
            self.saves.retain(actor, rng, counts, check)

    def keep(self, race, actor, counts):
        """Preserve the learner's own successful lower challenges during high practice."""
        sim, size, slot, seed, steps, launch = race
        record = []
        outcome = play(sim, size, NeuralTeam(actor), slot, seed, steps, launch, record=record)
        if not outcome["useful"]:
            return
        first = round(record[0][0].time * 15)
        path = encode_flight(steps[:first] + record, record[0][0].scores, start=first)
        if path is not None:
            self.retained.append(path)
            counts["keep_verified"] += 1

    def rehearsal(self, n, rng):
        if len(self.retained) < 8 or n <= 0:
            return None
        rows = [(x[i], y[i]) for x, y in self.retained for i in range(len(x))]
        rng.shuffle(rows)
        x = np.zeros((n, INPUTS), np.float32)
        y = np.full((n, 8), -1, np.int64)
        for slot, (state, command) in zip(rng.sample(range(n), n), rows):
            x[slot], y[slot, 2:7] = state, command[2:7]
        return x, y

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
        if self.gameplay:
            sources = (("pursuit", 4, self.pursuit.sample(4 * batches, rng)),
                       ("position", 6, self.cover.sample(6 * batches, rng)),
                       ("branch", 4, self.branches(4 * batches, rng, actor)))
            if self.finishing is not None:
                sources += (("attack", 6, self.finishing.sample(6 * batches, rng, actor)),)
            if self.routes:
                sources += (("refuel", 6, self.refuel.sample(6 * batches, rng)),)
            return sources
        keep = self.rehearsal(4 * batches, rng)
        # A faster return is only useful if we still defend. Pair new
        # approach labels with the learner's successful low saves.
        lower = self.saves.lower(4 * batches, rng)
        return (("air", 4, self.air.sample(4 * batches, rng)),
                ("keep", 4, keep),
                ("loft", 4, self.loft.sample(4 * batches, rng) if keep is not None else None),
                ("ground", 4, self.ground.sample(4 * batches, rng)),
                ("position", 4, self.cover.sample(4 * batches, rng)),
                ("pursuit", 4, self.pursuit.sample(4 * batches, rng) if lower is not None else None),
                ("refuel", 4, self.refuel.sample(4 * batches, rng) if lower is not None else None),
                ("save_keep", 4, lower),
                ("save_lesson", 4, self.saves.sample(4 * batches, rng) if lower is not None else None),
                ("branch", 4, self.branches(4 * batches, rng, actor)))


def pace_report(c):
    return {name: {k: c[f"{name}_{k}"] for k in fields.split()} for name, fields in (
        ("pursuit", "cases attempts verified powered frames used"),
        ("refuel", "attempts student verified big frames used"))}


def report(c):
    data = {name: {k: c[f"{name}_{k}"] for k in fields.split()} for name, fields in (
        ("air", "attempts verified momentum frames used"),
        ("keep", "verified used"),
        ("loft", "attempts verified recovered delayed prompt frames used"),
        ("ground", "tries wide fixed rows used"),
        ("branch", "cases attempts verified frames used high upper"),
        ("reserve", "decisions"))}
    data["loft"]["bands"] = [dict(height=z, verified=c[f"loft_{z}_verified"],
                                  student=c[f"loft_{z}_student"]) for z in HEIGHTS]
    return data
