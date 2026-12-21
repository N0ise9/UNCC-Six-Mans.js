"""A pilot's success is not evidence of a learner's success."""
from collections import Counter
from dataclasses import replace
from random import Random
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import torch

from arena import Controls
from neural_air_lessons import HEIGHTS, _start, _trial, verified_race
from neural_features import CHANNELS, INPUTS, V4_WIDTH, V5_WIDTH, WIDTH, labels
from neural_high_air import HighAir
from neural_match_lessons import MatchLessons, report
from simulation import Simulation


class _Pilot:
    def __init__(self, commands=()):
        self.commands = list(commands)
        self.tick = 0

    def action_logits(self, x):
        control = self.commands[self.tick] if self.tick < len(self.commands) else Controls()
        self.tick += 1
        y = labels({k: getattr(control, k) for k in CHANNELS})
        return torch.nn.functional.one_hot(torch.tensor([y]), 3).float()


class HighAirTests(TestCase):
    def test_rehearsal_only_restores_successful_unaided_lower_flights(self):
        lessons, counts, rng = MatchLessons(), Counter(), Random(109)
        sim = Simulation(109, 1, reference=True)
        for seed in range(140):
            race = verified_race(sim, 1, 0, seed)
            if not race:
                continue
            steps, _ = race
            launch = next(i for i, (_, c) in enumerate(steps) if c.jump)
            first = _start(sim, 1, 0, seed)[0] - 3
            inputs = sim, 1, 0, seed, steps, launch
            lessons.keep(inputs, _Pilot(), counts)
            self.assertEqual(len(lessons.retained), counts["keep_verified"])
            if not lessons.retained:
                self.assertEqual(counts["keep_verified"], 0)
            lessons.keep(inputs, _Pilot(c for _, c in steps[first:]), counts)
            if len(lessons.retained) == 8:
                break
            self.assertIsNone(lessons.rehearsal(24, rng))
        x, y = lessons.rehearsal(512, rng)
        self.assertEqual(counts["keep_verified"], 8)
        valid = (y >= 0).any(1)
        self.assertEqual(valid.sum(), sum(len(xx) for xx, _ in lessons.retained))
        self.assertTrue((x[~valid] == 0).all())
        self.assertTrue((y[:, [0, 1, 7]] == -1).all())
        self.assertEqual(((x[:, 35] == 1) & (y[:, 5] == 1)).sum(), 8)

    def test_only_teach_misses_and_score_the_original_attempt(self):
        sim = Simulation(3, 1, reference=True)
        _, steps, _ = _trial(sim, 1, 0, 10, height=1600)
        start = _start(sim, 1, 0, 10, height=1600)[0] - 3
        takeoff = next(i for i, (_, c) in enumerate(steps) if c.jump)
        commands = [c for _, c in steps[start:]]
        early = commands.copy()
        early[takeoff-start-2] = replace(early[takeoff-start-2], jump=True)
        for controls, useful, recovered, delayed in ((commands, 1, 0, 0), ([], 0, 0, 0),
                                                     (commands[:takeoff+6-start], 0, 1, 0),
                                                     (early, 0, 0, 1)):
            lesson, counts, rng = HighAir(), Counter(), Mock()
            rng.choices.side_effect = [[1600], [1]]
            rng.randrange.return_value = 0
            rng.getrandbits.return_value = 10
            rng.randint.return_value = 6
            # A retry starts from the same decision, with a fresh history.
            actor = _Pilot(controls)
            def check():
                actor.tick = 0
            lesson.practice(actor, rng, counts, check)
            result = report(counts)["loft"]
            self.assertEqual(result["bands"][-1], dict(height=1600, verified=1, student=useful))
            self.assertEqual(len(lesson.paths[1600, 1]), 1-useful)
            self.assertEqual(len(lesson.recoveries), recovered)
            self.assertEqual(result["recovered"], recovered)
            self.assertEqual(result["delayed"], delayed)
            if delayed:
                self.assertEqual(lesson.delays[0][35], 1)
            if recovered:
                x, y = lesson.recoveries[0]
                self.assertTrue((x[:, 35] == 0).all())
                self.assertTrue((x[:, 8] == 0).all())
                np.testing.assert_array_equal(x[2:, WIDTH:], x[:-2, :WIDTH])
                self.assertTrue((y[:, [1, 7]] == -1).all())
                self.assertEqual(result["frames"], len(x) + len(lesson.paths[1600, 1][0][0]))

    def test_varied_uncued_examples_and_no_credit_for_idle_driver(self):
        lesson, counts, rng = HighAir(), Counter(), Random(89)
        self.assertIsNone(lesson.sample(36, rng))
        for _ in range(120):
            lesson.practice(_Pilot(), rng, counts, lambda: None)
        data = report(counts)["loft"]
        self.assertEqual(sum(b["verified"] for b in data["bands"]), data["verified"])
        self.assertEqual(sum(b["student"] for b in data["bands"]), 0)
        self.assertEqual({z for (z, _), pool in lesson.paths.items() if pool}, set(HEIGHTS))
        self.assertEqual({s for (_, s), pool in lesson.paths.items() if pool}, {1, 2, 3})
        self.assertEqual({np.sign(x[-1, 14]) for pool in lesson.paths.values() for x, *_ in pool}, {-1, 1})
        x, y = lesson.sample(1024, rng)
        valid = (y >= 0).any(1)
        self.assertEqual(x.shape, (1024, INPUTS))
        self.assertTrue(np.isfinite(x).all())
        self.assertGreater(valid.sum(), 50)
        self.assertTrue((x[~valid] == 0).all())
        self.assertTrue((x[valid, 35] == 0).all())
        self.assertTrue((y[:, [0, 1, 5, 7]] == -1).all())
        self.assertEqual(len(np.unique(x[valid], axis=0)), valid.sum())
        for offset in (0, WIDTH):
            self.assertFalse(x[:, offset+V4_WIDTH:offset+V5_WIDTH].any())

        # Even many rescued premature jumps cannot teach blanket hesitation.
        lesson.delays.extend(np.ones((10, INPUTS), np.float32))
        self.assertTrue((lesson.sample(96, rng)[1][:, 5] == -1).all())
        lesson.launches.extend(np.ones((2, INPUTS), np.float32))
        _, controls = lesson.sample(96, rng)
        timing = controls[:, 5] >= 0
        self.assertEqual(Counter(controls[timing, 5]), {0: 2, 1: 2})
        self.assertEqual((controls[timing] >= 0).sum(), 4)
