"""Check that a single corrected steering input is enough in real physics."""
from collections import Counter
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from neural_features import INPUTS, V4_WIDTH, V5_WIDTH, WIDTH
from neural_ground_lessons import GroundLessons, _Start, _correct, _shoot
from simulation import Simulation


class _Straight:
    """A deterministic driver that boosts ahead without aiming."""
    def action_logits(self, x):
        policy = torch.zeros((len(x), 8, 3))
        policy[:, 0, 2] = 1
        policy[:, 1:5, 1] = 1
        policy[:, 6, 1] = 1
        return policy


class GroundLessonsTests(TestCase):
    def test_steer_once_then_return_control_and_confirm_the_shot(self):
        actor = _Straight()
        for size, slot, attack, seed in ((1, 0, False, 3), (2, 3, True, 1), (3, 5, False, 0)):
            with self.subTest(size=size):
                sim = Simulation(917, size, reference=True)
                start = _Start(size, seed, slot, attack, .55, "aggressive", 30)
                initial, rows = _shoot(sim, start, actor, lambda: None)
                self.assertEqual(initial, "wide")
                x, steer = _correct(sim, start, actor, rows, Random(712), lambda: None)
                tick, = (i for i, (row, _) in enumerate(rows) if np.array_equal(x, row))
                self.assertLess(tick, len(rows)-1)
                self.assertNotEqual(steer, rows[tick][1])
                self.assertEqual(x[35], 1)
                for offset in (0, WIDTH):
                    self.assertFalse(x[offset+V4_WIDTH:offset+V5_WIDTH].any())
                result, fixed = _shoot(sim, start, actor, lambda: None, (tick, steer))
                self.assertEqual(result, "shot")
                np.testing.assert_array_equal(x, fixed[tick][0])
                self.assertTrue(all(raw == 1 for _, raw in fixed))
                self.assertFalse(np.array_equal(fixed[tick + 1][0], rows[tick + 1][0]))

    def test_skip_unusable_and_successful_starts(self):
        lessons, stats = GroundLessons(), Counter()
        with patch("neural_ground_lessons._shoot", side_effect=[("other", []), ("shot", [])]), \
                patch("neural_ground_lessons._correct") as branch:
            for i in range(2):
                lessons.practice(_Straight(), Random(i), stats, lambda: None)
            branch.assert_not_called()
        self.assertEqual(stats, Counter(ground_tries=2))
        self.assertIsNone(lessons.sample(24, Random(11)))

    def test_require_equal_inputs_before_correction(self):
        x = np.zeros(INPUTS, np.float32)
        x[35] = 1
        rows = [(x, 1)] * 9
        replay = [(x + 1, 1)] * 9
        with patch("neural_ground_lessons._shoot", return_value=("shot", replay)):
            self.assertIsNone(_correct(None, None, None, rows, Random(11), lambda: None))

    def test_steering_only_mask_without_repetition_or_reteaching_solved_rows(self):
        lessons, rng = GroundLessons(), Random(4)
        lessons.actor = _Straight()
        for seed in range(16):
            lessons.rows[seed] = np.full(INPUTS, seed+1, np.float32), 0 if seed % 2 else 1
        x, y = lessons.sample(32, rng)
        self.assertEqual((x.shape, y.shape), ((32, INPUTS), (32, 8)))
        self.assertEqual((x.dtype, y.dtype), (np.float32, np.int64))
        self.assertEqual(len(np.unique(x[:, 0])), 17)
        self.assertEqual(np.count_nonzero(y != -1), 8)
        np.testing.assert_array_equal(np.sort(x[y[:, 1] == 0, 0]), np.arange(2, 17, 2))
        self.assertTrue((y[x[:, 0] == 0] == -1).all())
        self.assertIsNone(lessons.sample(0, rng))

    def test_cancel_before_collecting(self):
        def stop():
            raise InterruptedError

        lessons, stats = GroundLessons(), Counter()
        with self.assertRaises(InterruptedError):
            lessons.practice(_Straight(), Random(0), stats, stop)
        self.assertFalse(stats)
        self.assertFalse(lessons.rows)
