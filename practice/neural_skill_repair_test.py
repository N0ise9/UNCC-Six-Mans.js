"""Independent practice must isolate the player's contribution to a lost skill."""
from collections import Counter
from dataclasses import replace
from random import Random
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from arena import Car, Controls, Frame
from neural_features import INPUTS, V4_WIDTH, V5_WIDTH, WIDTH
from neural_model import Agent
from neural_skill_repair import Repairs, _target
from neural_trials import run_skill


def parked(x):
    scores = torch.zeros(len(x), 8, 3)
    scores[:, :5, 1] = 1.
    return scores


def intercept(x):
    """A deterministic fixture to make a real, aimed ground shot in RocketSim."""
    scores = parked(x)
    scores[:, 0, 2] = 2.
    turn = x[:, 25] * x[:, 10] - x[:, 26] * x[:, 9]
    scores[:, 1, 2] = turn + .99
    scores[:, 1, 0] = .99 - turn
    scores[:, 6, 1] = 1.
    return scores


class SkillRepairTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.r = Repairs()
        self.student = Mock(action_logits=parked)
        self.counts = Counter()
        self.weights = Agent().state_dict()

    def register(self):
        self.r.register(2, 15, self.weights)
        self.r.teachers[2][1].action_logits = intercept

    def compare(self, seed=7):
        self.r.compare(self.student, Random(seed), self.counts, lambda: None)

    def test_real_pair_identical_training_start_only_measured_player_uncued(self):
        self.register()
        with patch("neural_skill_repair.run_skill", wraps=run_skill) as run:
            self.compare()
        first, second = run.call_args_list
        self.assertEqual(first.args[:4], second.args[:4])
        size, seed, slot, skill = first.args[:4]
        self.assertEqual((size, slot, skill), (2, 3, "ground"))
        self.assertLess(seed, 1 << 63)
        self.assertEqual(first.kwargs["difficulty"], second.kwargs["difficulty"])
        self.assertTrue(first.kwargs["strict"] and second.kwargs["strict"])
        self.assertEqual(first.args[-1].style, second.args[-1].style)
        self.assertEqual(self.counts["repair_2_ground_verified"], 1)
        x, y = self.r.lessons[2, "ground"][seed]
        self.assertEqual(len(x), self.counts["repair_frames"])
        for offset in (0, WIDTH):
            self.assertFalse(x[:, offset+V4_WIDTH:offset+V5_WIDTH].any())
        np.testing.assert_equal(x[2:, WIDTH:], x[:-2, :WIDTH])
        self.assertTrue((y[:, 2:5] == -1).all())
        self.assertTrue((y[:, 0] == 2).all())
        self.assertTrue((y[:, 6] == 1).all())
        # Repeating the same start cannot fill the bank or unlock sampling.
        self.compare()
        self.assertEqual(self.counts["repair_verified"], 1)
        self.assertIsNone(self.r.sample(8, Random(1)))

    def test_missing_teacher_student_success_or_failed_teacher_cannot_teach(self):
        with patch("neural_skill_repair.run_skill") as run:
            self.compare()
            run.assert_not_called()
        self.register()
        self.student.action_logits = intercept
        with patch("neural_skill_repair.run_skill", wraps=run_skill) as run:
            self.compare()
            run.assert_called_once()
        self.assertEqual(self.counts["repair_student"], 1)
        self.student.action_logits = parked
        self.r.teachers[2][1].action_logits = parked
        self.compare()
        self.assertEqual(self.counts["repair_compared"], 2)
        self.assertFalse(self.counts["repair_verified"])
        self.assertFalse(self.r.lessons[2, "ground"])

    def test_stop_propagates_without_adding_partial_trial(self):
        self.register()
        check = Mock(side_effect=InterruptedError())
        with self.assertRaises(InterruptedError):
            self.r.compare(self.student, Random(7), self.counts, check)
        self.assertFalse(self.counts)

    def test_coverage_before_reuse_and_per_mode_retirement(self):
        self.register()
        for seed in (7, 18, 22, 25, 32, 35, 48, 62):
            self.compare(seed)
        n = self.counts["repair_frames"]
        self.assertGreater(n, 48)
        x, y = self.r.sample(n, Random(2))
        self.assertEqual(x.shape, (n, INPUTS))
        self.assertEqual(y.shape, (n, 8))
        self.assertEqual((x.dtype, y.dtype), (np.float32, np.int64))
        self.assertEqual(len(np.unique(x, axis=0)), n)
        padded, labels = self.r.sample(n + 100, Random(2))
        self.assertEqual((labels >= 0).any(1).sum(), n)
        self.assertEqual((padded == 0).all(1).sum(), 100)
        self.student.action_logits = self.r.teachers[2][1].action_logits
        self.assertTrue((self.r.sample(n, Random(3))[1] == -1).all())
        self.r.register(3, 16, self.weights)
        self.r.register(2, 15, self.weights)
        self.assertEqual(self.r.sample(128, Random(2))[0].shape, (128, INPUTS))
        self.r.register(2, 17, self.weights)
        self.assertIsNone(self.r.sample(8, Random(2)))

    def test_ignore_irrelevant_controls_and_idle_frames(self):
        car = Car(0, 0, (0, 0, 17), (300, 100, 0), 0, 0)
        frame = Frame(0., car, (), (0, 0, 100), (0, 0, 0))
        self.assertIsNone(_target(frame, Controls(pitch=1., boost=True)))
        flight = replace(frame, me=replace(car, grounded=False), flip_available=False)
        self.assertIsNone(_target(flight, Controls(steer=1., jump=True, handbrake=True)))
        self.assertEqual(_target(flight, Controls(roll=-1.)), [1, -1, 1, 1, 0, -1, -1, -1])
        self.assertEqual(_target(frame, Controls(pitch=1., jump=True))[2], 2)
