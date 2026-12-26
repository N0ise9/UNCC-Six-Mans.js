"""The reset needs a real inversion, contact and controlled release."""
from unittest import TestCase

import numpy as np

from academy_audit import starts
from academy_episode import _start, episode
from academy_feedback import measures
from academy_mechanics import Instruction
from academy_suite import curriculum


class AcademySingleResetTests(TestCase):
    def test_short_approaches_and_fast_crossing_passes_require_controlled_exits(self):
        skill = curriculum("flip_reset")
        for level, indices in ((1, (3, 8)), (4, (2,)), (7, (4, 5))):
            cases = list(starts("flip_reset", level, 2026122717, 9))
            guide = Instruction(level, skill.levels[level-1].radius, 3)
            for index in indices:
                with self.subTest(level=level, index=index):
                    demo = guide.demonstrate(cases[index][1])
                    self.assertTrue(demo["success"])
                    self.assertLessEqual(demo["error"], 2.)

    def test_roll_then_counterroll_beats_a_blind_pulse(self):
        for seed in (0, 5, 9):
            case = ("flip_reset", 1, seed, .95)
            sim, _, _ = _start(*case)
            initial = sim.neural_frame(0)
            self.assertFalse(initial.flip_available)
            self.assertGreater(initial.ball[2]-initial.me.pos[2], 300.)
            demo = episode(*case)
            self.assertTrue(demo["success"])
            self.assertLessEqual(demo["error"], 2.)
            self.assertTrue(any(0. < abs(x-1.) < 1. for x in demo["actions"][:, 4]))
            side = 1 if initial.me.roll > 0 else -1
            for strategy in ("coast", "roll", "boost", "pulse"):
                with self.subTest(seed=seed, strategy=strategy):
                    def blind(_):
                        nonlocal tick
                        tick += 1
                        roll = 0 if strategy == "coast" or strategy == "pulse" and tick > 5 else side
                        fast = int(strategy == "boost")
                        return np.array([[1.+fast, 1., 1., 1., 1.+roll, 0., fast, 0.]])
                    tick = 0
                    row = episode(*case, act=blind)
                    result, _ = measures(curriculum("flip_reset"), dict(level=7, practiceRadius=2.), [row])
                    self.assertEqual(result["passed"], 0)
                    if strategy != "pulse":
                        self.assertFalse(row["success"])
