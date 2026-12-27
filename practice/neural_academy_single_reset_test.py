"""The reset needs a real inversion, contact and controlled release."""
from math import ceil, dist
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_episode import _start, episode
from academy_feedback import measures
from academy_mechanics import Instruction
from academy_suite import curriculum
from arena import Controls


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

    def test_close_entries_rewind_the_original_pass_and_still_require_a_roll(self):
        def decisions(frame):
            gap = frame.ball[2] - frame.me.pos[2] - 112.
            return 15*gap/(frame.me.vel[2] - frame.velocity[2])

        fields = [a for _, a in starts("flip_reset", 1, 2027010209, 108)]
        for i in (6, 21, 27, 91, 106):
            case = fields[i]
            with self.subTest(i=i), patch("neural_air._run_up"):
                original = _start(*case)[0].neural_frame(0)
            steps = ceil(6 - decisions(original))
            self.assertGreater(steps, 0)
            sim = _start(*case)[0]
            start = sim.neural_frame(0)
            self.assertGreaterEqual(decisions(start), 6.)
            self.assertAlmostEqual(original.me.roll, start.me.roll)
            self.assertFalse(start.flip_available)
            for _ in range(steps):
                sim.step_neural(*([Controls()] * (case[1]*2)))
            coast = sim.neural_frame(0)
            for a, b in ((coast.ball, original.ball), (coast.velocity, original.velocity),
                         (coast.me.pos, original.me.pos), (coast.me.vel, original.me.vel)):
                self.assertLess(dist(a, b), .002)
            neutral = np.array([[1., 1., 1., 1., 1., 0., 0., 0.]])
            self.assertFalse(episode(*case, act=lambda _: neutral)["success"])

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
