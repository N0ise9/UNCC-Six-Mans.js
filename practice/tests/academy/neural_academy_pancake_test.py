"""A wall pin needs genuine wheel support and a controlled reset."""
from math import ceil, dist
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import _start, episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import controls
from academy_pancake import Pin
from academy_suite import curriculum
from arena import Controls
from tests.academy.neural_academy_approach_test import FINAL, untrained


class WallPinTests(TestCase):
    def test_early_roll_preserves_the_short_wall_pass(self):
        fields = [a for _, a in starts("pancake", 1, 2027010615, 63)]
        for i in (0, 9, 15, 21):
            with self.subTest(i=i):
                case = fields[i]
                with patch("neural_freestyle._run_up"):
                    original = _start(*case)[0].neural_frame(0)
                gap = abs(original.ball[0] - original.me.pos[0])
                extra = ceil(6 - 15*(gap - 112.)/abs(original.me.vel[0]))
                self.assertGreater(extra, 0)
                sim = _start(*case)[0]
                start = sim.neural_frame(0)
                self.assertFalse(start.flip_available)
                self.assertAlmostEqual(start.me.roll, original.me.roll)
                for _ in range(extra):
                    sim.step_neural(*([Controls()] * (2*case[1])))
                coast = sim.neural_frame(0)
                for first, second in ((coast.ball, original.ball), (coast.velocity, original.velocity),
                                      (coast.me.pos, original.me.pos), (coast.me.vel, original.me.vel)):
                    self.assertLess(dist(first, second), .002)

    def test_learn_verified_pin_controls_and_recover_the_flip_on_new_walls(self):
        player = untrained()
        key = "pancake"
        skill = curriculum(key)
        demos = [dict(episode(*a), proposals=1) for _, a in starts(key, 7, 592678, 36)]
        aim = player.pancake_aim
        aim.fit(key, [dict(r, success=False) for r in demos], skill, FINAL)
        self.assertEqual(int(aim.examples[0]), 0)
        aim.fit(key, demos+demos, skill, FINAL)
        self.assertGreaterEqual(int(aim.examples[0]), 24)
        self.assertLessEqual(int(aim.examples[0]), len(demos))
        args = [a for _, a in starts(key, 7, 25192, 18)]
        with patch("academy_pancake.demonstrate", side_effect=AssertionError("Instructor used during test")):
            rows = episodes_batch(args, Decisions(player, args), diagnose=True)
            single = episode(*args[0], controls(player))
        np.testing.assert_array_equal(rows[0]["actions"], single["actions"])
        self.assertGreaterEqual(measures(skill, FINAL, rows)[0]["passed"], 16)
        for row in rows:
            if row["success"]:
                self.assertTrue(all(state == 2 for state, _ in row["checks"].values()))

        # Short approaches and suspension contacts near a tick boundary
        # previously missed the final precision or lost the airborne exit.
        cases = []
        for level, indices in ((1, (0, 9, 15, 21)), (4, (3, 8, 44, 57))):
            fields = [a for _, a in starts(key, level, 2027010615, 63)]
            cases.extend(fields[i] for i in indices)
        with patch("academy_pancake.demonstrate", side_effect=AssertionError("Teacher in assessment")):
            rows = episodes_batch(cases, Decisions(player, cases), diagnose=True)
        neutral = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
        for case, row in zip(cases, rows, strict=True):
            with self.subTest(seed=case[2]):
                self.assertTrue(row["success"])
                self.assertLessEqual(row["error"], 2.)
                self.assertFalse(row["actions"][:, 5].any())
                self.assertTrue(row["states"][:, 6].any())
                # Keep every other input. Removing the air roll alone
                # must prevent both the wheel alignment and completion.
                sequence = row["actions"].copy()
                sequence[:, 4] = 1.
                actions = iter(sequence)
                self.assertFalse(episode(*case, act=lambda _: next(actions, neutral)[None])["success"])

        # Isolate release timing on fixed approaches. Without the brake
        # all four regain the dodge but hang on the suspension too long.
        for seed, count, index, trim, lead in ((2027010615, 63, 10, 0., -4.),
                                                (2027010615, 63, 44, -.1, -4.),
                                                (2027010616, 54, 22, -.05, -8.),
                                                (2027010616, 54, 38, -.05, -4.)):
            case = list(starts(key, 4, seed, count))[index][1]
            with self.subTest(seed=seed, index=index):
                with patch("academy_pancake.aim", return_value=Pin(trim, lead)):
                    row = episodes_batch([case], Decisions(player, [case]))[0]
                self.assertTrue(row["success"])
                sequence = row["actions"].copy()
                brake = sequence[:, 0] < 1.
                self.assertTrue(brake.any())
                self.assertTrue(row["states"][brake, 6].all())
                sequence[:, 0] = 1.
                actions = iter(sequence)
                coast = episode(*case, act=lambda _: next(actions, neutral)[None])
                self.assertTrue(coast["states"][:, 6].any())
                self.assertFalse(coast["success"])
