"""Exercise varied high-speed catches, challenge timing and post-dodge contacts."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction
from academy_suite import curriculum
from neural_academy_approach_test import FINAL, untrained


def frozen_attempts(key, seed, count, indices):
    guide = Instruction(7, 2., 3)
    skill = curriculum(key)
    demos = [guide.demonstrate(a) for _, a in starts(key, 7, 2026123105, 36)]
    player = untrained()
    player.flick_aim.fit(key, demos, skill, FINAL)
    fields = [a for _, a in starts(key, 7, seed, count)]
    args = [fields[i] for i in indices]
    with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor in assessment")), \
         patch("academy_flick._proposals", side_effect=AssertionError("Teacher timing in assessment")):
        rows = episodes_batch(args, Decisions(player, args))
    return args, rows, player


class FlickPressureTests(TestCase):
    def test_tight_feed_needs_speed_control_and_a_quick_release_under_pressure(self):
        # The first defender can intercept the normal launch. The second feed
        # produces continuous contact if the car fails to ease off in time.
        args, rows, player = frozen_attempts("flick", 2026123104, 297, (22, 229, 2, 5, 83, 107, 137, 182, 278))
        self.assertEqual(measures(curriculum("flick"), FINAL, rows)[0]["passed"], len(rows))
        self.assertTrue(any(0. < row["actions"][0, 0] < 1. for row in rows))
        self.assertTrue(any(1. < row["actions"][0, 0] < 1.25 for row in rows))
        jumps = np.flatnonzero(rows[0]["actions"][:, 5])
        self.assertEqual(jumps[-1]-jumps[0], 3)
        self.assertEqual(rows[0]["actions"][jumps[-1]-1, 5], 0.)
        with patch("academy_flick._challenged", return_value=False):
            late = episodes_batch(args[:1], Decisions(player, args[:1]))[0]
        self.assertFalse(late["success"])

    def test_wait_for_angle_or_delay_while_releasing_before_the_challenge(self):
        for key, indices in (("flick_45", (41,)), ("flick_90", (34,)), ("delayed_flick", (20, 37, 44))):
            with self.subTest(skill=key):
                args, rows, _ = frozen_attempts(key, 2026123106, 54, indices)
                self.assertEqual(measures(curriculum(key), FINAL, rows)[0]["passed"], len(args))
                if key == "delayed_flick":
                    for row in rows:
                        jumps = np.flatnonzero(row["actions"][:, 5])
                        self.assertGreaterEqual(jumps[-1]-jumps[0], 6)
