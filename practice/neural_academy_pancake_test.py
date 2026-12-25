"""A wall pin needs genuine wheel support and a controlled reset."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import controls
from academy_suite import curriculum
from neural_academy_approach_test import FINAL, untrained


class WallPinTests(TestCase):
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
