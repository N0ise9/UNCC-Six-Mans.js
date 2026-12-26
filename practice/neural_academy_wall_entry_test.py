"""Check learned wall routes through rising and falling crossings."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, controls
from academy_suite import curriculum
from neural_academy_approach_test import FINAL, untrained


class WallEntryTests(TestCase):
    def test_off_wall_jump_and_falling_cross_use_verified_approaches(self):
        skill = curriculum("wall")
        guide = Instruction(7, 2., 3)
        player = untrained()
        demos = [guide.demonstrate(a) for _, a in starts("wall", 7, 622526, 36)]
        player.entry_aim.fit("wall", demos, skill, FINAL)
        self.assertGreaterEqual(int(player.entry_aim.examples[1]), 24)
        args = [a for i, (_, a) in enumerate(starts("wall", 7, 622527, 81))
                if i in (55, 65)]
        with patch("academy_entry.approach", side_effect=AssertionError("Called teacher")):
            rows = episodes_batch(args, Decisions(player, args))
            result = measures(skill, FINAL, rows)[0]
            self.assertEqual(result["passed"], len(args), result)
            self.assertEqual({np.sign(row["states"][0, 19]) for row in rows}, {-1., 1.})
            self.assertTrue(any(row["success"] and row["actions"][:, 5].any() for row in rows))
            for a, row in zip(args, rows):
                single = episode(*a, controls(player))
                np.testing.assert_array_equal(single["actions"], row["actions"])
