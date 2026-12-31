"""A backboard read needs a controlled rebound and a goal in the full field."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, controls, _upgrade
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class BoardAimTests(TestCase):
    def test_verified_angles_transfer_to_new_bounces_without_the_instructor(self):
        key = "backboard"
        skill = curriculum(key)
        guide = Instruction(7, 2., 3)
        demos = [guide.demonstrate(a) for _, a in starts(key, 1, 2026122668, 36)]
        player = untrained()
        old = {k: v for k, v in player.state_dict().items() if not k.startswith("board_aim.")}
        player.load_state_dict(_upgrade(old))
        fit = player.board_aim
        for change in (dict(success=False), dict(error=2.01), dict(proposals=9), dict(stability=.1)):
            fit.fit(key, [dict(r, **change) for r in demos], skill, FINAL)
        self.assertEqual(int(fit.examples[0]), 0)
        fit.fit(key, demos, skill, FINAL)
        count = int(fit.examples[0])
        self.assertGreaterEqual(count, 24)
        fit.fit(key, demos, skill, FINAL)
        self.assertEqual(int(fit.examples[0]), count)
        args = [a for level in (1, 4, 7) for _, a in starts(key, level, 2026122669, 9)]
        with patch("academy_board.read", side_effect=AssertionError("Instructor used")), \
                patch("academy_episode._Proposal", side_effect=AssertionError("Assisted exam")):
            rows = episodes_batch(args, Decisions(player, args), diagnose=True)
            result = measures(skill, FINAL, rows)[0]
            self.assertGreaterEqual(result["passed"], 26, result)
            # These wide returns previously produced no plan, a deflected goal
            # or a finish outside the two-degree margin. Use a bank fitted
            # only on the unrelated Level 1 examples above.
            wide = []
            for size, seed, indices in ((108, 2026122679, (65,)), (108, 2026122680, (5, 92)),
                                        (216, 2026122682, (38, 137)), (216, 2026122683, (122, 164)),
                                        (108, 2026122684, (77,))):
                wide.extend(a for i, (_, a) in enumerate(starts(key, 7, seed, size)) if i in indices)
            attempts = episodes_batch(wide, Decisions(player, wide), diagnose=True)
            self.assertEqual(len(attempts), 8)
            self.assertEqual(measures(skill, FINAL, attempts)[0]["passed"], 8,
                             [(r["success"], r["error"]) for r in attempts])
            for a, row in zip(args[::9], rows[::9]):
                single = episode(*a, controls(player))
                np.testing.assert_array_equal(row["actions"], single["actions"])
                self.assertNotIn("boardAim", single)
        self.assertEqual(int(fit.examples[0]), count)
