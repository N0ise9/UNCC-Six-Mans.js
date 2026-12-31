"""The learned Doomsee route must score in the actual field without a second hit."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_dish_aim import plan_dish
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, _upgrade, controls
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class DishTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = "doomsee"
        cls.skill = curriculum(cls.key)
        guide = Instruction(7, 2., 3)
        cls.demos = [guide.demonstrate(a) for _, a in starts(cls.key, 7, 2026122791, 36)]

    def test_only_qualified_practice_can_supply_the_dodge_and_jump(self):
        player = untrained()
        old = {k: v for k, v in player.state_dict().items() if not k.startswith("dish_aim.")}
        player.load_state_dict(_upgrade(old))
        row = next(r for r in self.demos if r["success"] and r["error"] <= 2.)
        actions = row["actions"].copy()
        actions[np.flatnonzero(actions[:, 5])[-1], 5] = 0.
        invalid = [dict(row, success=False), dict(row, error=2.1), dict(row, actions=actions),
                   dict(row, proposals=3, instructorAttempt=2)]
        bank = player.dish_aim
        bank.fit(self.key, invalid, self.skill, FINAL)
        self.assertEqual(int(bank.examples[0]), 0)
        bank.fit(self.key, [row]*30, self.skill, FINAL)
        self.assertEqual(int(bank.examples[0]), 1)
        self.assertIsNone(plan_dish(player, row["states"][:1]))

    def test_frozen_policy_needs_an_airborne_dodge_and_a_clean_goal(self):
        player, frozen = untrained(), untrained()
        player.dish_aim.fit(self.key, self.demos, self.skill, FINAL)
        self.assertGreaterEqual(int(player.dish_aim.examples[0]), 24)
        frozen.load_state_dict(player.state_dict())
        cases = [a for _, a in starts(self.key, 7, 2026122792, 27)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor in assessment")), \
             patch("neural_attacks.dish", side_effect=AssertionError("Used teacher timing")), \
             patch("neural_attacks._dish_aim", side_effect=AssertionError("Used teacher aim")):
            rows = episodes_batch(cases, Decisions(frozen, cases), diagnose=True)
            self.assertGreaterEqual(measures(self.skill, FINAL, rows)[0]["passed"], 26)
            case, row = next((a, r) for a, r in zip(cases, rows) if r["success"] and r["error"] <= 2.)
            np.testing.assert_array_equal(row["actions"], episode(*case, controls(frozen))["actions"])
            self.assertTrue(all(state == 2 for state, _ in row["checks"].values()))
            jump, dodge = np.flatnonzero(row["actions"][:, 5])
            self.assertTrue(row["states"][jump, 35])
            self.assertFalse(row["states"][dodge, 35])
            self.assertLess(dodge, np.flatnonzero(row["states"][:, 8])[0])
            for index in (jump, dodge):
                actions = row["actions"].copy()
                actions[index, 5] = 0.
                stream = iter(actions)
                idle = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
                self.assertFalse(episode(*case, act=lambda _: next(stream, idle)[None])["success"])
        for name, value in player.dish_aim.state_dict().items():
            self.assertTrue(torch.equal(value, frozen.dish_aim.state_dict()[name]))
