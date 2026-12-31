"""A redirect has to transfer from verified crosses to independent moving passes."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, _upgrade, controls
from academy_redirect_aim import FAMILY, TASK, plan_redirects
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class RedirectTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skill = curriculum("redirect")
        guide = Instruction(1, cls.skill.levels[0].radius, 1)
        cls.demos = [guide.demonstrate(arg) for _, arg in starts("redirect", 1, 746687, 36)]

    def test_only_distinct_qualified_crosses_enable_control(self):
        player = untrained()
        old = {k: v for k, v in player.state_dict().items() if not k.startswith("redirect_aim.")}
        player.load_state_dict(_upgrade(old))
        model = player.redirect_aim
        good = next(r for r in self.demos if measures(self.skill, FINAL, [r])[0]["passed"])
        weak = [dict(good, **change) for change in (
            dict(success=False), dict(error=2.01), dict(proposals=2), dict(seconds=12.),
            dict(efficiency=.1), dict(stability=.1))]
        weak.append({k: v for k, v in good.items() if k != "redirectAim"})
        model.fit(weak, self.skill, FINAL)
        self.assertEqual(int(model.examples), 0)
        model.fit([good]*30, self.skill, FINAL)
        self.assertEqual(int(model.examples), 1)
        self.assertIsNone(plan_redirects(player, good["states"][:1]))
        model.fit(self.demos, self.skill, FINAL)
        self.assertGreaterEqual(int(model.examples), 24)
        for index in (FAMILY, TASK, 6, 8, 35, 36):
            x = good["states"][:1].copy()
            x[0, index] = 1.-x[0, index]
            self.assertIsNone(plan_redirects(player, x))

    def test_frozen_learner_finishes_new_crosses_without_instructor(self):
        player = untrained()
        player.redirect_aim.fit(self.demos, self.skill, FINAL)
        saved = untrained()
        saved.load_state_dict(player.state_dict())
        args = [a for level in (1, 4, 7) for _, a in starts("redirect", level, 319278, 9)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor in assessment")), \
             patch("neural_specials._meet_cross", side_effect=AssertionError("Instructor in learner")):
            rows = episodes_batch(args, Decisions(saved, args))
            single = episode(*args[0], controls(saved))
        self.assertGreaterEqual(measures(self.skill, FINAL, rows)[0]["passed"], len(args)-1)
        np.testing.assert_array_equal(single["actions"], rows[0]["actions"])
        self.assertFalse(any("redirectAim" in row for row in rows))
        self.assertTrue(any(row["states"][0, 9] > 0 for row in rows))
        self.assertTrue(any(row["states"][0, 9] < 0 for row in rows))
        for key, value in saved.redirect_aim.state_dict().items():
            self.assertTrue(torch.equal(value, player.redirect_aim.state_dict()[key]))
