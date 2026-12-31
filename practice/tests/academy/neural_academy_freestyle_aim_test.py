"""Verified full-field execution of independently learned dash controls."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_freestyle_aim import DASHES, plan_freestyle
from academy_mechanics import Instruction, _upgrade
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class FreestyleAimTests(TestCase):
    @classmethod
    def setUpClass(cls):
        guide = Instruction(7, 2., 3)
        cls.demos = {k: [guide.demonstrate(a) for _, a in starts(k, 7, 2027010617, 36)]
                     for k in DASHES}

    def test_only_independent_verified_timings_enter_the_matching_bank(self):
        player = untrained()
        old = {k: v for k, v in player.state_dict().items() if not k.startswith("freestyle_aim.")}
        player.load_state_dict(_upgrade(old))
        for i, key in enumerate(DASHES):
            row = next(r for r in self.demos[key] if r["success"] and r["error"] <= 2.)
            bad = [dict(row, **change) for change in (
                dict(success=False), dict(error=2.1), dict(stability=.1),
                dict(proposals=2, instructorAttempt=1))]
            bank = player.freestyle_aim
            bank.fit(key, bad+self.demos[DASHES[i-1]], curriculum(key), FINAL)
            self.assertEqual(int(bank.examples[i]), 0)
            bank.fit(key, [row]*30, curriculum(key), FINAL)
            self.assertEqual(int(bank.examples[i]), 1)
            self.assertIsNone(plan_freestyle(player, row["states"][:1]))

    def test_frozen_dashes_on_new_spawns_require_the_final_dodge(self):
        player = untrained()
        for key, demos in self.demos.items():
            player.freestyle_aim.fit(key, demos, curriculum(key), FINAL)
        self.assertGreaterEqual(int(player.freestyle_aim.examples.min()), 24)
        frozen = untrained()
        frozen.load_state_dict(player.state_dict())
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor in assessment")), \
             patch("neural_freestyle.demonstration", side_effect=AssertionError("Teacher inputs")):
            for key in DASHES:
                with self.subTest(key=key):
                    args = [a for l in (1, 4, 7) for _, a in starts(key, l, 2027010618, 9)]
                    rows = episodes_batch(args, Decisions(frozen, args))
                    score = measures(curriculum(key), FINAL, rows)[0]
                    self.assertGreaterEqual(score["passed"], 26, score)
                    row = rows[-1]
                    self.assertTrue(row["success"])
                    actions = row["actions"].copy()
                    jumps = np.flatnonzero(actions[:, 5])
                    self.assertEqual(len(jumps), 2 if key == "hel_jump" else 4)
                    actions[jumps[-1], 5] = 0.
                    stream = iter(actions)
                    neutral = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
                    replay = episode(*args[-1], lambda _: next(stream, neutral)[None])
                    self.assertFalse(replay["success"])
        for k, t in player.freestyle_aim.state_dict().items():
            self.assertTrue(torch.equal(t, frozen.freestyle_aim.state_dict()[k]))
