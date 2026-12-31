"""Exercise catch-to-flick transfer without an instructor in assessment."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_flick_aim import FLICKS, plan_flicks
from academy_mechanics import Instruction, _upgrade, controls
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class FlickAimTests(TestCase):
    @classmethod
    def setUpClass(cls):
        guide = Instruction(7, 2., 3)
        cls.rows = {key: [guide.demonstrate(a) for _, a in starts(key, 7, 20261226843, 36)]
                    for key in FLICKS}

    def test_reject_unverified_failures_duplicates_and_wrong_release(self):
        p = untrained()
        old = {k: v for k, v in p.state_dict().items() if not k.startswith("flick_aim.")}
        p.load_state_dict(_upgrade(old))
        for i, key in enumerate(FLICKS):
            row = next(r for r in self.rows[key] if r["success"] and r["error"] <= 2. and "flickBalance" in r)
            bad = [dict(row, **change) for change in
                   (dict(proposals=4), dict(success=False), dict(error=2.1),
                    dict(seconds=7.), dict(stability=.49), dict(efficiency=.49))]
            p.flick_aim.fit(key, bad+self.rows[FLICKS[i-1]], curriculum(key), FINAL)
            self.assertEqual(int(p.flick_aim.examples[i]), 0)
            p.flick_aim.fit(key, [row]*30, curriculum(key), FINAL)
            self.assertEqual(int(p.flick_aim.examples[i]), 1)
            self.assertIsNone(plan_flicks(p, row["states"][:1]))

    def test_frozen_bank_times_the_native_dodge_on_new_carries(self):
        original, frozen = untrained(), untrained()
        for key, rows in self.rows.items():
            original.flick_aim.fit(key, rows, curriculum(key), FINAL)
        self.assertGreaterEqual(int(original.flick_aim.examples.min()), 24)
        frozen.load_state_dict(original.state_dict())
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor during assessment")), \
             patch("academy_flick._proposals", side_effect=AssertionError("Teacher timing during assessment")):
            for key in FLICKS:
                with self.subTest(skill=key):
                    cases = [a for level in (1, 4, 7) for _, a in starts(key, level, 20261226844, 9)]
                    rows = episodes_batch(cases, Decisions(frozen, cases))
                    score = measures(curriculum(key), FINAL, rows)[0]
                    self.assertGreaterEqual(score["passed"], 26, (key, score))
                    self.assertGreaterEqual(score["groups"]["pressure"][0], 8)
                    case, row = next((a, r) for a, r in zip(cases, rows) if r["success"])
                    np.testing.assert_array_equal(episode(*case, controls(frozen))["actions"], row["actions"])
                    actions = row["actions"].copy()
                    jump = np.flatnonzero(actions[:, 5])
                    if key == "delayed_flick":
                        self.assertGreaterEqual(jump[-1]-jump[0], 6)
                    actions[jump[-1], 5] = 0.
                    path = iter(actions)
                    idle = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
                    self.assertFalse(episode(*case, act=lambda _: next(path, idle)[None])["success"])
        for k, value in original.flick_aim.state_dict().items():
            self.assertTrue(torch.equal(value, frozen.flick_aim.state_dict()[k]))
