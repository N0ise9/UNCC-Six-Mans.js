"""Train on qualified wheel resets and assess a frozen bank on unseen passes."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, _upgrade, controls
from academy_single_reset_aim import plan_single_reset
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class SingleResetTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skill = curriculum("flip_reset")
        guide = Instruction(7, 2., 3)
        cls.demos = [guide.demonstrate(a) for level in (1, 4, 7)
                     for _, a in starts("flip_reset", level, 2026122819, 18)]

    def test_only_direct_precise_resets_enter_the_bank(self):
        player = untrained()
        old = {k: v for k, v in player.state_dict().items() if not k.startswith("single_reset_aim.")}
        player.load_state_dict(_upgrade(old))
        model = player.single_reset_aim
        good = next(r for r in self.demos if r["success"] and r["error"] <= 2. and "singleReset" in r)
        bad = [dict(good, **change) for change in
               (dict(success=False), dict(proposals=99), dict(error=2.01), dict(hint=True),
                dict(stability=.49), dict(efficiency=.49), dict(seconds=8.))]
        jumped = good["actions"].copy()
        jumped[0, 5] = 1.
        bad.append(dict(good, actions=jumped))
        model.fit(bad, self.skill, FINAL)
        self.assertEqual(int(model.examples), 0)
        model.fit([good]*30, self.skill, FINAL)
        self.assertEqual(int(model.examples), 1)
        self.assertIsNone(plan_single_reset(player, good["states"][:1]))

    def test_transfer_controls_the_roll_and_keeps_the_acquired_flip(self):
        player, frozen = untrained(), untrained()
        player.single_reset_aim.fit(self.demos, self.skill, FINAL)
        self.assertGreaterEqual(int(player.single_reset_aim.examples), 24)
        frozen.load_state_dict(player.state_dict())
        cases = [a for level in (1, 4, 7) for _, a in starts("flip_reset", level, 2026122820, 9)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Teacher in assessment")), \
             patch("academy_resets.single", side_effect=AssertionError("Instructor search in assessment")):
            rows = episodes_batch(cases, Decisions(frozen, cases))
            score = measures(self.skill, FINAL, rows)[0]
            self.assertGreaterEqual(score["passed"], 26, score)
            self.assertGreaterEqual(score["groups"]["pressure"][0], 8)
            args, row = next((a, r) for a, r in zip(cases, rows) if r["success"])
            np.testing.assert_array_equal(episode(*args, controls(frozen))["actions"], row["actions"])
            self.assertFalse(row["actions"][:, 5].any())
            # Keep the pitch, heading and throttle, but remove the roll.
            actions = row["actions"].copy()
            actions[:, 4] = 1.
            stream = iter(actions)
            idle = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
            self.assertFalse(episode(*args, lambda _: next(stream, idle)[None])["success"])
        for name, value in player.single_reset_aim.state_dict().items():
            self.assertTrue(torch.equal(value, frozen.single_reset_aim.state_dict()[name]))

    def test_late_air_throttle_controls_spin_on_fast_crossing_passes(self):
        guide = Instruction(7, 2., 3)
        demos = [guide.demonstrate(a) for _, a in starts("flip_reset", 7, 2027010205, 72)]
        player = untrained()
        player.single_reset_aim.fit(demos, self.skill, FINAL)
        self.assertTrue((player.single_reset_aim.bank[0, :, 12] != 0.).any())
        fields = [a for _, a in starts("flip_reset", 7, 2027010202, 297)]
        # Old profiles coasted at 0.4 seconds even if wheel contact was
        # still several decisions away. Replay the same pitch, yaw and
        # roll with that coast to verify what the pedal actually fixes.
        cases = [fields[i] for i in (2, 5, 72, 145, 274)]
        with patch("academy_resets.single", side_effect=AssertionError("Instructor during assessment")):
            rows = episodes_batch(cases, Decisions(player, cases))
        self.assertEqual(measures(self.skill, FINAL, rows)[0]["passed"], len(cases))
        for case, row in zip(cases, rows, strict=True):
            with self.subTest(case=case[2]):
                self.assertFalse(row["actions"][:, 5].any())
                self.assertTrue(np.any(row["actions"][6:, 0] < 1.))
                actions = row["actions"].copy()
                actions[6:, 0] = 1.
                stream = iter(actions)
                neutral = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
                coast = episode(*case, act=lambda _: next(stream, neutral)[None])
                self.assertFalse(coast["success"])
                self.assertTrue(coast["states"][:, 6].any())

    def test_fast_passes_leave_a_controlled_reset(self):
        guide = Instruction(7, 2., 3)
        demos = [guide.demonstrate(a) for _, a in starts("flip_reset", 7, 2026122990, 36)]
        player = untrained()
        player.single_reset_aim.fit(demos, self.skill, FINAL)
        fields = [a for _, a in starts("flip_reset", 7, 2026122993, 54)]
        # These pressure starts include accurate wheel hits that used
        # to spin beyond the allowed exit rate before separation.
        cases = fields[2::3]
        with patch("academy_resets.single", side_effect=AssertionError("Teacher in assessment")):
            rows = episodes_batch(cases, Decisions(player, cases))
        self.assertEqual(measures(self.skill, FINAL, rows)[0]["passed"], len(cases))
