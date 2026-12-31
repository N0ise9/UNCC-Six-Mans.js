"""Require the full moving carry, takeoff or yaw correction and controlled exit."""
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_carry import CARRIES
from academy_carry_aim import CarryAim, plan_carries
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, controls, _upgrade
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class CarryTests(TestCase):
    @classmethod
    def setUpClass(cls):
        guide = Instruction(7, 2., 1)
        cls.rows = {key: [guide.demonstrate(a) for _, a in starts(key, 2, 319114, 36)]
                    for key in CARRIES}

    def test_verified_evidence_only(self):
        player = untrained()
        old = {k: v for k, v in player.state_dict().items() if not k.startswith("carry_aim.")}
        player.load_state_dict(_upgrade(old))
        for i, key in enumerate(CARRIES):
            model = player.carry_aim
            row = next(r for r in self.rows[key] if r["success"] and r["error"] <= 2.)
            weak = [dict(row, **change) for change in (dict(proposals=2), dict(success=False),
                    dict(seconds=7.), dict(error=2.1), dict(stability=.49), dict(efficiency=.49))]
            model.fit(key, weak+self.rows[CARRIES[i-1]], curriculum(key), FINAL)
            self.assertEqual(int(model.examples[i]), 0)
            model.fit(key, [row]*30, curriculum(key), FINAL)
            self.assertEqual(int(model.examples[i]), 1)
            self.assertIsNone(plan_carries(player, row["states"][:1]))

    @skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cpu_and_gpu_repeat_updates_agree(self):
        a, b = CarryAim(), CarryAim().cuda()
        for key, rows in self.rows.items():
            for samples in (rows[:24], rows[16:]):
                for model in (a, b):
                    model.fit(key, samples, curriculum(key), FINAL)
        self.assertGreaterEqual(int(b.examples.min()), 24)
        for k, value in b.state_dict().items():
            torch.testing.assert_close(value.cpu(), a.state_dict()[k], atol=0., rtol=0.)

    def test_high_level_pop_profiles_retime_a_shorter_approach(self):
        key = "ground_air"
        guide = Instruction(7, 2., 3)
        model = untrained()
        demos = [guide.demonstrate(a) for _, a in starts(key, 7, 2026122693, 54)]
        model.carry_aim.fit(key, demos, curriculum(key), FINAL)
        args = list(starts(key, 1, 2026122694, 54))[13][1]
        with patch("academy_carry.demonstrate", side_effect=AssertionError("Assisted retest")):
            row = episode(*args, controls(model))
        self.assertEqual(measures(curriculum(key), FINAL, [row])[0]["passed"], 1)

    def test_frozen_learner_and_blind_controls(self):
        p = untrained()
        for key, rows in self.rows.items():
            p.carry_aim.fit(key, rows, curriculum(key), FINAL)
        saved = untrained()
        saved.load_state_dict(p.state_dict())
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor in exam")), \
             patch("academy_carry.demonstrate", side_effect=AssertionError("Assisted exam")):
            for key in CARRIES:
                args = [a for level in (1, 4, 7) for _, a in starts(key, level, 190234, 9)]
                results = episodes_batch(args, Decisions(saved, args), diagnose=True)
                report = measures(curriculum(key), FINAL, results)[0]
                self.assertGreaterEqual(report["passed"], 24, (key, report))
                case, row = next((a, r) for a, r in zip(args, results) if r["success"])
                # Keep the successful launch and first touch exactly intact.
                # A passive coast from there cannot complete either carry.
                hit = np.flatnonzero(row["states"][:, 8])[0]
                prefix = iter(row["actions"][:hit])
                neutral = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
                coast = episode(*case, lambda x: next(prefix, neutral)[None])
                self.assertFalse(coast["success"])
                np.testing.assert_array_equal(coast["states"][hit], row["states"][hit])
                self.assertTrue(row["actions"][:, 6].any())
                self.assertGreaterEqual(np.count_nonzero(row["states"][:, 8]), 2)
                if key == "ground_air":
                    self.assertTrue(row["actions"][:, 5].any())
                    self.assertNotEqual(row["actions"][0, 1], 1.)
                else:
                    self.assertFalse(row["actions"][:, 5].any())
                    self.assertTrue(np.any(row["actions"][:, 3] != 1.))
                single = episode(*args[0], controls(saved))
                np.testing.assert_array_equal(single["actions"], results[0]["actions"])
                def boost_only(states, indices):
                    return np.tile([2, 1, 1, 1, 1, 0, 1, 0], (len(states), 1))
                self.assertFalse(any(r["success"] for r in episodes_batch(args[:6], boost_only)))
        for k, value in p.carry_aim.state_dict().items():
            self.assertTrue(torch.equal(value, saved.carry_aim.state_dict()[k]))
