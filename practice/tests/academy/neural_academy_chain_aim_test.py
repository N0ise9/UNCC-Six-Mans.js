"""Verify transfer to new airborne launches without instructor or assessment feedback."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_chain_aim import CHAINS, plan_chains
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, _upgrade, controls
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained
from neural_air import _airborne_contact


class ChainAimTests(TestCase):
    @classmethod
    def setUpClass(cls):
        guide = Instruction(7, 2., 3)
        cls.rows = {key: [guide.demonstrate(a) for _, a in starts(key, 1, 2026122905, 45)]
                    for key in CHAINS}

    def test_checkpoint_upgrade_quality_origin_dedup_and_skill_isolation(self):
        p = untrained()
        old = {k: v for k, v in p.state_dict().items() if not k.startswith("chain_aim.")}
        p.load_state_dict(_upgrade(old))
        for i, key in enumerate(CHAINS):
            row = next(r for r in self.rows[key] if r["success"] and r["error"] <= 2.)
            bad = [dict(row, **change) for change in
                   (dict(proposals=4), dict(success=False), dict(error=2.1),
                    dict(seconds=9.), dict(stability=.49), dict(efficiency=.49))]
            p.chain_aim.fit(key, bad+self.rows[CHAINS[i-1]], curriculum(key), FINAL)
            self.assertEqual(int(p.chain_aim.examples[i]), 0)
            p.chain_aim.fit(key, [row]*30, curriculum(key), FINAL)
            self.assertEqual(int(p.chain_aim.examples[i]), 1)
            self.assertIsNone(plan_chains(p, row["states"][:1]))

    def test_ceiling_upgrade_preserves_preexisting_aerial_calibration(self):
        p = untrained()
        for key in CHAINS[:-1]:
            p.chain_aim.fit(key, self.rows[key], curriculum(key), FINAL)
        old = {k: v[:-1].clone() if k.startswith("chain_aim.") else v
               for k, v in p.state_dict().items()}
        loaded = untrained()
        loaded.load_state_dict(old)
        upgraded = _upgrade(old)
        for key, value in p.chain_aim.state_dict().items():
            self.assertTrue(torch.equal(value, loaded.chain_aim.state_dict()[key]))
            self.assertTrue(torch.equal(value, upgraded["chain_aim."+key]))

    def test_frozen_low_level_bank_must_earn_a_new_backboard_finish(self):
        original, frozen = untrained(), untrained()
        for key, rows in self.rows.items():
            original.chain_aim.fit(key, rows, curriculum(key), FINAL)
        self.assertGreaterEqual(int(original.chain_aim.examples.min()), 24)
        frozen.load_state_dict(original.state_dict())
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor during assessment")), \
             patch("academy_chain.ceiling_return", side_effect=AssertionError("Teacher during assessment")), \
             patch("academy_chain.chase", side_effect=AssertionError("Teacher during assessment")):
            for key in CHAINS:
                with self.subTest(skill=key):
                    cases = [a for level in (1, 4, 7) for _, a in starts(key, level, 2026122916, 9)]
                    rows = episodes_batch(cases, Decisions(frozen, cases))
                    score = measures(curriculum(key), FINAL, rows)[0]
                    self.assertGreaterEqual(score["passed"], 26, (key, score))
                    self.assertGreaterEqual(score["groups"]["pressure"][0], 8)
                    case, row = next((a, r) for a, r in zip(cases, rows) if r["success"])
                    np.testing.assert_array_equal(episode(*case, controls(frozen))["actions"], row["actions"])
                    actions = row["actions"].copy()
                    actions[:, 6] = 0.
                    path = iter(actions)
                    idle = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
                    self.assertFalse(episode(*case, act=lambda _: next(path, idle)[None])["success"])
        for k, value in original.chain_aim.state_dict().items():
            self.assertTrue(torch.equal(value, frozen.chain_aim.state_dict()[k]))

    def test_ball_contact_cannot_mask_world_contact_or_wall_landings(self):
        native = SimpleNamespace(has_world_contact=False, wheels_with_contact=(True,)*4,
                                 has_flip_or_jump=lambda: True)
        car = SimpleNamespace(pos=(187., 4856., 890.))
        self.assertTrue(_airborne_contact(native, car, 102.))
        self.assertFalse(_airborne_contact(native, car, 175.))
        for pos in [(187., 5100., 890.), (4070., 1200., 800.), (187., 3000., 17.), (0., 0., 2025.)]:
            self.assertFalse(_airborne_contact(native, SimpleNamespace(pos=pos), 102.))
        native.has_world_contact = True
        self.assertFalse(_airborne_contact(native, car, 102.))
        native.has_world_contact = False
        native.wheels_with_contact = (True, True, False, True)
        self.assertFalse(_airborne_contact(native, car, 102.))

    def test_actual_four_wheel_airborne_finish_still_counts(self):
        case = next(iter(starts("double_touch", 1, 7172913, 9)))[1]
        actions = episode(*case)["actions"].copy()
        actions[-4, 2] -= .65
        path = iter(actions)
        with patch("neural_air._airborne_contact", wraps=_airborne_contact) as contact:
            row = episode(*case, act=lambda _: next(path)[None])
        contact.assert_called_once()
        self.assertTrue(row["success"])
        self.assertLess(row["error"], 2.)
