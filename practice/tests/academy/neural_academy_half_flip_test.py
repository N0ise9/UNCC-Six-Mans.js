"""Test the frozen half-flip policy in real, independently seeded arenas."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_half_flip import plan_flip, TASK
from academy_mechanics import Instruction, Player, _upgrade, cases, controls, curriculum
from academy_model import Driver


class HalfFlipTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skill = curriculum("half_flip")
        cls.stage = dict(level=7, practiceRadius=2.)
        guide = Instruction(7, 2., 3)
        cls.rows = [guide.demonstrate(args) for _, args in cases("half_flip", 29742, 54, 7, None)]

    def test_filter_evidence_and_upgrade_older_checkpoints_without_activating(self):
        model = Player(Driver(precision=True))
        weights = {k: v for k, v in model.state_dict().items() if not k.startswith("half_flip.")}
        model.load_state_dict(_upgrade(weights))
        head = model.half_flip
        good = self.rows[0]
        bad = [dict(good, **change) for change in (dict(success=False), dict(error=3.),
               dict(efficiency=0.), dict(stability=0.), dict(proposals=2), dict(seconds=7.))]
        head.fit(bad, self.skill, self.stage)
        self.assertEqual(int(head.examples), 0)
        head.fit(self.rows[:24], self.skill, self.stage)
        self.assertIsNone(plan_flip(model, good["states"][:1]))
        head.fit(self.rows[24:], self.skill, self.stage)
        initial = good["states"][:1].copy()
        plan = plan_flip(model, initial)
        self.assertIsNotNone(plan)
        # A missed takeoff or an unrelated objective must leave the policy alone.
        changed = initial.copy()
        changed[:, 21] = 1.
        actions = np.zeros((1, 8))
        plan.apply(changed, actions, [0])
        self.assertFalse(actions.any())
        initial[:, TASK] = 0.
        self.assertIsNone(plan_flip(model, initial))

    def test_frozen_controller_drives_out_straight_without_an_instructor(self):
        model = Player(Driver(precision=True))
        model.half_flip.fit(self.rows, self.skill, self.stage)
        frozen = Player(Driver(precision=True)).eval()
        frozen.load_state_dict(model.state_dict())
        starts = [args for level in range(1, 8) for _, args in cases("half_flip", 374+level, 9, level, None)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor during assessment")):
            batch = episodes_batch(starts, Decisions(frozen, starts))
            for args, row in zip(starts[:3], batch[:3]):
                single = episode(*args, controls(frozen))
                np.testing.assert_allclose(single["actions"], row["actions"], atol=1.e-5)
        self.assertEqual(set(np.sign(row["states"][0, 25]) for row in batch), {-1, 1})
        self.assertGreaterEqual(sum(row["success"] and row["error"] <= 2. for row in batch), 62)
        for row in batch:
            if row["success"]:
                self.assertTrue(row["states"][-6:, 35].all())
        for key, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, frozen.state_dict()[key]))

    def test_turning_after_second_contact_no_longer_earns_precision(self):
        args = ("half_flip", 1, 747, .8)
        row = episode(*args)
        self.assertTrue(row["success"])
        self.assertLessEqual(row["error"], 2.)
        commands = row["actions"].copy()
        commands[-5:, 1] = 2.
        replay = iter(commands)
        late = episode(*args, lambda _: next(replay)[None])
        self.assertFalse(late["success"] and late["error"] <= 2.)
