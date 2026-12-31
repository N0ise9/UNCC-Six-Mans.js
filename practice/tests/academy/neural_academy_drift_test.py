"""Two-wheel drift timing transfers only after verified practice."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_drift_aim import KEY, plan_drift
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, _upgrade
from academy_pinch_aim import _frame
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class DriftTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skill = curriculum(KEY)
        guide = Instruction(7, 2., 3)
        cls.demos = [guide.demonstrate(a) for _, a in starts(KEY, 7, 2026122771, 36)]

    def test_missing_calibration_rejects_invalid_controls_and_duplicate_examples(self):
        student = untrained()
        legacy = {k: v for k, v in student.state_dict().items() if not k.startswith("drift_aim.")}
        student.load_state_dict(_upgrade(legacy))
        demo = next(d for d in self.demos if d["success"] and d["error"] < 2.)
        held = np.broadcast_to(demo["actions"][0], demo["actions"].shape)
        bad = [dict(demo, success=False), dict(demo, error=2.01), dict(demo, actions=held),
               dict(demo, proposals=4), dict(demo, efficiency=.2)]
        student.drift_aim.fit(KEY, bad, self.skill, FINAL)
        self.assertEqual(int(student.drift_aim.examples[0]), 0)
        student.drift_aim.fit(KEY, [demo]*40, self.skill, FINAL)
        self.assertEqual(int(student.drift_aim.examples[0]), 1)
        self.assertIsNone(plan_drift(student, demo["states"][:1]))

    def test_frozen_profiles_recover_on_both_sides_without_the_instructor(self):
        student = untrained()
        student.drift_aim.fit(KEY, self.demos, self.skill, FINAL)
        self.assertGreaterEqual(int(student.drift_aim.examples[0]), 24)
        frozen = untrained()
        frozen.load_state_dict(student.state_dict())
        args = [a for level in (1, 4, 7) for _, a in starts(KEY, level, 2026122773, 18)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Teacher in exam")), \
             patch("neural_freestyle.demonstration", side_effect=AssertionError("Teacher in exam")):
            rows = episodes_batch(args, Decisions(frozen, args))
        self.assertEqual(measures(self.skill, FINAL, rows)[0]["passed"], len(args))
        checked = set()
        trims = set()
        for case, row in zip(args, rows):
            lean = np.sign(_frame(row["states"][0]).me.roll)
            actions = row["actions"].copy()
            slide = lean*(actions[:, 1]-1.)
            self.assertTrue((slide[:6] < -.1).all())
            self.assertTrue((slide[6:] > .1).all())
            trims.add(round(float(slide[6]), 3))
            if lean in checked:
                continue
            checked.add(lean)
            actions[6:, 1] = 1.
            stream = iter(actions)
            idle = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
            missed = episode(*case, act=lambda _: next(stream, idle)[None])
            self.assertFalse(missed["success"])
        self.assertEqual(checked, {-1, 1})
        self.assertGreater(len(trims), 1)
        for name, value in frozen.drift_aim.state_dict().items():
            self.assertTrue(torch.equal(value, student.drift_aim.state_dict()[name]))