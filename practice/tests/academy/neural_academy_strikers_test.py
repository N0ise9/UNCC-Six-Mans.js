"""Verify learned run-ups on unseen fields under the actual final gates."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, _upgrade, cases, controls
from academy_strikers import FINISHERS, plan_finishes
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained
from neural_features import OBJECTIVES


class StrikerTests(TestCase):
    def test_only_distinct_qualified_primary_practice_adds_timing_evidence(self):
        policy = untrained()
        old = {k: v for k, v in policy.state_dict().items() if not k.startswith(("chip.", "strikers."))}
        policy.load_state_dict(_upgrade(old))
        key = "power_shot"
        skill = curriculum(key)
        demo = Instruction(7, 2., 2).demonstrate((key, 1, 123, .75))
        self.assertEqual(demo["proposals"], 1)
        self.assertTrue(measures(skill, FINAL, [demo])[0]["passed"])
        bad = [dict(demo, **change) for change in (
            dict(success=False), dict(error=2.01), dict(seconds=6.1), dict(stability=.49),
            dict(efficiency=.49), dict(proposals=2))]
        bad.append({k: v for k, v in demo.items() if k != "proposals"})
        missed = demo["states"].copy()
        missed[:, 8] = 0.
        bad.append(dict(demo, states=missed))
        policy.strikers.fit(key, bad, skill, FINAL)
        policy.strikers.fit("flip_shot", [demo], curriculum("flip_shot"), FINAL)
        self.assertEqual(int(policy.strikers.count.sum()), 0)
        policy.strikers.fit(key, [demo]*32, skill, FINAL)
        policy.strikers.fit(key, [demo], skill, FINAL)
        self.assertEqual(int(policy.strikers.count.sum()), 1)
        self.assertIsNone(plan_finishes(policy, demo["states"][:1]))

    def test_fresh_starts_use_frozen_learning_and_release_control_on_contact(self):
        policy = untrained()
        teacher = Instruction(7, 2., 2)
        for key in FINISHERS:
            with self.subTest(lesson=key):
                demos = [teacher.demonstrate(a) for _, a in cases(key, 9008337, 48, 7, None)]
                policy.strikers.fit(key, demos, curriculum(key), FINAL)
                saved = untrained()
                saved.load_state_dict(policy.state_dict())
                before = {k: v.clone() for k, v in saved.strikers.state_dict().items()}
                args = [a for _, a in cases(key, 17232817, 9, 7, None)]
                with patch("academy_episode._Proposal", side_effect=AssertionError("Exam instructor")), \
                     patch("academy_finishing.aim", side_effect=AssertionError("Instructor run-up")):
                    rows = episodes_batch(args, Decisions(saved, args), diagnose=True)
                    serial = episode(*args[0], controls(saved))
                self.assertEqual(measures(curriculum(key), FINAL, rows)[0]["passed"], len(args))
                np.testing.assert_allclose(rows[0]["actions"], serial["actions"], atol=1.e-5)
                for k, value in saved.strikers.state_dict().items():
                    self.assertTrue(torch.equal(value, before[k]))
                first = rows[0]["states"][:1]
                wrong = np.tile(first, (2, 1))
                wrong[0, OBJECTIVES[key][1]] = 0.
                wrong[1, 35] = 0.
                self.assertIsNone(plan_finishes(saved, wrong))
                with patch("academy_strikers.refine", return_value=None):
                    self.assertIsNone(plan_finishes(saved, first))
                run = plan_finishes(saved, first)
                self.assertIsNotNone(run)
                actions = np.full((1, 8), .25, dtype=np.float32)
                contact = first.copy()
                contact[0, 8] = 1.
                run(contact, actions, [0], 3)
                run(first, actions, [0], 4)
                self.assertTrue((actions == .25).all())
