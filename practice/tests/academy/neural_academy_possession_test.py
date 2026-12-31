"""Prove rolling-ball control transfers without an instructor or a shared contact clock."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import _upgrade, controls
from academy_possession import POSSESSION, plan_possession
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained
from neural_features import OBJECTIVES
from neural_ground import PACE_HOLD


class PossessionTests(TestCase):
    def test_only_valid_primary_approaches_supply_calibration(self):
        policy = untrained()
        old = {k: v for k, v in policy.state_dict().items() if not k.startswith("possession.")}
        policy.load_state_dict(_upgrade(old))
        for k in POSSESSION:
            demo = episode(k, 1, 22, .3)
            self.assertTrue(demo["success"])
            bad = [dict(demo, **edit) for edit in (
                dict(success=False), dict(error=2.01), dict(seconds=7.), dict(efficiency=.49),
                dict(stability=.49), dict(proposals=2))]
            policy.possession.fit(k, bad, curriculum(k), FINAL)
            self.assertIsNone(plan_possession(policy, demo["states"][:1]))
        self.assertFalse(policy.possession.examples.any())

    def test_batch_and_single_controls_learn_from_practice_and_follow_actual_touches(self):
        policy = untrained()
        args = []
        for key in POSSESSION:
            demos = [episode(key, 1, i, i/36) for i in range(36)]
            policy.possession.fit(key, demos, curriculum(key), FINAL)
            self.assertGreaterEqual(int(policy.possession.examples[POSSESSION.index(key)]), 24)
            args.extend((key, n, 601+n, diff) for n, diff in ((1, .05), (3, .96), (2, .5)))
        saved = untrained()
        saved.load_state_dict(policy.state_dict())
        with patch("academy_episode._Proposal", side_effect=AssertionError("No teacher in assessment")):
            rows = episodes_batch(args, Decisions(saved, args))
            for case, row in zip(args, rows):
                key = case[0]
                with self.subTest(case=case):
                    self.assertEqual(measures(curriculum(key), FINAL, [row])[0]["passed"], 1)
                    single = episode(*case, controls(saved))
                    np.testing.assert_allclose(row["actions"], single["actions"], atol=1.e-5)
                    touch = np.flatnonzero(row["states"][:, 8])[0]
                    if key == "pacing":
                        self.assertTrue(np.any(row["actions"][:touch, 0] < 1.))
                        self.assertGreaterEqual((len(row["actions"])-touch)/15., PACE_HOLD)
                    self.assertGreaterEqual((row["actions"][touch:, 0] > 1.1).sum(), 2)
        x = rows[0]["states"][:1].copy()
        x[:, OBJECTIVES["pacing"][1]] = 0
        self.assertIsNone(plan_possession(saved, x))

    def test_hard_first_touch_is_an_observed_failure(self):
        def race(states, indices):
            return np.tile([2, 1, 1, 1, 1, 0, 1, 0], (len(states), 1))
        trial, = episodes_batch([("pacing", 1, 19, .01)], race, diagnose=True)
        self.assertFalse(trial["success"])
        check, = [mark for label, mark in trial["checks"].items() if "horizontal speed mismatch" in label]
        self.assertEqual(check, (1, "First touch was too hard"))

    def test_a_good_approach_does_not_excuse_fixed_throttle_after_a_speed_mismatch(self):
        for seed in (4, 8, 19):
            args = ("pacing", 1, seed, .15)
            verified = episode(*args)
            self.assertTrue(verified["success"])
            for pedal in (.105, 1.):
                actions = iter(verified["actions"])
                touched = False
                def follow(x):
                    nonlocal touched
                    touched |= bool(x[0, 8])
                    if not touched:
                        return next(actions)[None]
                    return np.array([[1.+pedal, 1., 1., 1., 1., 0., 0., 0.]])
                self.assertFalse(episode(*args, follow)["success"])
