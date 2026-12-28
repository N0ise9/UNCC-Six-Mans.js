"""CPU-only policy weighting checks using synthetic rollout rows."""
import unittest

import numpy as np
import torch

from match_learn import _pressure_mask, actor_targets, network, update
from match_policy import WIDTH, N


class PressureWeights(unittest.TestCase):
    def test_goal_and_normalization_only_use_trainable_decisions(self):
        # 24 pressure decisions (including one motor-only) and 264 ordinary.
        # The first and last commands are forced, with extreme outcomes.
        pressure = torch.arange(290) < 25
        bias = torch.zeros(290, 2)
        bias[[0, 1, -1], 1] = -1000.
        motor = torch.zeros(290, 1)
        motor[1] = 1.
        adv = torch.linspace(-2., 4., 290)
        adv[[0, -1]] = 500.
        for native, target in ((True, .20), (False, .13)):
            with self.subTest(native=native):
                norm, w = actor_targets(adv, bias, motor, pressure=pressure, full_speed=native)
                self.assertAlmostEqual(w[pressure].sum().item(), target, places=6)
                self.assertAlmostEqual(w.sum().item(), 1., places=6)
                self.assertEqual(w[[0, -1]].sum().item(), 0.)
                self.assertEqual(w[1], w[2])
                self.assertAlmostEqual((w*norm).sum().item(), 0., places=6)
                self.assertAlmostEqual((w*norm.square()).sum().item(), 1., places=6)

    def test_caps_tiny_batches_and_absent_or_majority_pressure(self):
        bias = torch.zeros(600, 2)
        adv = torch.arange(600, dtype=torch.float32)
        basic = actor_targets(adv, bias)
        for count in (0, 23, 190, 600):
            result = actor_targets(adv, bias, pressure=adv < count, full_speed=True)
            for actual, expected in zip(result, basic):
                self.assertTrue(torch.equal(actual, expected))
        _, weight = actor_targets(adv, bias, pressure=adv < 24, full_speed=True)
        self.assertAlmostEqual((weight[0]/weight[-1]).item(), 4.)
        self.assertLess(weight[:24].sum().item(), .2)
        bias[:, 1] = -1000.
        norm, weight = actor_targets(adv, bias, pressure=adv < 24, full_speed=True)
        self.assertEqual(weight.sum().item(), 0.)
        self.assertTrue(torch.isfinite(norm).all())

    def test_membership_uses_exact_seats_across_variable_length_paths(self):
        a, b, c, d = [0], [0, 0], [0], [1, 0, 0]
        np.testing.assert_array_equal(_pressure_mask([a, b, c, d], [d, a]),
                                      [True, False, False, False, True, True, True])
        for paths, seats in (([a, b], [c]), ([a, a], [a]), ([a, b], [a, a])):
            with self.assertRaises(ValueError):
                _pressure_mask(paths, seats)

    def test_optimizer_reports_actual_share_and_keeps_same_value_targets(self):
        model = network()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.)
        state = np.zeros(WIDTH, np.float32)
        bias = np.zeros(N, np.float32)
        bias[2:] = -1000.
        forced = bias.copy()
        forced[1] = -1000.
        row = [state, bias, 0, -np.log(2.), 0., .01, 1]
        paths = [[row]*240, [row]*13, [row]*24, [row]*11 + [[state, forced, *row[2:]]]]
        baseline = update(model, optimizer, paths, [], epochs=1)
        self.assertEqual(baseline["pressureDecisions"], 0)
        self.assertEqual(baseline["pressureShare"], 0.)
        self.assertFalse(baseline["pressureNative"])
        for native, target in ((True, .20), (False, .13)):
            stats = update(model, optimizer, paths, [], epochs=1,
                           pressure_paths=[paths[1], paths[3]], full_speed=native)
            self.assertEqual(stats["pressureDecisions"], 24)
            self.assertEqual(stats["pressureShare"], target)
            self.assertEqual(stats["pressureNative"], native)
            self.assertEqual(stats["valueLoss"], baseline["valueLoss"])
            self.assertEqual(stats["examples"], 289)
