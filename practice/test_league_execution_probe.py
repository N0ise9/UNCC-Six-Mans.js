"""The execution check compares control selection, keeping all other inputs equal."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from league_execution_probe import command, compare
from match_freedom import Direct, INPUTS


class FixedDriver:
    history_shape = (36, 32)

    def trace(self, x, history, *, activity=None):
        out = np.zeros(14, np.float32)
        if activity is not None:
            offsets = np.zeros((8, 5), np.float32)
            offsets[5, 1] = .75  # Only when jumping and sliding without boost.
            activity.update(actor=out[:13], offsets=offsets.ravel(), plan=np.full(48, .25))
        return None, None, out


class ExecutionProbeTest(TestCase):
    def setUp(self):
        self.actor = Direct((), precision=True, design=FixedDriver())
        self.x = np.zeros(INPUTS, np.float32)

    def test_joint_selection_precedes_conditioned_axes(self):
        self.x[-12:-9] = [1., 0., 1.]

        def choose(raw, plan, previous):
            self.assertEqual(raw.shape, (13,))
            np.testing.assert_array_equal(plan, np.full(48, .25))
            return previous > .5

        self.assertEqual(command(self.actor, self.x).steer, 0.)
        alternate = command(self.actor, self.x, selector=choose)
        self.assertEqual((alternate.jump, alternate.boost, alternate.handbrake), (True, False, True))
        self.assertAlmostEqual(alternate.steer, 1.1*np.tanh(.75), places=6)
        with self.assertRaises(ValueError):
            command(self.actor, self.x, selector=lambda *_: np.array([True]))

    def test_training_draws_repeat_for_the_same_seed(self):
        def run():
            rng = np.random.default_rng(5)
            return [command(self.actor, self.x, rng=rng) for _ in range(8)]
        samples = run()
        self.assertEqual(samples, run())
        self.assertGreater(len({a.steer for a in samples}), 1)
        self.assertTrue(any(a.boost for a in samples))

    def test_short_paired_games_keep_both_colors_and_count_edges(self):
        def hold(*_):
            return np.array([True, False, False])
        with patch("league_execution_probe.SECONDS", 1):
            result = compare(self.actor, hold, pairs=1)
            self.assertEqual((result["clips"], result["seconds"]), (2, 2.))
            self.assertEqual(result["lan"]["jumpPressesPerCarMinute"], 0.)
            self.assertAlmostEqual(result["alternative"]["jumpPressesPerCarMinute"], 60.)
            result = compare(self.actor, against=self.actor, pairs=1)
            self.assertEqual(result["against"]["jumpPressesPerCarMinute"], 0.)
