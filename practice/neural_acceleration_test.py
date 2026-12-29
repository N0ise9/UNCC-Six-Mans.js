from dataclasses import replace
from math import dist, hypot
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import neural_acceleration as acceleration
from neural_features import EVENTS, INPUTS, PLAY, V3_WIDTH, V4_WIDTH, V5_WIDTH, WIDTH, commands
from simulation import Simulation


class AccelerationTests(TestCase):
    def test_uncued_history_and_same_clock_gain_in_each_mode(self):
        for kind, size, slot, seed in (("speed_flip", 3, 4, 23), ("speed_flip", 1, 1, 17),
                                       ("speed_flip", 2, 2, 38),
                                       ("wave_dash", 2, 3, 1), ("wave_dash", 3, 4, 3),
                                       ("chain_dash", 1, 0, 3), ("chain_dash", 3, 5, 3)):
            with self.subTest(kind=kind, size=size, slot=slot):
                sim = Simulation(7, size, reference=True)
                x, y = acceleration.try_run(sim, size, slot, Random(seed), kind)
                self.assertEqual(x.shape, (len(y), INPUTS))
                self.assertEqual(y.shape, (len(x), 8))
                self.assertEqual(y.dtype, np.int64)
                self.assertTrue((y >= 0).all())
                self.assertFalse(x[:, V4_WIDTH:V5_WIDTH].any())
                self.assertFalse(x[:, WIDTH + V4_WIDTH:WIDTH + V5_WIDTH].any())
                self.assertGreater(x[0, V3_WIDTH + 12], 0)  # Real lead-in, including before the first label.
                np.testing.assert_array_equal(x[2:, WIDTH:], x[:-2, :WIDTH])
                np.testing.assert_array_equal(x[1:, V3_WIDTH + 5:V3_WIDTH + 8], 2*y[:-1, 5:] - 1)
                trial_seed = Random(seed).getrandbits(60)
                path, position, warm = acceleration._trial(sim, size, slot, trial_seed, kind)
                self.assertEqual([commands(row.tolist()) for row in y], [cmd for _, cmd in path[warm:]])
                presses = np.flatnonzero(y[:, 5])
                self.assertEqual(len(presses), 3 if kind == "chain_dash" else 2)
                self.assertTrue(path[warm + presses[0]][0].me.grounded)
                self.assertTrue(path[-1][0].me.grounded)
                if kind == "speed_flip":
                    # All seven settled observations must precede the touch.
                    # A collision that rights the car cannot complete a lesson.
                    for frame, _ in path[-7:]:
                        self.assertTrue(frame.me.grounded)
                        self.assertGreaterEqual(frame.me.direction * frame.me.vel[1], 1800.)
                        self.assertLessEqual(abs(frame.me.roll), .25)
                        self.assertLessEqual(abs(frame.me.pitch), .22)
                        self.assertFalse(frame.touched)
                self.assertGreater(max(hypot(*f.me.vel) for f, _ in path), 2200)
                self.assertGreater(sim.frame(slot).me.direction * sim.frame(slot).velocity[1], 650)
                plain = acceleration._trial(sim, size, slot, trial_seed, kind, baseline=len(path) - 1)
                self.assertGreaterEqual(dist(plain.me.pos, plain.ball), 235)
                self.assertGreaterEqual((position[1] - plain.me.pos[1]) * plain.me.direction, 90)

    def test_extended_approach_supplies_real_play_history_before_the_first_label(self):
        sim = Simulation(22, 3, reference=True)
        for kind, seed in (("speed_flip", 60), ("wave_dash", 8), ("chain_dash", 8)):
            with self.subTest(kind=kind):
                x, y = acceleration.try_run(sim, 3, 5, Random(seed), kind)
                # Prior movement spans the 1.5–3 second memory bin before
                # either frame in the first training pair.
                for offset in (0, WIDTH):
                    self.assertEqual(x[0, offset + PLAY.start + 3*EVENTS], 1.)
                    self.assertEqual(x[0, offset + V3_WIDTH + 5], -1.)
                self.assertIn(np.flatnonzero(y[:, 5])[0], range(2, 6))

    def test_missing_cancel_or_lift_cannot_supply_a_lesson(self):
        sim = Simulation(7, 3, reference=True)
        propose = acceleration._maneuver

        def without_lift(frame, kind, side, phase):
            command = propose(frame, kind, side, phase)
            return replace(command, pitch=min(0, command.pitch))

        with patch.object(acceleration, "_maneuver", without_lift):
            for kind, seed in (("speed_flip", 23), ("wave_dash", 3)):
                self.assertIsNone(acceleration.try_run(sim, 3, 4, Random(seed), kind))

    def test_reject_a_real_landing_without_a_clear_advantage(self):
        sim = Simulation(7, 1, reference=True)
        seed = Random(6).getrandbits(60)
        path, _, _ = acceleration._trial(sim, 1, 0, seed, "speed_flip")
        plain = acceleration._trial(sim, 1, 0, seed, "speed_flip", baseline=len(path) - 1)
        self.assertLess(dist(plain.me.pos, plain.ball), 235)
        self.assertIsNone(acceleration.try_run(sim, 1, 0, Random(6), "speed_flip"))
