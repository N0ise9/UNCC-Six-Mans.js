"""Paired RocketSim starts must establish a useful reason to leave the floor."""
from collections import Counter
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Controls
from neural_air_lessons import AirLessons, Flight, _trial, _verify
from neural_features import INPUTS, V3_WIDTH, V4_WIDTH, V5_WIDTH, WIDTH
from simulation import Simulation


class AirLessonTests(TestCase):
    def test_clean_challenge_beats_the_rival_only_when_leaving_the_floor(self):
        for size, slot, seed in ((1, 0, 10), (2, 3, 7), (3, 4, 32), (3, 5, 37)):
            with self.subTest(size=size, slot=slot):
                sim = Simulation(109, size, reference=True)
                high, ground = [], []
                step = sim.step_neural

                def record(*controls):
                    before = sim.frame(slot)
                    goal = step(*controls)
                    touches = [i for i, f in enumerate(sim._frames) if f.touched]
                    active.append((before, controls, sim.frame(slot), touches))
                    return goal

                with patch.object(sim, "step_neural", side_effect=record):
                    active = high
                    tick, _, _ = _trial(sim, size, slot, seed)
                    active = ground
                    lost = _trial(sim, size, slot, seed, ground=True)
                self.assertTrue(2 <= lost-tick <= 17)
                self.assertEqual([hits for _, _, _, hits in ground if hits], [ground[-1][-1]])
                self.assertEqual(len(ground[-1][-1]), 1)
                self.assertNotEqual(ground[-1][-1][0] % 2, slot % 2)
                self.assertFalse(any(c[slot].jump for _, c, _, _ in ground))
                self.assertGreaterEqual(len(high)-tick, 9)
                self.assertFalse(any(h for _, _, _, h in high[:tick]))
                before, _, after, hits = high[tick]
                self.assertEqual(hits, [slot])
                self.assertGreater(after.me.pos[2], 250)
                self.assertFalse(after.me.grounded)
                self.assertGreater((after.velocity[1]-before.velocity[1])*after.me.direction, 300)
                self.assertGreater((high[-1][2].ball[1]-after.ball[1])*after.me.direction, 305)
                for index in range(5):
                    # Native car IDs change on an independent reset.
                    a, b = high[index], ground[index]
                    self.assertEqual(a[0].ball, b[0].ball)
                    self.assertEqual(a[1], b[1])
                    self.assertEqual(a[0].me.pos, b[0].me.pos)
                    self.assertEqual([c.pos for c in a[0].others], [c.pos for c in b[0].others])

    def test_no_acceptance_for_parking_a_failed_launch_or_an_unproven_ground_loss(self):
        sim = Simulation(200, 3, reference=True)
        winner = _trial(sim, 3, 4, 32)
        self.assertIsNotNone(winner)
        with patch.object(Flight, "action", return_value=Controls()):
            self.assertIsNone(_verify(sim, 3, 4, 32))
        with patch("neural_air_lessons.read", return_value=None):
            self.assertIsNone(_verify(sim, 3, 4, 32))
        for failed in (None, winner[0]-1, winner[0]+1, winner[0]+18):
            with patch("neural_air_lessons._trial", side_effect=[winner, failed]):
                self.assertIsNone(_verify(sim, 3, 4, 32))

    def test_launch_release_and_flight_preserve_controls_and_uncued_history(self):
        sim = Simulation(300, 3, reference=True)
        for slot, seed in ((4, 32), (5, 37)):
            x, y = _verify(sim, 3, slot, seed)
            self.assertEqual((x.dtype, y.dtype), (np.float32, np.int64))
            self.assertTrue(np.isfinite(x).all())
            self.assertTrue((x[:, 4:6] == 1).all())
            np.testing.assert_array_equal(x[2:, WIDTH:], x[:-2, :WIDTH])
            for offset in (0, WIDTH):
                self.assertFalse(x[:, offset+V4_WIDTH:offset+V5_WIDTH].any())
                self.assertTrue(x[:, offset+V3_WIDTH+8].all())
            self.assertEqual(y[:7, 5].tolist(), [0, 0, 1, 1, 1, 0, 1])
            np.testing.assert_array_equal(x[1:, V3_WIDTH+5], y[:-1, 5]*2-1)
            self.assertTrue((x[:3, 35] == 1).all())
            self.assertTrue((x[3:, 35] == 0).all())
            self.assertTrue((y[3:, [1, 7]] == -1).all())
            self.assertTrue((y[:2, 2:5] == -1).all())
            if seed == 32:
                self.assertEqual(x[2, 34], 0.)
                self.assertTrue((y[:, 6] == -1).all())
            else:
                self.assertGreater(x[2, 34], .2)
                self.assertTrue((y[:, 6] == 1).any())

    def test_pad_shortfall_balance_launch_and_flight_and_never_duplicate_a_frame(self):
        agent, counts, rng = AirLessons(), Counter(), Random(123)
        self.assertIsNone(agent.sample(16, rng))
        for _ in range(120):
            agent.practice(rng, counts)
            if len(agent.paths) >= 9 and counts["air_momentum"]:
                break
        self.assertGreater(counts["air_momentum"], 0)
        self.assertGreater(counts["air_verified"], counts["air_momentum"])
        self.assertEqual(counts["air_verified"], len(agent.paths))
        self.assertEqual(sum(counts[f"air_{n}_verified"] for n in range(1, 4)), counts["air_verified"])
        n = counts["air_frames"]
        x, y = agent.sample(n+31, rng)
        self.assertEqual(x.shape, (n+31, INPUTS))
        valid = (y >= 0).any(1)
        self.assertEqual(valid.sum(), n)
        self.assertFalse(x[~valid].any())
        self.assertEqual(len(np.unique(x[valid], axis=0)), n)
        x, y = agent.sample(32, rng)
        self.assertEqual(((x[:, 35] == 1) & (y[:, 5] == 1)).sum(), 8)
        self.assertEqual(((x[:, 35] == 1) & (y[:, 5] == 0)).sum(), 8)
        self.assertEqual((x[:, 35] == 0).sum(), 16)
