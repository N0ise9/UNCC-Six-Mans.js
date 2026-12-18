"""Directional decisions from current observations only, before anyone hits the ball."""
from dataclasses import replace
from math import pi
from random import Random
from unittest import TestCase

import numpy as np

from arena import Car, Frame
from neural_contested import attack
from neural_features import WIDTH, V3_WIDTH, observe
from neural_intercept import intercepts
from neural_play import _lane
from neural_pressure import plan, protection, read_play
from simulation import Simulation


class PressureTests(TestCase):
    def test_crossing_turning_away_and_demolished(self):
        me = Car(0, 0, (0, -165, 17), (0, 950, 0), pi/2, 40)
        for side in (-1, 1):
            rival = Car(1, 1, (900*side, 700, 17), (-1200*side, 0, 0), pi if side > 0 else 0, 40)
            frame = Frame(0, me, (rival,), (0, 0, 93), (0, 900, 0))
            route = plan(frame)
            self.assertTrue(route.safe)
            self.assertEqual(route.rival, rival.id)
            self.assertEqual(route.steer, -side)
            self.assertGreater(route.gain, .1)
            away = replace(rival, vel=(1200*side, 0, 0), yaw=rival.yaw + pi)
            self.assertIsNone(plan(replace(frame, others=(away,))))
            self.assertIsNone(plan(replace(frame, others=(replace(rival, demolished=True),))))
            self.assertIsNone(plan(replace(frame, ball=(0, 0, 720))))
            self.assertIsNone(plan(replace(frame, kickoff=True)))
            # The opposite cut now has another challenger at the same time.
            second = replace(rival, id=3, pos=(-900*side, 700, 17), vel=away.vel, yaw=away.yaw)
            both = plan(replace(frame, others=(rival, second)))
            self.assertLess(both.gain, route.gain)

    def test_incoming_shot_before_the_touch_and_teammate_beating_the_attack(self):
        for d in (-1, 1):
            team = int(d < 0)
            me = Car(0, team, (0, -3860*d, 17), (0, 460*d, 0), d*pi/2, 40)
            rival = Car(1, 1-team, (0, -800*d, 17), (0, -1200*d, 0), -d*pi/2, 50)
            frame = Frame(0, me, (rival,), (0, -2000*d, 93), (0, 0, 0))
            read = read_play(frame)
            self.assertEqual(read.first, rival.id)
            self.assertLess(read.time, 1.)
            self.assertLess(read.margin, -.16)
            self.assertGreater(read.danger, .25)
            self.assertEqual(len(read.paths), 3)
            self.assertLess(read.paths[0][1] * d, -800)
            self.assertLess(read.paths[1][0] * read.paths[2][0], 0.)
            self.assertGreater(_lane(frame, "first")[1] * d, _lane(frame, "last")[1] * d)
            away = replace(rival, yaw=d*pi/2, vel=(0, 1200*d, 0))
            self.assertIsNone(_lane(replace(frame, others=(away,)), "first"))
            mate = replace(me, id=2, pos=(0, -2250*d, 17), vel=(0, 970*d, 0))
            supported = replace(frame, others=(rival, mate))
            self.assertEqual(read_play(supported).first, mate.id)
            self.assertIsNone(protection(supported, "last"))
            self.assertEqual(observe(supported).shape, (WIDTH,))
            self.assertGreater(observe(supported)[V3_WIDTH - 6], .1)

    def test_contested_estimate_does_not_teach_the_first_player_to_back_off(self):
        me = Car(1, 0, (0, -1200, 17), (0, 1200, 0), pi/2, 50)
        other = Car(2, 1, (0, 1200, 17), (0, -1200, 0), -pi/2, 50)
        frame = Frame(0, me, (other,), (0, 0, 93), (0, 0, 0))
        self.assertIsNone(read_play(frame).first)
        self.assertEqual(read_play(frame).margin, 0.)
        self.assertIsNone(protection(frame, "first"))
        self.assertEqual(len(intercepts(frame)), 2)

    def test_attack_curriculum_has_variety_and_finite_early_warnings(self):
        rng = Random(888)
        for size in (1, 2, 3):
            sim = Simulation(234, size)
            threats = 0
            for i in range(48):
                attack(sim, size, i % 2, rng)
                frame = sim.neural_frame(i % 2)
                self.assertTrue(np.isfinite(observe(frame)).all())
                threats += int(read_play(frame).danger > 0.)
            self.assertGreater(threats, 10)
            self.assertLess(threats, 48)
