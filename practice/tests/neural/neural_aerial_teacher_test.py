"""Offline air-race proposals must actually reach and move the ball."""
from dataclasses import replace
from math import atan2, dist
from unittest import TestCase

import RocketSim as rs

from arena import Car, Controls, Frame
from neural_aerial_teacher import plan
from neural_features import CHANNELS, commands, labels
from neural_trials import _car
from simulation import Simulation


class AerialTeacherTests(TestCase):
    def test_no_launch_from_bad_starts(self):
        car = Car(1, 0, (0, 0, 17), (900, 0, 0), 0., 80)
        frame = Frame(0., car, (), (1500, 0, 690), (0, 0, 180))
        self.assertIsNotNone(plan(frame))
        for bad in (replace(car, grounded=False), replace(car, demolished=True),
                    replace(car, boost=5), replace(car, vel=(-900, 0, 0))):
            self.assertIsNone(plan(replace(frame, me=bad)))
        for ball in ((1500, 0, 93), (4400, 0, 600), (500, 0, 1700)):
            self.assertIsNone(plan(replace(frame, ball=ball)))

    def test_varied_boosted_touches_and_failed_shortcuts(self):
        sim = Simulation(25)
        launches, pitches = set(), set()
        for gap, speed, z, vx, vy, vz, turn in (
                (1450, 740, 640, -200, 140, 250, .20),
                (1300, 800, 600, 240, -220, 100, -.18),
                (1240, 840, 690, -210, 130, -65, -.20),
                (2050, 1350, 730, -400, -120, 160, .24),
                (1600, 600, 820, 0, 0, 320, 0),
                (1500, 900, 690, 0, 0, 180, 0)):
            for slot, d in enumerate((1, -1)):
                for route in ("fly", "reconsider", "stay_low", "hold_jump", "no_boost"):
                    with self.subTest(gap=gap, slot=slot, route=route):
                        sim.fresh_cars()
                        sim._begin(False)
                        sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, d * gap, z),
                                                               vel=rs.Vec(d * vx, d * vy, vz)))
                        yaw = atan2(d * (gap + vy), d * vx) + turn
                        sim._cars[slot].set_state(_car(0, 0, 17, yaw, speed, 80))
                        sim._cars[1-slot].set_state(_car(2900, 4100, 17, 0, 0, 0))
                        sim._observe()
                        after = sim.frame(slot)
                        flight = plan(after)
                        self.assertIsNotNone(flight)
                        launches.add(flight.launch)
                        pitches.add(flight.pitch_ticks)
                        start = 0
                        for tick in range(round(15 * flight.eta) + 3):
                            before = after
                            if route == "reconsider" and before.me.grounded:
                                flight = plan(before)
                                self.assertIsNotNone(flight)
                                start = tick
                            control = flight.action(before, tick - start)
                            self.assertEqual(commands(labels({k: getattr(control, k) for k in CHANNELS})), control)
                            if route == "stay_low":
                                control = replace(control, jump=False)
                            elif route == "hold_jump":
                                control = Controls(throttle=1., jump=True, boost=True)
                            elif route == "no_boost":
                                control = replace(control, boost=False)
                            actions = [Controls(), Controls()]
                            actions[slot] = control
                            sim.step_neural(*actions)
                            after = sim.frame(slot)
                            if after.touched:
                                break
                        self.assertEqual(after.touched, route in ("fly", "reconsider"))
                        if after.touched:
                            self.assertLess(abs(after.time - start/15 - flight.eta), .14)
                            self.assertGreater(after.me.pos[2], 280)
                            self.assertGreater(dist(before.velocity, after.velocity), 900)
                            self.assertGreater(d * after.velocity[1], 1000)
        self.assertGreaterEqual(len(launches), 3)
        self.assertGreaterEqual(len(pitches), 3)
