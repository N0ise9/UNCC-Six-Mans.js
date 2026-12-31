"""Ground shooting requires intentional, uncontested hits into the attacking net."""
from dataclasses import replace
from math import ceil, pi
from random import Random
from unittest import TestCase

from arena import Car, Controls, Frame
from neural_trials import CoreAttempt, ground_flight, reset_skill, skill_success
from neural_variation import vary
from simulation import Simulation


def shot(team, *, x=0., y=0., z=93.15, vx=0., vy=2000., vz=0., spin=None):
    d = 1 - 2*team
    car = Car(3, team, (x, d*(y-150), 17), (0, d*1200, 0), d*pi/2, 40)
    return Frame(.6, car, (), (x, d*y, z), (vx, d*vy, vz), touched=True, spin=spin)


def aim(end, *, steering=.04, drive=1., change=.006):
    car = replace(end.me, yaw=end.me.yaw-change)
    start = replace(end, me=car, touched=False, time=0., velocity=(0., 0., 0.))
    trial = CoreAttempt("ground", start, record_shot=True)
    trial.step(replace(start, time=.3, me=end.me), Controls(drive, steer=steering))
    return trial


class GroundFlightTests(TestCase):
    def test_follow_ball_to_full_native_score_even_after_a_floor_bounce(self):
        for team in (0, 1):
            end = shot(team, vz=200.)
            trial = aim(end)
            self.assertTrue(trial.step(end, Controls(1.)))
            flight = trial.flight
            self.assertTrue(flight.scored and flight.direct)
            self.assertEqual(flight.reason, "")
            self.assertEqual(flight.crossing[1], 5120*end.me.direction)
            self.assertGreater(flight.path[-1][1]*end.me.direction, 5211.)
            self.assertGreater(max(p[2] for p in flight.path), end.ball[2]+15)
            self.assertEqual(len(flight.path), ceil(15*flight.seconds))
            self.assertEqual(ground_flight(end), replace(flight, path=()))

    def test_rolling_spin_can_turn_a_linear_miss_into_a_goal_and_vice_versa(self):
        for team in (0, 1):
            for vx, spin, expected in ((-340, 6, True), (-260, -6, False)):
                end = shot(team, vx=vx, vy=1800, spin=(0., spin, 0.))
                trial = aim(end)
                self.assertNotEqual(skill_success("ground", trial.start, end, True), expected)
                self.assertEqual(trial.step(end, Controls(1.)), expected)
                self.assertEqual(trial.flight.direct, expected)

    def test_deflection_into_the_net_is_not_a_direct_finish(self):
        for team in (0, 1):
            for end, surface in ((shot(team, x=810, y=4900, vy=2500), "post"),
                                 (shot(team, y=4900, z=570, vy=2500), "crossbar")):
                flight = ground_flight(end, record=True)
                self.assertTrue(flight.scored)
                self.assertFalse(flight.direct)
                self.assertIn(surface, flight.reason)
                self.assertTrue(1 <= len(flight.path) <= 90)

    def test_high_wide_backward_and_slow_attempts_show_the_miss(self):
        for team in (0, 1):
            for params, why in ((dict(vz=1700), "high"), (dict(vx=480), "wide"),
                                (dict(vy=-1400), "away"), (dict(vy=701), "6 seconds")):
                end = shot(team, **params)
                trial = aim(end)
                self.assertFalse(trial.step(end, Controls(1.)))
                self.assertIn(why, trial.flight.reason)
                self.assertTrue(1 <= len(trial.flight.path) <= 90)
                self.assertFalse(trial.step(shot(team), Controls(1.)))

    def test_a_lucky_score_does_not_supply_missing_ground_controls(self):
        end = shot(0)
        for options in (dict(change=0.), dict(steering=0.), dict(drive=0.)):
            trial = aim(end, **options)
            self.assertFalse(trial.step(end, Controls(1.)))
            self.assertTrue(trial.flight.direct)
            self.assertIn("coasted" if "drive" in options else "steering", trial.shot_failure)
        trial = aim(end)
        self.assertFalse(trial.step(end, Controls(1., jump=True)))
        self.assertTrue(trial.flight.direct)
        self.assertIn("jumped", trial.shot_failure)
        for joint in (True, False):
            trial = aim(end)
            self.assertFalse(trial.step(replace(end, touched=joint), Controls(1.), other_touch=True))
            self.assertIsNone(trial.flight)
            self.assertFalse(trial.step(end, Controls(1.)))

    def test_blind_steering_patterns_that_happen_to_score_fail(self):
        sim = Simulation(1246, 1)
        for seed, steer in ((22, None), (23, None), (17, .1), (1, .3)):
            slot = seed % 2
            reset_skill(sim, 1, slot, "ground", Random(seed), seed%23/22)
            vary(sim, slot, "ground", Random(seed ^ 392081))
            trial = CoreAttempt("ground", sim.frame(slot))
            for i in range(75):
                actions = [Controls(), Controls()]
                actions[slot] = Controls(1., steer=steer if steer else (-1 if i%2 == 0 else 1), boost=True)
                sim.step_neural(*actions)
                trial.observe(sim, slot, actions[slot])
                if trial.closed:
                    break
            self.assertTrue(trial.flight.direct)
            self.assertFalse(trial.adjusted or trial.success)
