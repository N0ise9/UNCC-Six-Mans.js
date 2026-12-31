"""Recovery observes native wheel contacts without changing the decision clock."""
from dataclasses import replace
from math import hypot
from random import Random
from unittest import TestCase

import RocketSim as rs

from arena import Controls
from controller import _recover
from neural_trials import CoreAttempt, reset_skill
from simulation import Simulation


class RecoveryTests(TestCase):
    def drive(self, seed, *, clear_ball):
        legacy, native = Simulation(55), Simulation(55)
        for sim in (legacy, native):
            reset_skill(sim, 1, 0, "recovery", Random(seed), .15)
            if clear_ball:
                sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(3555, 3000, 92)))
                sim._observe()
        old = CoreAttempt("recovery", legacy.frame(0))
        trial = CoreAttempt("recovery", native.frame(0))
        impacts = []
        for _ in range(45):
            car = legacy.frame(0).me
            command = _recover(car)
            if clear_ball and car.pos[2] < 215:
                # A slight pitch offset lets two wheels compress before
                # the other two while Norm remains stable in free flight.
                command = replace(command, pitch=.5)
            legacy.step_neural(command, Controls())
            native.step_neural(command, Controls(), recovery=trial)
            self.assertEqual(legacy._frames, native._frames)
            old.observe(legacy, 0, command)
            trial.observe(native, 0, command)
            frame = native.frame(0)
            wheels = sum(native._cars[0].get_state().wheels_with_contact)
            if wheels and not frame.me.grounded:
                impacts.append((frame, wheels, trial.stable))
            if trial.closed:
                break
        return old, trial, impacts

    def test_suspension_impulse_is_not_airborne_spin(self):
        old, trial, impacts = self.drive(137, clear_ball=True)
        self.assertTrue(any(wheels == 2 and stable and hypot(*f.me.angular[:2]) > 3.
                            for f, wheels, stable in impacts))
        self.assertFalse(old.success)
        self.assertTrue(trial.success)
        self.assertFalse(trial.contacted_ball)
        self.assertGreaterEqual(trial.before.time - trial.start.time - trial.landing, .13)

    def test_brushing_the_ball_does_not_freeze_stability_above_the_floor(self):
        _, trial, impacts = self.drive(111, clear_ball=False)
        self.assertTrue(any(f.touched and f.me.pos[2] > 95 and not stable for f, _, stable in impacts))
        self.assertTrue(trial.contacted_ball)
        self.assertFalse(trial.stable)
        self.assertFalse(trial.success)

    def test_last_free_flight_tick_can_revoke_a_stable_decision(self):
        sim = Simulation(55)
        reset_skill(sim, 1, 0, "recovery", Random(137), .15)
        start = sim.frame(0)
        car = replace(start.me, pitch=0., roll=0., angular=(0., 0., 0.))
        for unstable, command in (
            (replace(car, pitch=.5), Controls()),
            (replace(car, angular=(3.1, 0., 0.)), Controls()),
            (replace(car, angular=(0., 0., 3.7)), Controls()),
            (replace(car, yaw=0., angular=(1., 0., 0.)), Controls(roll=-.5)),
        ):
            trial = CoreAttempt("recovery", start)
            trial.step(replace(start, me=car, time=1/15), Controls())
            self.assertTrue(trial.stable)
            trial.recovery_tick(unstable, command, False)
            trial.recovery_tick(replace(car, pos=(0., 0., 21.)), Controls(), True)
            self.assertFalse(trial.stable)

    def test_partial_wheel_impact_cannot_supply_an_active_correction(self):
        sim = Simulation(55)
        reset_skill(sim, 1, 0, "recovery", Random(137), .15)
        start = sim.frame(0)
        impact = replace(start.me, pos=(0., 0., 23.), pitch=0., roll=0., angular=(0., 0., 0.))
        trial = CoreAttempt("recovery", start)
        trial.recovery_tick(impact, Controls(roll=1.), True)
        trial.step(replace(start, me=impact, time=1/15), Controls(roll=1.))
        self.assertFalse(trial.adjusted)
        self.assertEqual(trial.righted, 0.)

    def test_hidden_roof_impact_and_broken_hold_fail_even_if_the_last_frame_is_level(self):
        sim = Simulation(55)
        reset_skill(sim, 1, 0, "recovery", Random(137), .15)
        start = sim.frame(0)
        landed = replace(start.me, pos=(0., 0., 17.), pitch=0., roll=0., grounded=True)
        for failure in ("roof", "bounce"):
            trial = CoreAttempt("recovery", start)
            if failure == "bounce":
                trial.recovery_tick(landed, Controls(), True)
                trial.recovery_tick(replace(landed, grounded=False), Controls(), False)
            else:
                trial.recovery_tick(replace(start.me, pos=(0., 0., 60.)), Controls(), False)
            trial.recovery_tick(landed, Controls(), True)
            trial.step(replace(start, me=landed, time=1/15, touched=True), Controls())
            self.assertEqual(trial.recovery_failure, failure)
            self.assertTrue(trial.closed)
            self.assertTrue(trial.contacted_ball)
            self.assertFalse(trial.success)
