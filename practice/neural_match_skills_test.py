"""Read-only motor parity, transfer, retention and role continuity tests."""
from dataclasses import astuple, replace
import json
from math import pi
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import match_skills as skills
from arena import Car, Controls, Frame


def frame():
    car = Car(0, 0, (0., -1300., 17.), (0., 500., 0.), pi/2, 75.)
    return Frame(0., car, (), (0., 0., 93.), (0., 0., 0.), flip_available=True)


class Motors(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.status = dict(phase="mastered", generation=84,
                           suite=dict(completed=skills.ORDER, active=skills.ORDER[-1], finished=True))
        (self.root/"status.json").write_text(json.dumps(self.status))
        self.weights = np.zeros(1, dtype=skills._LAYOUT)
        self.weights["prior"][0, :5, 1] = 10.
        self.weights["landing.gains"][0, 2, 0] = -.5
        self.slot = skills.Skills(self.root)
        mock = patch.object(skills, "_certificate", return_value=self.weights[0])
        self.addCleanup(mock.stop)
        mock.start()

    def test_support_car_keeps_driving_through_boost_pad(self):
        f = frame()
        for key in ("boost", "small_pads"):
            first = self.slot.act(f, key, support=True, routing=True, destination=(0., -1000., 0.))
            self.assertGreater(first.throttle, .5)
            self.assertEqual(self.slot.refine(f).throttle, first.throttle)

    def test_incomplete_catalogue_blocks_activation(self):
        for key, value in (("finished", False), ("completed", skills.ORDER[1:])):
            bad = dict(self.status, suite=dict(self.status["suite"], **{key: value}))
            (self.root/"status.json").write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                skills.Skills.validate(self.root, self.root/"export")
            self.assertFalse((self.root/"export").exists())

    def test_mixed_runs_and_stale_weights_cannot_activate(self):
        export = self.root/"export"
        self.status["suite"].update(completed=("driving", "car_control"), active="car_control")
        (self.root/"status.json").write_text(json.dumps(self.status))
        sample = np.zeros(2, dtype=skills._LAYOUT)
        sample["key"] = (b"driving", b"car_control")
        sample["run"] = (3, 4)
        sample["generation"] = (65, 84)
        try:
            with patch.object(skills, "ORDER", ("driving", "car_control")), \
                    patch.object(skills, "_certificate", side_effect=lambda _, k: sample[int(k != "driving")]):
                with self.assertRaises(ValueError):
                    skills.Skills.validate(self.root, export)
                self.assertFalse(export.exists())
                sample["run"] = 3
                self.assertEqual(skills.Skills.validate(self.root, export)["count"], 2)
                rows = skills._catalogue(self.root, export, 84)
                self.assertFalse(rows.flags.writeable)
                del rows
                sample["steering.weights"][1, 0] = 5
                with self.assertRaisesRegex(ValueError, "does not match"):
                    skills.Skills.validate(self.root, export)
        finally:
            skills._catalogue.cache_clear()
            skills._mapped.cache_clear()

    def test_all_skills_accept_unlabelled_frames(self):
        for i, key in enumerate(self.slot.keys):
            source = replace(frame(), time=i/15.)
            action = self.slot.act(source, key)
            self.assertIsInstance(action, Controls)
            self.assertTrue(all(-1 <= a <= 1 for a in astuple(action)))
            self.assertFalse(any(getattr(source, k, None) for k in ("seed", "objective")))
        self.assertEqual(len(self.slot.keys), 84)
        with self.assertRaises(ValueError):
            self.slot.act(frame(), "missing")

    def test_slot_isolation_and_fresh_context(self):
        other = skills.Skills(self.root)
        f = frame()
        self.slot.act(f, "save")
        self.slot.act(replace(f, time=1/15.), "save")
        self.assertEqual(len(self.slot.lag), 2)
        self.assertEqual(len(other.lag), 0)
        self.slot.act(replace(f, time=2/15.), "challenge")
        self.assertEqual(len(self.slot.lag), 1)
        self.assertEqual(len(self.slot.history.frames), 3)
        self.slot.act(f, "challenge")
        self.assertTrue(self.slot.history.fresh)
        self.slot.act(replace(f, me=replace(f.me, demolished=True)), "challenge")
        self.assertFalse(self.slot.lag)
        self.assertEqual(self.slot.previous, Controls())

    def test_mirrored_left_goes_and_cover_does_not_chase(self):
        for d in (1, -1):
            start = frame()
            left = replace(start.me, team=int(d < 0), pos=(2048*d, -2560*d, 17.),
                           yaw=(.716*pi if d > 0 else -.284*pi))
            right = replace(left, id=1, pos=(-2048*d, -2560*d, 17.))
            f = replace(start, me=left, others=(right,), kickoff=True)
            self.assertTrue(self.slot.act(f, "positioning").boost)
            self.assertEqual(self.slot.kickoff, 0)
            f = replace(f, me=right, others=(left,))
            self.assertFalse(self.slot.act(f, "kickoff").boost)
            self.assertEqual(self.slot.kickoff, 1)
            f = replace(f, me=replace(right, pos=(0., -1200.*d, 17.)), time=1/15.)
            self.slot.act(f, "kickoff")
            self.assertEqual(self.slot.kickoff, 1)

    def test_neural_control_and_calibration_change_controls(self):
        f = frame()
        neutral = self.slot.act(f, "challenge").steer
        self.weights["prior"][0, 1, 2] = 20.
        self.assertGreater(self.slot.act(f, "challenge").steer, neutral)
        falling = replace(f, me=replace(f.me, pos=(10., -200., 350.), roll=1., grounded=False))
        self.assertAlmostEqual(self.slot.act(falling, "recovery").roll, -.5, places=5)

    def test_yielding_brakes_until_clear_and_never_dodges_at_ball(self):
        f = frame()
        f = replace(f, me=replace(f.me, pos=(0., -480., 17.), vel=(0., 1370., 0.)))
        action = self.slot.act(f, "pathing", target=(1200., -1200., 0.), support=True, yielding=True)
        for a in (action, self.slot.refine(replace(f, time=1/120))):
            self.assertLess(a.throttle, 0.)
            self.assertFalse(a.jump or a.boost)
            self.assertGreater(abs(a.steer), .5)
        self.slot.reset()
        go = self.slot.act(f, "pathing")
        self.assertGreater(go.throttle, 0.)

    def test_execution_axes_change_motor_and_do_not_accumulate(self):
        from match_execution import AXES, AIM, STEER, PACE, TIMING, PITCH, YAW, ROLL
        f = frame()
        delta = [0.] * AXES
        delta[STEER], delta[PACE] = .8, -.65
        neutral = self.slot.act(f, "challenge")
        active = self.slot.act(f, "challenge", adjustment=tuple(delta))
        self.assertGreater(active.steer, neutral.steer)
        self.assertLess(active.throttle, neutral.throttle)
        for i in range(1, 8):
            self.assertEqual(self.slot.refine(replace(f, time=i/120)), active)
        delta[AIM] = .9
        self.slot.act(f, "ground", adjustment=tuple(delta), destination=(650., 5120., 155.))
        self.assertLess(self.slot.tracking[2][0], -50.)
        delta = [0.] * AXES
        close = replace(f, me=replace(f.me, pos=(0., -315., 17.)))
        self.assertFalse(self.slot.act(close, "challenge").jump)
        delta[TIMING] = .85
        self.assertTrue(self.slot.act(close, "challenge", adjustment=tuple(delta)).jump)
        self.slot.reset()
        delta[PITCH], delta[YAW], delta[ROLL] = .35, -.25, .7
        air = replace(f, me=replace(f.me, grounded=False, pos=(0., -500., 405.)))
        base = self.slot.act(air, "recovery")
        active = self.slot.act(air, "recovery", adjustment=tuple(delta))
        self.assertGreater(active.pitch, base.pitch)
        self.assertLess(active.yaw, base.yaw)
        self.assertGreater(active.roll, base.roll)

    def test_feedback_corrects_steering_without_advancing_history(self):
        f = frame()
        original = self.slot.act(f, "ground")
        result = self.slot.refine(replace(f, time=1/120, me=replace(f.me, yaw=f.me.yaw+.05)))
        self.assertLess(result.steer, original.steer)
        self.assertAlmostEqual(self.slot.refine(replace(f, time=2/120)).steer, original.steer)
        self.assertFalse(self.slot.refine(replace(f, time=3/120, touched=True)).boost)
        self.assertEqual((len(self.slot.lag), len(self.slot.history.frames)), (1, 1))
        self.assertEqual(self.slot.refine(replace(f, me=replace(f.me, demolished=True))), Controls())
        self.assertFalse(self.slot.lag)
        self.assertIsNone(self.slot.tracking)

    def test_air_axes_follow_roll_and_recovery_updates_between_observations(self):
        f = frame()
        car = replace(f.me, pos=(0., 0., 500.), grounded=False, yaw=0., roll=pi/2, vel=(0., 0., 0.))
        target = (2000., 0., 800.)
        upright = skills._flight(replace(car, roll=0.), target, .5, Controls())
        rolled = skills._flight(car, target, .5, Controls())
        self.assertGreater(upright.pitch, 0.)
        self.assertAlmostEqual(upright.yaw, 0.)
        self.assertAlmostEqual(rolled.pitch, 0.)
        self.assertLess(rolled.yaw, 0.)
        first = self.slot.act(replace(f, me=car), "recovery")
        moved = replace(f, time=1/120, me=replace(car, roll=.4))
        self.assertAlmostEqual(self.slot.refine(moved).roll, -.2)
        self.assertLess(first.roll, self.slot.previous.roll)
        self.assertEqual(len(self.slot.history.frames), 1)

    def test_attack_takes_real_diagonal_dodge_only_with_runway(self):
        for sign in (-1, 1):
            self.slot.reset()
            f = frame()
            f = replace(f, me=replace(f.me, vel=(0., 1250., 0.)), ball=(sign*540., 1450., 93.))
            self.assertFalse(self.slot.act(f, "diagonal_flip").jump)
            self.slot.reset()
            self.assertTrue(self.slot.act(f, "diagonal_flip", attack=True).jump)
            air = replace(f, me=replace(f.me, grounded=False))
            self.assertFalse(self.slot.refine(replace(air, time=16/120.)).jump)
            dodge = self.slot.refine(replace(air, time=22/120.))
            self.assertTrue(dodge.jump)
            self.assertLess(dodge.pitch, 0)
            self.assertLess(sign*dodge.yaw, 0)
            self.slot.reset()
            short = replace(f, ball=(sign*95., -800., 93.))
            self.assertFalse(self.slot.act(short, "diagonal_flip", attack=True).jump)

    def test_jump_edges_are_timed_in_physics_ticks(self):
        f = frame()
        f = replace(f, me=replace(f.me, pos=(0., -240., 17.), vel=(0., 1000., 0.)))
        for blocked in (None, "flip", "landing"):
            self.slot.reset()
            jumps = []
            for i in range(32):
                car = replace(f.me, grounded=i == 0 or blocked == "landing" and i == 22)
                current = replace(f, time=i/120, me=car, flip_available=not (i == 22 and blocked == "flip"))
                command = self.slot.act(current, "power_shot") if i % 8 == 0 else self.slot.refine(current)
                if command.jump:
                    jumps.append(i)
                    if i >= 22:
                        self.assertEqual(command.pitch, -1.)
            self.assertEqual(jumps, list(range(14)) + ([] if blocked else list(range(22, 29))))
            self.assertEqual(len(self.slot.history.frames), 4)

    def test_high_intercept_survives_takeoff_and_makes_a_real_powered_touch(self):
        from match_flight import Climb
        from simulation import Simulation, rs
        for slot, height, drift in ((0, 900., 0.), (1, 850., 90.), (0, 935., -75.)):
            self.slot.reset()
            sim = Simulation(42)
            sim.reset("midfield")
            d = 1-2*slot
            sim._cars[slot].set_state(rs.CarState(pos=rs.Vec(0, -d*1150, 17),
                vel=rs.Vec(0, d*1300, 0), rot_mat=rs.Angle(yaw=d*pi/2).as_rot_mat(), boost=80))
            sim._cars[1-slot].set_state(rs.CarState(pos=rs.Vec(2350, d*3500, 17), boost=0))
            sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, 0, height), vel=rs.Vec(drift, 0, 30)))
            sim._observe()
            controls = [Controls(), Controls()]
            requests = []

            def refine(_, frames):
                controls[slot] = self.slot.refine(frames[slot])
                requests.append(controls[slot])
                return controls

            for step in range(19):
                f = sim.neural_frame(slot)
                if f.touched:
                    break
                key = "fast_aerial" if not step else "air_control"
                controls[slot] = self.slot.act(f, key, precise=True, possession=True)
                if not step:
                    self.assertIsInstance(self.slot.sequence, Climb)
                requests.append(controls[slot])
                sim.step_neural(*controls, refine=refine)
            self.assertTrue(f.touched)
            self.assertGreater(f.ball[2], 500.)
            self.assertGreater(f.velocity[1]*d, 500.)
            self.assertTrue(any(c.boost for c in requests))
            self.assertTrue(all(c.jump for c in requests[:24]))
            self.assertFalse(any(c.jump for c in requests[24:27]))
            self.assertTrue(requests[27].jump)
            self.assertEqual((requests[27].pitch, requests[27].yaw, requests[27].roll), (0., 0., 0.))
            self.assertFalse(self.slot.refine(f).boost)
            self.assertIsNone(self.slot.sequence)

    def test_climb_rejects_unreachable_launches_and_cancels_when_play_changes(self):
        from match_flight import launch
        from neural_intercept import intercepts
        f = frame()
        f = replace(f, me=replace(f.me, pos=(0., -1150., 17.), vel=(0., 1300., 0.)),
                    ball=(0., 0., 900.), velocity=(0., 0., 30.))
        hit = intercepts(f)[f.me.id]
        for car in (replace(f.me, boost=0.), replace(f.me, vel=(0., 2250., 0.)),
                    replace(f.me, vel=(0., -600., 0.)), replace(f.me, grounded=False)):
            self.assertIsNone(launch(replace(f, me=car), hit, hit.point, None))
        self.assertIsNone(launch(f, hit, hit.point, replace(hit, time=.35)))
        self.assertIsNone(launch(replace(f, flip_available=False), hit, hit.point, None))
        for precise, possession in ((False, True), (True, False)):
            self.slot.reset()
            self.slot.act(f, "aerial", precise=precise, possession=possession)
            self.assertIsNone(self.slot.sequence)
        climb = launch(f, hit, hit.point, None)
        self.assertTrue(climb.active(f))
        for changed in (replace(f, touched=True), replace(f, kickoff=True),
                        replace(f, velocity=(800., 0., 30.)), replace(f, ball=(300., 0., 900.)),
                        replace(f, time=2.), replace(f, me=replace(f.me, demolished=True))):
            self.assertFalse(climb.active(changed))
        # A delayed client missed the planned release. Emit one before
        # pressing again, and never re-arm if the flip was lost.
        air = replace(f, time=27/120, me=replace(f.me, grounded=False))
        self.assertFalse(climb.command(air).jump)
        self.assertFalse(climb.command(replace(air, time=28/120, flip_available=False)).jump)
        self.assertFalse(climb.command(replace(air, time=29/120)).jump)

    def test_hold_responds_to_velocity_before_next_motor_frame(self):
        f = frame()
        f = replace(f, me=replace(f.me, pos=(0., -200., 17.), vel=(0., 400., 0.)))
        base = self.slot.act(f, "control", target=f.ball)
        fast = replace(f, time=1/120, me=replace(f.me, vel=(0., 500., 0.)))
        adjusted = self.slot.refine(fast)
        self.assertLess(adjusted.throttle, base.throttle)
        self.assertTrue(-1 < adjusted.throttle < 0)
        self.assertFalse(adjusted.boost)

    def test_opposite_leads_and_airborne_commitment(self):
        f = frame()
        self.assertTrue(self.slot.act(f, "ground").boost)
        for sign in (-1, 1):
            moving = replace(f, velocity=(sign*800., 0., 0.))
            self.assertLess(self.slot.act(moving, "ground").steer * sign, -.2)
        f = replace(f, me=replace(f.me, pos=(0., -240., 17.), vel=(0., 1000., 0.)))
        self.assertTrue(self.slot.act(f, "power_shot").jump)
        flight = replace(f, me=replace(f.me, grounded=False))
        self.assertFalse(self.slot.act(replace(flight, time=2/15.), "recovery").jump)
        command = self.slot.act(replace(flight, time=3/15.), "speed")
        self.assertTrue(command.jump)
        self.assertEqual(command.pitch, -1.)
        self.slot.reset()
        self.assertIsNone(self.slot.leap)
        self.assertFalse(self.slot.act(flight, "recovery").jump)


class Retention(unittest.TestCase):
    def test_driving_reuses_graduation_exam_and_independent_recheck(self):
        from academy_model import Driver
        from match_learn import retention

        weights = Driver(precision=True).state_dict()
        weights._metadata[""]["version"] = 1
        with patch("academy_train.load", return_value={"model": weights}), \
                patch("academy_train.examine_course",
                      side_effect=[dict(passed=17), dict(passed=108)]) as exam:
            result = retention(Path("dummy"), 27, 84)
        self.assertEqual(result, dict(skill="driving", checked=108, passed=108))
        first, second = exam.call_args_list
        self.assertTrue(first.args[4].native_brake)
        self.assertEqual(first.args[1:4], (18, 7, 3))
        self.assertEqual(second.args[1:4], (108, 7, 3))
        self.assertNotEqual(first.args[0], second.args[0])


class MotorParity(unittest.TestCase):
    def test_torch_and_numpy_agree(self):
        import torch
        from academy_model import Driver
        from academy_mechanics import Player
        from academy_steering import analog_axes

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(28)
            model = Player(Driver(precision=True)).eval()
        params = model.state_dict()
        record = np.zeros(1, dtype=skills._LAYOUT)[0]
        for k in skills._LAYOUT.names[3:]:
            record[k] = params[k].numpy()
        rng = np.random.default_rng(49)
        x = rng.normal(0., .25, (32, skills.INPUTS)).astype("f")
        x[:, 35] = np.arange(len(x)) % 2
        with torch.no_grad():
            logits = model(torch.from_numpy(x)).numpy()
        calculated = np.stack([skills._logits(record, row) for row in x])
        np.testing.assert_allclose(logits, calculated, rtol=2e-5, atol=1e-5)
        for pred, row in zip(analog_axes(logits.argmax(axis=2), logits), calculated):
            np.testing.assert_allclose(astuple(skills.commands(pred)), astuple(skills._decode(row)),
                                       atol=2e-5)


if __name__ == "__main__":
    unittest.main()
