"""Mechanical credit requires the maneuver and an observed favorable result."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from gpu_match import HZ
from league_mechanics import Mechanics


class Field:
    def __init__(self, size=1, side=0):
        n = 2*size
        self.d = 1-2*side
        self.i = side*size
        self.f = SimpleNamespace(c=n, touched=torch.zeros(1, n), ball=torch.zeros(1, 9),
                                 cars=torch.zeros(1, n, 19), events=torch.zeros(1, n, 7))
        self.m = Mechanics(self.f)
        self.obs = torch.zeros(1, n, 28)
        self.command = torch.zeros(1, n, 8)
        self.active = torch.ones(1, n, dtype=torch.bool)
        self.collided = torch.zeros_like(self.active)
        self.x = self.obs[0, self.i]
        self.buttons = self.command[0, self.i]
        self.events = self.f.events[0, self.i]
        self.car = self.f.cars[0, self.i]
        self.ball = self.f.ball[0]
        self.x[11] = self.x[23] = 1.
        self.car[2], self.car[14], self.car[16] = 17., 1., 1.

    def advance(self, touch=False, other=False, collision=False, *, late_pitch=None, first_dodge=None):
        self.f.touched.zero_()
        self.f.touched[0, self.i] = int(touch)
        self.f.touched[0, -1-self.i] = int(other)
        self.collided[0, self.i] = collision
        movement, skill, multiplier = self.m.step(
            self.obs, self.f, self.command, self.active, self.collided, self.f.touched,
            late_pitch=late_pitch, first_dodge=first_dodge)
        self.f.events.zero_()
        self.command.zero_()
        return tuple(float(t[0, self.i]) for t in (movement, skill, multiplier))

    def carry(self, i, *, air=False, touch=False, other=False, lateral=0.):
        self.ball[1] = self.car[1] = self.d*(3000.+i*70.)
        self.ball[4] = self.car[4] = self.d*1050.
        self.ball[0] = lateral
        self.car[2], self.ball[2] = (310., 460.) if air else (17., 156.)
        self.x[11] = self.car[16] = float(not air)
        return self.advance(touch, other)

    def dash(self, speed=2250.):
        self.x[2], self.x[4], self.x[5] = 52./2050., 1700./2300., -180./2300.
        self.x[8], self.x[11], self.x[12] = .17, 0., 1.
        self.car[4] = self.d*speed
        self.x[1] = self.d*self.car[1]/5200.
        self.car[1] += self.d*(speed+1700.)/(2*HZ)
        self.buttons[2], self.buttons[5] = -1., 1.
        self.events[4], self.events[5] = 1., float(speed >= 2200.)


class Rewards(TestCase):
    def test_useful_boostless_wave_dash_requires_real_dodge_and_landing(self):
        for size in (1, 2, 3):
            for side in (0, 1):
                p = Field(size, side)
                p.dash()
                move, skill, scale = p.advance()
                self.assertAlmostEqual(move, .006)
                self.assertEqual(skill, 0.)
                self.assertAlmostEqual(scale, 1.10)
                p.dash()
                self.assertEqual(p.advance()[0], 0.)
        for failure in ("boosted", "wrong direction", "no flip", "falling", "weak"):
            p = Field()
            p.dash(1800. if failure == "weak" else 2250.)
            if failure == "boosted":
                p.events[6] = 1.
            if failure == "wrong direction":
                p.car[4] *= -1.
            if failure == "no flip":
                p.events[4] = 0.
            if failure == "falling":
                p.car[16] = 0.
            move, _, scale = p.advance()
            self.assertEqual(move, 0., failure)
            self.assertAlmostEqual(scale, 1., msg=failure)

    def test_repeat_dashes_cannot_extend_the_bonus_or_pay_during_cooldown(self):
        p = Field()
        p.dash()
        self.assertGreater(p.advance()[0], 0.)
        for _ in range(10):
            p.advance()
        p.dash()
        self.assertEqual(p.advance()[0], 0.)
        self.assertEqual(p.advance(), (0., 0., 1.))
        p.dash()
        self.assertEqual(p.advance(), (0., 0., 1.))
        for _ in range(2*HZ):
            p.advance()
        p.dash()
        self.assertGreater(p.advance()[0], 0.)

    def test_travel_needs_net_progress_from_takeoff_toward_the_original_target(self):
        for side in (0, 1):
            for case in ("toward", "circle", "target moved", "urgent return", "away from goal"):
                with self.subTest(side=side, case=case):
                    p = Field(2, side)
                    p.x[4] = 1500./2300.
                    p.buttons[5], p.car[16], p.car[5] = 1., 0., 250.
                    p.advance()
                    p.x[11] = 0.
                    p.dash()
                    p.car[16] = 1.
                    if case == "circle":
                        p.car[1] = 0.
                    if case == "target moved":
                        p.x[23] = -1.
                        p.car[1] *= -1.
                        p.car[4] *= -1.
                    if case in ("urgent return", "away from goal"):
                        p.x[27] = 1.
                        p.car[4] *= -1.
                        if case == "urgent return":
                            p.car[1] *= -1.
                    move, _, scale = p.advance()
                    useful = case in ("toward", "urgent return")
                    self.assertAlmostEqual(move, .006 if useful else 0.)
                    self.assertAlmostEqual(scale, 1.10 if useful else 1.)

    def test_supersonic_transition_on_empty_can_start_near_the_speed_cap(self):
        for variant in ("empty", "fuel", "already sonic", "burn", "no dodge"):
            p = Field()
            p.x[4] = 2100./2300.
            p.x[10] = float(variant == "fuel")
            p.car[15] = p.x[10]*100.
            p.car[16], p.car[5], p.buttons[5] = 0., 250., 1.
            p.events[6] = float(variant == "burn")
            p.events[5] = float(variant == "already sonic")
            p.advance()
            p.x[11] = 0.
            p.car[4], p.events[5] = 2250., 1.
            p.buttons[2], p.buttons[5] = -1., 1.
            p.events[4] = float(variant != "no dodge")
            self.assertEqual(p.advance()[0], 0.)
            p.car[16], p.events[5] = 1., 1.
            p.car[1] = 420.
            self.assertAlmostEqual(p.advance()[0], .002 if variant == "empty" else 0., msg=variant)

    def test_diagonal_flip_needs_actual_cancel_and_successful_landing(self):
        for launch, cancel in ((False, True), (True, False), (True, True)):
            p = Field()
            p.x[4] = 1450./2300.
            p.car[16], p.car[5], p.buttons[5] = 0., 250., float(launch)
            p.advance()
            p.x[11] = 0.
            p.advance()
            p.buttons[2], p.buttons[3], p.buttons[5] = -1., 1., 1.
            p.car[4], p.events[4] = 1930., 1.
            self.assertEqual(p.advance()[0], 0.)
            p.buttons[2] = float(cancel)
            p.advance()
            for _ in range(8):
                p.advance()
            p.car[16] = 1.
            p.car[1] = 1450.
            move, _, scale = p.advance()
            self.assertAlmostEqual(move, .004 if launch and cancel else 0.)
            self.assertAlmostEqual(scale, 1.10 if launch and cancel else 1.)

    def test_roll_and_yaw_combine_at_launch_and_cancel_can_happen_while_holding_jump(self):
        for yaw, roll in ((1., -1.), (0., .7), (.15, .25)):
            for immediate in (True, False):
                p = Field()
                p.x[4] = 1450./2300.
                p.car[16], p.car[5], p.buttons[5] = 0., 250., 1.
                p.advance()
                p.x[11] = 0.
                p.advance()
                p.buttons[2:6] = torch.tensor([-1., yaw, roll, 1.])
                p.car[4], p.events[4] = 1930., 1.
                p.advance(late_pitch=torch.full_like(p.f.touched, 1. if immediate else -1.))
                p.buttons[2], p.buttons[5] = float(not immediate), 1.
                p.advance()
                for _ in range(8):
                    p.advance()
                p.car[16] = 1.
                p.car[1] = 1450.
                self.assertAlmostEqual(p.advance()[0], .004 if yaw+roll else 0.)

    def test_expired_or_interrupted_evidence_cannot_follow_a_restart(self):
        p = Field(2)
        p.dash()
        p.car[16] = 0.
        p.advance()
        p.active.zero_()
        p.advance()
        p.active.fill_(True)
        p.car[16] = 1.
        self.assertEqual(p.advance(), (0., 0., 1.))
        p.dash()
        self.assertGreater(p.advance()[0], 0.)
        p.m.reset()
        self.assertFalse(any(state.any() for state in p.m.buffers))

    def test_duration_requires_upfield_progress_control_and_the_actual_toucher(self):
        for side in (0, 1):
            p = Field(3, side)
            for i in range(4):
                self.assertEqual(p.carry(i)[1], 0.)
            rewards = [p.carry(i, touch=True)[1] for i in range(-70, 20)]
            self.assertEqual(sum(rewards[:3]), 0.)
            self.assertAlmostEqual(sum(rewards), .03)
            self.assertFalse(p.m.ground[0, (p.i+1)%6])
            p.m.reset()
            p.carry(0, touch=True)
            for _ in range(8):
                self.assertEqual(p.carry(0)[1], 0.)
            self.assertEqual(p.carry(4, other=True)[1], 0.)
            self.assertEqual(p.carry(5)[1], 0.)

    def test_carry_out_to_corner_does_not_earn_for_y_alone(self):
        for side in (0, 1):
            p = Field(2, side)
            p.car[3] = p.ball[3] = 1800.
            for i in range(8):
                p.car[0] = 2500.+120.*i
                self.assertEqual(p.carry(i, touch=True, lateral=p.car[0])[1:], (0., 1.))

    def test_catch_can_bounce_vertically_but_must_match_horizontal_speed(self):
        for matched in (True, False):
            p = Field()
            p.ball[3], p.ball[5] = (260. if matched else 340.), 225.
            p.carry(0, touch=True)
            p.ball[3] = p.ball[5] = 0.
            for i in (1, 2, 3):
                _, skill, _ = p.carry(i)
            self.assertAlmostEqual(skill, .0005 if matched else 0.)

    def test_air_dribble_bump_needs_separated_contacts_and_a_real_release(self):
        for variant in ("carry", "bumper", "behind", "simultaneous", "single", "crowded",
                        "landed", "miss", "interrupted"):
            p = Field(2)
            for i in range(6):
                _, skill, _ = p.carry(i, air=True, touch=i == 0 or (i == 5 and variant != "single"),
                                      lateral=110. if 1 < i < 5 and variant != "crowded" else 0.)
            self.assertAlmostEqual(skill, .0 if variant in ("single", "crowded") else .001)
            p.car[1] += 300.
            if variant in ("bumper", "behind"):
                p.car[10] = 1.
                p.car[1] = p.ball[1] - (56. if variant == "bumper" else 105.)
                p.car[2] = p.ball[2]-203.
            p.ball[3] = 2200. if variant == "miss" else 0.
            p.car[16] = float(variant == "landed")
            if variant != "simultaneous":
                p.advance(other=variant == "interrupted")
            expected = .02 if variant in ("carry", "bumper") else 0.
            self.assertAlmostEqual(p.advance(collision=True)[1], expected, msg=variant)
            if expected:
                self.assertEqual(p.advance(collision=True)[1], 0.)

    def test_musty_and_carry_flick_need_a_dodge_clean_launch_and_real_ball_travel(self):
        for kind in ("musty", "ground"):
            for fault in ("none", "no flip", "blocked", "backward", "stalled", "restart", "bad setup", "corner"):
                p = Field(1, 1)
                if kind == "ground":
                    for i in range(5):
                        p.car[0] = 2800.
                        p.carry(i, touch=(i == 0 and fault != "bad setup"), lateral=2800.)
                    p.car[16], p.car[5], p.buttons[5] = 0., 280., 1.
                    p.advance()
                p.x[11] = p.car[16] = 0.
                p.x[2], p.x[8] = .17, -.5 if fault != "bad setup" else .1
                p.x[9] = 1.
                p.buttons[5], p.buttons[2] = 1., (1. if kind == "musty" else -1.)
                p.events[4] = float(fault != "no flip")
                p.car[0] = p.ball[0] = 2800.
                p.ball[4] = 1700. if fault == "backward" else -1700.
                p.ball[5] = 180. if kind == "musty" else 350.
                self.assertEqual(p.advance(touch=True)[1], 0.)
                p.active.fill_(fault != "restart")
                if fault != "stalled":
                    p.ball[1] -= 180.
                if fault == "corner":
                    p.ball[0] += 500.
                amount = p.advance(other=fault == "blocked")[1]
                self.assertAlmostEqual(amount, .02 if fault == "none" else .0, msg=(kind, fault))
                self.assertEqual(p.advance()[1], 0.)

    def test_musty_requires_nose_down_backflip_before_the_touch(self):
        for variant in ("first", "second", "too late", "shallow", "upright", "side flip"):
            p = Field()
            p.x[11] = p.car[16] = 0.
            p.x[2], p.x[8], p.x[9] = .17, -.5, 1.
            p.buttons[2], p.buttons[5], p.events[4] = 1., 1., 1.
            p.ball[4], p.ball[5] = 1700., 180.
            if variant == "shallow":
                p.x[8] = -.1
            if variant == "upright":
                p.x[9] = 0.
            if variant == "side flip":
                p.buttons[3:5] = 1.
            p.f.touch_tick = torch.full_like(p.f.touched, 5. if variant == "second" else 4.)
            first = torch.full_like(p.active, variant not in ("second", "too late"))
            p.advance(touch=True, first_dodge=first)
            p.ball[1] += 180.
            self.assertAlmostEqual(p.advance()[1], .02 if variant in ("first", "second") else 0., msg=variant)

    def test_flick_can_brush_the_same_car_on_the_next_decision_only(self):
        for follow in ("same", "late", "other", "slow"):
            p = Field()
            for i in range(5):
                p.carry(i, touch=(i == 0))
            p.car[16], p.car[5], p.buttons[5] = 0., 280., 1.
            p.advance()
            p.x[11] = 0.
            p.buttons[5], p.buttons[2], p.events[4] = 1., -1., 1.
            p.ball[4], p.ball[5] = 1450., 350.
            p.advance(touch=True)
            if follow == "late":
                p.advance()
            p.ball[1] += 95.
            p.ball[4] = 200. if follow == "slow" else 1600.
            self.assertEqual(p.advance(touch=follow != "other", other=follow == "other")[1], 0.)
            p.ball[1] += 95.
            self.assertAlmostEqual(p.advance()[1], .02 if follow == "same" else 0., msg=follow)
