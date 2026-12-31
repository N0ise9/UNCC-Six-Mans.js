"""Off-ball parking, braking, and the handoff back into active play."""
from dataclasses import replace
from math import hypot, pi
from unittest import TestCase

import RocketSim as rs

from arena import Car, Controls, Frame
from match_skills import Skills
from match_support import settle_support, support_target
from simulation import Simulation


ME = Car(0, 0, (-630., -1720., 17.), (0., 0., 0.), pi/2, 44.)
MATE = replace(ME, id=2, pos=(0., -240., 17.))
FRAME = Frame(12., ME, (MATE,), (0., 0., 93.), (0., 0., 0.))
TARGET = (-630., -1720., 0.)
GO = Controls(throttle=1., steer=.8, boost=True, handbrake=True)


class Holding(TestCase):
    def test_central_ball_jitter_does_not_swap_a_settled_doubles_lane(self):
        for x in (-630., 630.):
            for bx in (-50., 0., 50.):
                f = replace(FRAME, me=replace(ME, pos=(x, -1720., 17.)), ball=(bx, 0., 93.))
                target = support_target(f, 1, MATE.id, f.ball)
                self.assertAlmostEqual(target[0], x+.27*bx)
                self.assertEqual(settle_support(f, target, GO), Controls())
        shifted = replace(FRAME, ball=(-1300., 0., 93.))
        target = support_target(shifted, 1, MATE.id, shifted.ball)
        self.assertEqual(settle_support(shifted, target, GO), GO)

    def test_imminent_pass_collision_takeover_and_emergency_release(self):
        self.assertEqual(settle_support(FRAME, TARGET, GO, danger=True), GO)
        incoming = replace(MATE, id=1, team=1, pos=(-630., -900., 17.), vel=(0., -2100., 0.))
        for f in (replace(FRAME, kickoff=True), replace(FRAME, touched=True),
                  replace(FRAME, me=replace(ME, grounded=False)),
                  replace(FRAME, others=(replace(MATE, demolished=True),)),
                  replace(FRAME, others=(MATE, incoming)),
                  replace(FRAME, ball=(-630., -800., 93.), velocity=(0., -2100., 0.))):
            self.assertEqual(settle_support(f, TARGET, GO), GO)
        departing = replace(incoming, vel=(0., 2100., 0.))
        self.assertEqual(settle_support(replace(FRAME, others=(MATE, departing)), TARGET, GO), Controls())

    def test_only_the_current_support_role_can_stop_a_motor(self):
        motor = Skills.__new__(Skills)
        motor.reset()
        motor.possession = motor.support = True
        motor.danger = False
        motor.tracking = FRAME, "positioning", TARGET, 0., None, None
        self.assertEqual(motor._correct(FRAME, GO), Controls())
        motor.support = False
        self.assertEqual(motor._correct(FRAME, GO), GO)
        motor.support = True
        motor.danger = True
        self.assertEqual(motor._correct(FRAME, GO), GO)
        motor.danger = False
        for key in ("save", "low_boost_save", "small_pads", "avoid_demo", "recovery"):
            motor.tracking = FRAME, key, TARGET, 0., None, None
            self.assertEqual(motor._correct(FRAME, GO), GO)

    def test_only_brake_for_a_lane_on_the_current_course(self):
        f = replace(FRAME, me=replace(ME, vel=(0., 1800., 0.)))
        self.assertEqual(settle_support(f, (-630., -1220., 0.), GO), Controls(throttle=-1.))
        for point in ((-630., -320., 0.), (-1200., -1250., 0.), (-630., -2140., 0.)):
            self.assertEqual(settle_support(f, point, GO), GO)

    def test_rocketsim_brakes_then_stays_still_despite_continued_drive_requests(self):
        for speed, y, reverse in ((800., -1800., False), (2250., -4340., False), (1100., -1800., True)):
            sim = Simulation(8, 2, reference=True)
            sim.reset("midfield")
            sim.brake_slots = (0,)
            sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(1300, 1600, 93)))
            for i, (car, xy) in enumerate(zip(sim._cars, ((-1000., y), (2700, 3120),
                                                          (1120, 1300), (-2600, 2900)))):
                car.set_state(rs.CarState(pos=rs.Vec(*xy, 17.), vel=rs.Vec(0. if i else speed, 0., 0.),
                                          boost=75., is_on_ground=True, wheels_with_contact=(True,)*4,
                                          rot_mat=rs.Angle(yaw=pi if reverse else 0.).as_rot_mat()))
            sim._observe()
            drive = Controls(throttle=-1. if reverse else 1., boost=not reverse)

            def command(frame):
                return settle_support(frame, (0., y, 0.), drive)

            def refine(tick, frames):
                return [command(frames[0]), Controls(), Controls(), Controls()]

            for i in range(45):
                f = sim.neural_frame(0)
                if i >= 30:
                    self.assertEqual(command(f), Controls())
                    self.assertLess(hypot(*f.me.vel[:2]), 1.)
                    self.assertLess(abs(f.me.pos[0]), 90. if y < -4000 else 150.)
                self.assertFalse(sim.step_neural(command(f), Controls(), Controls(), Controls(), refine=refine))
            self.assertEqual(settle_support(f, (1200., y, 0.), drive), drive)
