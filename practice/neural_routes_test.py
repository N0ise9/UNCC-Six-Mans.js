"""Route choices and the native pickups earned while following them."""
from dataclasses import replace
from math import dist, hypot, pi
from unittest import TestCase

from arena import Car, Controls, Frame
from neural_coordination import support_lane
from neural_intercept import intercepts
from neural_position import position_role
from neural_routes import plan, route_pads
from neural_trials import _car
from simulation import Simulation, rs


def approach():
    car = Car(1, 0, (0, -2050, 17), (0, 1050, 0), pi/2, 0)
    return Frame(0, car, (), (0, 1500, 93), (0, 0, 0), pads=((0, -1024, False, 0.),))


class RouteTests(TestCase):
    def test_non_nearest_pad_ready_by_arrival_and_stable_ties(self):
        f = approach()
        ready = (0, -1024, False, .4)
        big = (210, -770, True, 0.)
        pads = ((0, -2360, False, 0.), (0, -1450, False, 3.), (0, -1200, True, 4.), ready, big)
        for order in (pads, pads[::-1]):
            frame = replace(f, pads=order)
            small, large = route_pads(frame, f.ball[:2])
            self.assertIs(small, ready)
            self.assertIs(large, big)
            self.assertIs(plan(frame, "first", f.ball).pad, ready)
        tied = ((150, -1024, False, 0.), (-150, -1024, False, 0.))
        for order in (tied, tied[::-1]):
            self.assertEqual(route_pads(replace(f, pads=order), f.ball), (tied[0], None))
        fast = replace(f, me=replace(f.me, vel=(0, 2300, 0)), pads=(ready,))
        self.assertEqual(route_pads(fast, f.ball), (None, None))

    def test_velocity_curvature_and_traffic(self):
        f = approach()
        pad = (250, -1850, False, 0.)
        for speed in (-600, 0, 2100):
            frame = replace(f, me=replace(f.me, vel=(0, speed, 0)), pads=(pad,))
            self.assertEqual(route_pads(frame, f.ball)[0], pad if not speed else None)
        for team in (0, 1):
            for y in (-1024, -1550):
                crossing = Car(2, team, (540, y, 17), (-1650, 0, 0), pi, 30)
                self.assertIsNone(route_pads(replace(f, others=(crossing,)), f.ball)[0])
                gone = replace(crossing, demolished=True)
                self.assertIsNotNone(route_pads(replace(f, others=(gone,)), f.ball)[0])

    def test_saves_tight_challenges_and_nearby_ball_take_priority(self):
        f = approach()
        self.assertIsNotNone(plan(f, "first", f.ball))
        self.assertIsNone(plan(f, "first", f.ball, guarding=True))
        rival = Car(2, 1, (0, 5050, 17), (0, -1050, 0), -pi/2, 0)
        for changed in (dict(kickoff=True), dict(touched=True), dict(pads=()),
                        dict(me=replace(f.me, demolished=True)), dict(me=replace(f.me, grounded=False)),
                        dict(me=replace(f.me, boost=84)), dict(ball=(0, -1190, 93)),
                        dict(velocity=(0, -2100, 0)), dict(prediction=((2., (0, -5200, 93)),)),
                        dict(others=(rival,))):
            self.assertIsNone(plan(replace(f, **changed), "first", f.ball), changed)

    def test_wide_return_requires_central_cover(self):
        me = Car(1, 0, (2200, 1450, 17), (0, -1050, 0), -pi/2, 0)
        back = Car(2, 0, (250, -4400, 17), (0, 0, 0), pi/2, 25)
        mate = Car(3, 0, (2650, -3150, 17), (0, -1000, 0), -pi/2, 43)
        f = Frame(0, me, (mate, back), (2650, -3600, 93), (0, 0, 0), pads=((3584, 0, True, 0.),))
        end = support_lane(f, "second")
        self.assertEqual(position_role(f, intercepts(f)), "second")
        self.assertIsNotNone(plan(f, "second", end))
        self.assertIsNone(plan(f, "last", end))
        self.assertIsNone(plan(replace(f, others=(mate,)), "second", end))

    def test_native_upfield_and_return_pickups_for_both_teams(self):
        for team in (0, 1):
            for role, start, ball, pad in (
                    ("first", (250, -1800), (0, 1800), (0, -1024)),
                    ("first", (3270, -880), (3220, 2560), (3584, 0)),
                    ("second", (3810, -860), (1300, 3890), (3584, 0)),
                    ("last", (3500, -3180), (950, -2360), (3072, -4096))):
                with self.subTest(team=team, role=role, start=start):
                    self.pickup(team, role, start, ball, pad)

    def pickup(self, team, role, start, ball, pad):
        d = 1 - 2*team
        size = {"first": 1, "last": 2, "second": 3}[role]
        sim = Simulation(11, size, reference=True)
        sim._begin(False)
        bx, by = ball
        sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(d*bx, d*by, 93)))
        for i, car in enumerate(sim._cars):
            if i == team:
                yaw = -d*pi/2 if role == "last" else d*pi/2
                state = _car(d*start[0], d*start[1], 17, yaw, 1150, 0)
            elif i % 2 != team:
                state = _car(d*(-3500+i*110), d*(4300-600*i), 17, -d*pi/2, 0, 20)
            elif i//2 == 1:
                state = _car(d*(bx-320), d*(by-350), 17, d*pi/2, 0, 35)
            else:
                state = _car(300*d, -4000*d, 17, d*pi/2, 0, 35)
            car.set_state(state)
        sim._observe()
        for tick in range(16):
            f = sim.neural_frame(team)
            hits = intercepts(f)
            self.assertEqual(position_role(f, hits), role)
            end = hits[f.me.id].point if role == "first" else support_lane(f, role)
            if tick == 0:
                initial = dist(f.me.pos, end)
            if f.me.boost:
                self.assertEqual(f.me.boost, 12 if pad[0] == 0 else 100)
                self.assertTrue(any(p[3] > 0 and p[:2] == (d*pad[0], d*pad[1]) for p in f.pads))
                self.assertGreater(hypot(*f.me.vel[:2]), 1000)
                self.assertLess(dist(f.me.pos, end), initial - 300)
                return
            p = plan(f, role, end, pads=route_pads(f, end))
            self.assertEqual(p, plan(f, role, end))
            self.assertIsNotNone(p)
            self.assertEqual(p.pad[:2], (d*pad[0], d*pad[1]))
            self.assertLessEqual(abs(p.steer), 1.)
            self.assertFalse(p.boost)
            controls = [Controls()] * (2*size)
            controls[team] = Controls(throttle=p.throttle, steer=p.steer, boost=p.boost)
            self.assertFalse(sim.step_neural(*controls))
        self.fail("Missed the pickup")
