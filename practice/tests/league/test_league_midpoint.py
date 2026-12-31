"""A sparse callback must reproduce the reference 120 Hz control loop."""
from math import pi
from unittest import TestCase

from arena import Controls
from simulation import Simulation, rs


def fixture(size, speed):
    sim = Simulation(188, size, reference=True)
    sim.reset("kickoff")
    for i, car in enumerate(sim._cars):
        car.set_state(rs.CarState(pos=rs.Vec(-1200., -3000.+1000.*i, 17.),
                                  vel=rs.Vec(speed, 0., 0.), is_on_ground=True, boost=43.,
                                  wheels_with_contact=(True,)*4,
                                  rot_mat=rs.Angle(yaw=0.).as_rot_mat()))
    sim._observe()
    sim.brake_slots = tuple(range(2*size))
    return sim


class LeagueMidpoint(TestCase):
    def compare(self, pair, first, second):
        rows = []
        for fast, sim in enumerate(pair):
            middle = []
            ticks = []

            def refine(tick, frames):
                ticks.append(tick)
                if tick == 4:
                    middle.append(tuple(frames))
                return second if tick >= 4 else first

            goal = sim.step_neural(*first, refine=refine, midpoint_only=bool(fast))
            if fast:
                self.assertEqual(ticks, [4] if middle else [])
            pedals = tuple(car.get_controls().throttle for car in sim._cars)
            rows.append((goal, middle, [sim.neural_frame(i) for i in range(len(first))],
                         sim.opening_hits, sim._last_contact, sim.brake_ticks, sim.brake_requests,
                         sim._brake_remainder, pedals))
        self.assertEqual(rows[0], rows[1])

    def test_fractional_brake_and_reverse_across_zero_and_midpoint_changes(self):
        for size in (1, 2, 3):
            for sign in (-1., 1.):
                sims = [fixture(size, 110.*sign) for _ in range(2)]
                for sim in sims:
                    if size == 2:
                        sim.brake_slots = (0, 2)  # Nexto controls the other side.
                for window in range(12):
                    a = [Controls(throttle=-sign*.37, steer=.014)] * (2*size)
                    b = [Controls(throttle=-sign*.54, steer=-.012)] * (2*size)
                    if window == 3:
                        b[-1] = Controls(jump=True, boost=True, pitch=-.9)
                    self.compare(sims, a, b)
                self.assertLess(sign*sims[0].frame(0).me.vel[0], 0.)

    def test_contacts_in_either_half_and_flip_state(self):
        for y in (155, 192):
            pair = [fixture(2, 0.) for _ in range(2)]
            for sim in pair:
                sim._cars[3].set_state(rs.CarState(
                    pos=rs.Vec(0, y, 17), vel=rs.Vec(0, -1200, 0),
                    rot_mat=rs.Angle(yaw=-pi/2).as_rot_mat()))
                sim._observe()
            idle = [Controls()]*4
            self.compare(pair, idle, [Controls(jump=True), *idle[1:]])
            self.assertTrue(pair[0].frame(3).touched)
            self.assertIn(3, pair[0].opening_hits)
            self.compare(pair, idle, idle)
            self.assertFalse(pair[0].frame(3).touched)

    def test_goals_stop_before_or_after_midpoint_on_the_same_physics_tick(self):
        for y, end in ((5200, 1), (5160, 3), (5050, 7), (5030, 8)):
            pair = [fixture(1, 1200.) for _ in range(2)]
            for sim in pair:
                sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, y, 100), vel=rs.Vec(0, 3000, 0)))
            self.compare(pair, [Controls(throttle=-.25), Controls()], [Controls(), Controls(jump=True)])
            self.assertEqual(pair[0].frame(0).time, end/120)
            self.assertEqual(pair[0].frame(0).scores, (1, 0))

    def test_reject_missing_callback_or_competing_tick_hooks(self):
        sim = fixture(1, 0.)
        for params in ({}, dict(refine=lambda *_: (), recovery=object()),
                       dict(refine=lambda *_: (), reset_contact=object())):
            with self.assertRaises(ValueError):
                sim.step_neural(Controls(), Controls(), midpoint_only=True, **params)
        self.assertEqual(sim.frame(0).time, 0.)
