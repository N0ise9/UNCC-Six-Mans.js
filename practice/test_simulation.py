import unittest
from math import pi

import RocketSim as rs

from arena import Controls
from simulation import Simulation


IDLE = Controls()


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation(seed=123)

    def test_seeded_drills_and_both_perspectives(self):
        second = Simulation(seed=123)
        positions = set()
        for drill in ("kickoff", "attack", "defend", "midfield", "midfield"):
            self.sim.reset(drill)
            second.reset(drill)
            blue, orange = self.sim.frame(0), self.sim.frame(1)
            self.assertEqual(blue, second.frame(0))
            self.assertEqual(blue.time, 0)
            self.assertEqual(blue.others, (orange.me,))
            self.assertEqual(orange.others, (blue.me,))
            self.assertEqual(blue.ball, orange.ball)
            self.assertEqual(blue.kickoff, drill == "kickoff")
            self.assertEqual((blue.me.team, orange.me.team), (0, 1))
            if drill == "attack":
                self.assertGreater(blue.velocity[1], 0)
                self.assertGreater(blue.ball[1], 0)
            if drill == "defend":
                self.assertLess(blue.velocity[1], 0)
                self.assertLess(blue.ball[1], 0)
            positions.add(blue.ball)
        self.assertEqual(len(positions), 5)
        with self.assertRaises(ValueError):
            self.sim.reset("invalid")

    def test_air_controls_boost_and_time(self):
        self.sim.reset("kickoff")
        start = self.sim.frame(0)
        for _ in range(18):
            self.assertFalse(self.sim.step(Controls(jump=True, boost=True, pitch=1, roll=.5), IDLE))
        frame = self.sim.frame(0)
        self.assertAlmostEqual(frame.time, .3)
        self.assertLess(frame.me.boost, start.me.boost)
        self.assertGreater(frame.me.pos[2], 100)
        self.assertFalse(frame.me.grounded)
        self.assertGreater(frame.me.pitch, .1)
        self.assertGreater(frame.me.roll, .1)
        self.assertGreater(sum(abs(v) for v in frame.me.angular), 1)
        self.assertTrue(frame.others[0].grounded)

    def test_single_touch_across_physics_steps(self):
        self.sim.reset("kickoff")
        self.sim._cars[0].set_state(rs.CarState(pos=rs.Vec(0, -4608, 17),
                                                rot_mat=rs.Angle(yaw=pi / 2).as_rot_mat(),
                                                boost=33.333))
        touches = []
        for _ in range(185):
            self.sim.step(Controls(throttle=1, boost=True), IDLE)
            if self.sim.frame(0).touched:
                touches.append(self.sim.frame(0))
        self.assertEqual(len(touches), 1)
        self.assertFalse(touches[0].kickoff)
        self.assertGreater(self.sim.frame(0).ball[1], 500)
        self.assertFalse(self.sim.frame(0).touched)
        self.sim.reset("kickoff")
        self.assertFalse(self.sim.frame(0).touched)
        self.assertTrue(self.sim.frame(0).kickoff)

    def test_goals_walls_and_scores_restart(self):
        for sign in (1, -1):
            for x, z in ((0, 100), (2200, 400), (0, 1000)):
                self.sim.reset("midfield")
                self.assertEqual(self.sim.frame(0).scores, (0, 0))
                # Aim clear of the cars at the goal mouth, wall or crossbar.
                self.sim._arena.ball.set_state(rs.BallState(
                    pos=rs.Vec(x, sign * 4250, z), vel=rs.Vec(0, sign * 2200, 0)))
                scored = any(self.sim.step(IDLE, IDLE) for _ in range(45))
                frame = self.sim.frame(0)
                if x == 0 and z == 100:
                    self.assertTrue(scored)
                    self.assertEqual(frame.scores, (1, 0) if sign == 1 else (0, 1))
                    self.assertEqual(frame.scores, self.sim.frame(1).scores)
                    with self.assertRaises(RuntimeError):
                        self.sim.step(IDLE, IDLE)
                else:
                    self.assertFalse(scored)
                    self.assertLess(sign * frame.velocity[1], 0)
