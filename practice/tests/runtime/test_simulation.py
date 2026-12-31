import unittest
from itertools import combinations
from math import dist, pi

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

    def test_all_control_channels_are_replaced_every_two_ticks(self):
        sim = Simulation(53, 3)
        actions = [Controls(.5, -.25, .75, -.5, .25, True, False, True),
                   Controls(-.5, .25, -.75, .5, -.25, False, True, False), IDLE] * 2
        for drill in ("kickoff", "attack"):
            sim.reset(drill)
            start = sim._arena.tick_count
            for step in range(1, 4):
                sim.step(*actions)
                self.assertEqual(sim._arena.tick_count, start + 2 * step)
                for car, expected in zip(sim._cars, actions):
                    actual = car.get_controls()
                    for name in Controls.__slots__:
                        self.assertEqual(getattr(actual, name), getattr(expected, name))
                actions = actions[1:] + actions[:1]

    def test_team_drills_are_repeatable_and_show_every_car(self):
        for size in (2, 3):
            sim = Simulation(345, size)
            repeat = Simulation(345, size)
            for drill in ("kickoff", "attack", "defend", "midfield") * 10:
                sim.reset(drill)
                repeat.reset(drill)
                frames = tuple(sim.frame(i) for i in range(2 * size))
                cars = tuple(f.me for f in frames)
                self.assertEqual(len({c.id for c in cars}), len(cars))
                for i, f in enumerate(frames):
                    self.assertEqual(f, repeat.frame(i))
                    self.assertEqual(f.me.team, i % 2)
                    self.assertEqual(f.others, cars[:i] + cars[i + 1:])
                    self.assertEqual(f.ball, frames[0].ball)
                    self.assertEqual(f.kickoff, drill == "kickoff")
                    self.assertFalse(f.touched)
                    self.assertTrue(f.me.grounded)
                    self.assertLess(abs(f.me.pos[0]), 3500)
                    self.assertLess(abs(f.me.pos[1]), 4800)
                    if f.kickoff:
                        self.assertLess(f.me.pos[1] * f.me.direction, 0)
                        self.assertEqual(f.me.pos[:2], tuple(-p for p in cars[i ^ 1].pos[:2]))
                starts = [c.pos for c in cars] + [frames[0].ball]
                self.assertTrue(all(dist(a, b) > 200 for a, b in combinations(starts, 2)))
                # A different previous play must not change the next start.
                sim.step(*[Controls(throttle=1, boost=True)] * len(cars))

    def test_team_drill_requires_actions_for_all_slots_and_credits_the_striker(self):
        for size in (2, 3):
            sim = Simulation(321, size)
            sim.reset("kickoff")
            actions = [IDLE] * (2 * size)
            with self.assertRaises(ValueError):
                sim.step(*actions[:-1])
            with self.assertRaises(ValueError):
                sim.step(*actions, IDLE)
            self.assertEqual(sim.frame(0).time, 0)
            # The final Orange car takes the kickoff while the others wait.
            sim._cars[-1].set_state(rs.CarState(pos=rs.Vec(0, 700, 17),
                                                rot_mat=rs.Angle(yaw=-pi / 2).as_rot_mat(),
                                                boost=33.333))
            actions[-1] = Controls(throttle=1, boost=True)
            for _ in range(80):
                sim.step(*actions)
                if sim.frame(2 * size - 1).touched:
                    break
            for i in range(2 * size):
                self.assertFalse(sim.frame(i).kickoff)
                self.assertEqual(sim.frame(i).touched, i == 2 * size - 1)
                self.assertEqual(sim.frame(i).time, sim.frame(0).time)
            sim.reset("kickoff")
            self.assertTrue(sim.frame(0).kickoff)
            self.assertFalse(sim.frame(2 * size - 1).touched)

    def test_rejects_unsupported_team_sizes(self):
        for invalid in (0, 4, 2.0, True):
            with self.assertRaises(ValueError):
                Simulation(123, invalid)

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
