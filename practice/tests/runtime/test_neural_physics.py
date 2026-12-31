from dataclasses import replace
from math import pi
from random import Random
from unittest import TestCase

import RocketSim as rs

from arena import Controls
from simulation import Simulation


class NeuralPhysicsTests(TestCase):
    def compare(self, slow, fast, actions):
        touched = [False] * len(actions)
        for n in range(1, 5):
            goal = slow.step(*actions)
            for i in range(len(actions)):
                touched[i] |= slow.frame(i).touched
            if goal:
                break
        self.assertEqual(fast.step_neural(*actions), goal)
        self.assertEqual(slow._arena.tick_count, fast._arena.tick_count)
        self.assertEqual(slow._last_contact, fast._last_contact)
        for i, hit in enumerate(touched):
            self.assertEqual(fast.frame(i), replace(slow.frame(i), touched=hit))
            self.assertEqual(fast.neural_frame(i), replace(slow.neural_frame(i), touched=hit))
        return n

    def test_held_actions_match_four_individual_steps_in_all_modes(self):
        rng = Random(718)
        for size in (1, 2, 3):
            slow, fast = (Simulation(827, size, reference=True) for _ in range(2))
            for drill in ("kickoff", "attack", "defend", "midfield"):
                slow.reset(drill)
                fast.reset(drill)
                for _ in range(12):
                    actions = [Controls(*(rng.choice((-1., -.5, 0., .5, 1.)) for _ in range(5)),
                                        *(rng.choice((True, False)) for _ in range(3))) for _ in range(2 * size)]
                    self.compare(slow, fast, actions)
                    if any(fast.frame(0).scores):
                        break

    def test_each_contact_survives_the_window_but_is_not_credited_twice(self):
        for slot in range(6):
            slow, fast = (Simulation(88, 3, reference=True) for _ in range(2))
            side = 1 if slot % 2 == 0 else -1
            for gap in (155, 180, 200, 220):
                for sim in (slow, fast):
                    sim.reset("kickoff")
                    sim._cars[slot].set_state(rs.CarState(
                        pos=rs.Vec(0, -side * gap, 17), vel=rs.Vec(0, side * 1200, 0),
                        rot_mat=rs.Angle(yaw=side * pi / 2).as_rot_mat()))
                self.compare(slow, fast, [Controls()] * 6)
                self.assertEqual([i for i in range(6) if fast.frame(i).touched], [slot])
                self.assertFalse(fast.frame(0).kickoff)
                self.compare(slow, fast, [Controls()] * 6)
                self.assertFalse(any(fast.frame(i).touched for i in range(6)))

    def test_two_players_can_touch_at_the_same_kickoff(self):
        sim = Simulation(123, 2, reference=True)
        sim.reset("kickoff")
        for i, side in [(0, 1), (3, -1)]:
            sim._cars[i].set_state(rs.CarState(
                pos=rs.Vec(0, -side * 155, 17), vel=rs.Vec(0, side * 1200, 0),
                rot_mat=rs.Angle(yaw=side * pi / 2).as_rot_mat()))
        self.assertFalse(sim.step_neural(*[Controls()] * 4))
        self.assertEqual([i for i in range(4) if sim.frame(i).touched], [0, 3])
        sim.reset("kickoff")
        self.assertTrue(sim.frame(0).kickoff)
        self.assertFalse(any(sim.frame(i).touched for i in range(4)))

    def test_goal_exits_at_the_correct_pair_of_ticks_and_requires_reset(self):
        idle = [Controls()] * 4
        for side in (1, -1):
            slow, fast = (Simulation(417, 2) for _ in range(2))
            for steps, y in enumerate((5200, 5160, 5100, 5050), 1):
                for sim in (slow, fast):
                    sim.reset("midfield")
                    sim._arena.ball.set_state(rs.BallState(
                        pos=rs.Vec(0, side * y, 100), vel=rs.Vec(0, side * 3000, 0)))
                self.assertEqual(self.compare(slow, fast, idle), steps)
                self.assertEqual(fast.frame(0).time, steps / 60)
                self.assertEqual(fast.frame(0).scores, (1, 0) if side == 1 else (0, 1))
                with self.assertRaises(RuntimeError):
                    fast.step_neural(*idle)

    def test_dynamic_spin_and_pad_timers_refresh_on_ticks_observations_and_same_tick_resets(self):
        sim = Simulation(54, 2)
        sim.reset("kickoff")

        def read():
            frame = sim.neural_frame(0, 100)
            other = sim.neural_frame(1, 98)
            self.assertEqual((frame.remaining, other.remaining), (100, 98))
            self.assertIs(frame.pads, other.pads)
            self.assertIs(frame.spin, other.spin)
            self.assertEqual(frame.spin, sim._arena.ball.get_state().ang_vel.as_tuple())
            self.assertEqual(frame.pads, tuple((*p.get_pos().as_tuple()[:2], p.is_big, p.get_state().cooldown)
                                               for p in sim._arena.get_boost_pads()))
            return frame

        start = read()
        sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, 0, 250), ang_vel=rs.Vec(1, 2, 3)))
        pad = sim._arena.get_boost_pads()[0]
        state = pad.get_state()
        state.cooldown, state.is_active = 3.5, False
        pad.set_state(state)
        sim._observe()
        changed = read()
        self.assertEqual(start.time, changed.time)
        self.assertNotEqual(start.spin, changed.spin)
        self.assertEqual(changed.pads[0][-1], 3.5)
        sim.step_neural(*[Controls()] * 4)
        self.assertLess(read().pads[0][-1], 3.5)
        sim.reset("attack")
        self.assertEqual(read().pads[0][-1], 0.)
        sim.reset("kickoff")
        self.assertEqual(read().spin, start.spin)

    def test_invalid_action_count_does_not_move_the_simulation(self):
        sim = Simulation(28, 2)
        with self.assertRaises(RuntimeError):
            sim.step_neural(*[Controls()] * 4)
        sim.reset("attack")
        start = sim.frame(0)
        for count in (0, 2, 3, 5):
            with self.assertRaises(ValueError):
                sim.step_neural(*[Controls()] * count)
        self.assertEqual(sim.frame(0), start)
