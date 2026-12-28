"""Real RocketSim control and scoring boundaries for Phase 2."""
from dataclasses import replace
from math import pi
from unittest import TestCase

import RocketSim as rs

from arena import Controls
from simulation import Simulation, brake_ticks


def moving(speed=1150., size=1):
    sim = Simulation(188, size)
    sim.reset("kickoff")
    for i, car in enumerate(sim._cars):
        car.set_state(rs.CarState(pos=rs.Vec(-1200., -3000.+1000.*i, 17.),
                                  vel=rs.Vec(speed, 0., 0.), is_on_ground=True,
                                  wheels_with_contact=(True,)*4,
                                  rot_mat=rs.Angle(yaw=0.).as_rot_mat()))
    sim._observe()
    sim.brake_slots = (0,)
    return sim


def hold(sim, *actions):
    return sim.step_neural(*actions, refine=lambda tick, frames: actions)


class MatchPhysics(TestCase):
    def test_full_control_cadence_with_current_ball_and_car_frames(self):
        sim = moving()
        start = sim.frame(0).me.pos[0]
        full = Controls(throttle=1.)
        idle = Controls()
        times, forward, pedals = [], [], []

        def refine(tick, frames):
            f, other = frames
            self.assertEqual(tick, len(times)+1)
            self.assertEqual(f.others, (other.me,))
            self.assertEqual(f.me.vel, sim._cars[0].get_state().vel.as_tuple())
            self.assertEqual(f.flip_available, sim._cars[0].get_state().has_flip_or_jump())
            self.assertEqual(f.ball, sim._arena.ball.get_state().pos.as_tuple())
            self.assertEqual(f.pads, ())
            times.append(f.time)
            forward.append(f.me.pos[0])
            pedals.append(sim._inputs[0].throttle)
            return (idle if tick < 4 else full, idle)

        self.assertFalse(sim.step_neural(full, idle, refine=refine))
        self.assertEqual(times, [i/120 for i in range(1, 8)])
        self.assertTrue(all(b > a for a, b in zip([start]+forward, forward)))
        self.assertEqual(pedals, [1., 0., 0., 0., 1., 1., 1.])
        self.assertEqual(sim.frame(0).time, 1/15)
        self.assertTrue(sim.neural_frame(0).pads)

    def test_fractional_brake_strength_both_directions_and_slot_isolation(self):
        for sign in (1., -1.):
            sim = moving(1150.*sign, size=3)
            sim.brake_slots = (0, 1, 2, 3, 4)
            pedals = (0., .25, .5, .75, 1., .25)
            hold(sim, *(Controls(throttle=-sign*x) for x in pedals))
            self.assertEqual(sim.brake_requests, [0, 8, 8, 8, 0, 0])
            self.assertEqual(sim.brake_ticks, [0, 2, 4, 6, 0, 0])
            speeds = [sim.frame(i).me.vel[0]*sign for i in range(6)]
            self.assertTrue(all(a > b > 0 for a, b in zip(speeds, speeds[1:5])), speeds)
            # The last car is outside brake_slots and uses native braking.
            self.assertEqual(speeds[4], speeds[5])
            hold(sim, *([Controls()] * 6))
            self.assertEqual(sim.brake_requests, [0]*6)
            self.assertEqual(sim.brake_ticks, [0]*6)

    def test_changing_pedal_during_window_and_reset_discards_residue(self):
        sim = moving()
        light, hard, coast = Controls(throttle=-.25), Controls(throttle=-.75), Controls()
        sim.step_neural(light, coast, refine=lambda i, f: (light if i < 4 else hard, coast))
        self.assertEqual((sim.brake_requests[0], sim.brake_ticks[0]), (8, 4))
        small = Controls(throttle=-.025)
        pulses = []
        for _ in range(3):
            hold(sim, small, coast)
            pulses.append(sim.brake_ticks[0])
        self.assertEqual(pulses, [0, 0, 1])
        self.assertNotEqual(sim._brake_remainder[0], 0)
        sim.reset("kickoff")
        self.assertEqual(sim._brake_remainder, {})
        self.assertEqual(sim.brake_slots, ())
        self.assertEqual(sim.brake_requests, [0, 0])
        self.assertEqual(sim.brake_ticks, [0, 0])

    def test_jump_boost_slide_and_coast_interrupt_partial_braking(self):
        brake = Controls(throttle=-.04)
        for stop in (Controls(), replace(brake, jump=True), replace(brake, boost=True),
                     replace(brake, handbrake=True), Controls(throttle=.5)):
            sim = moving()
            hold(sim, brake, Controls())
            self.assertTrue(sim._brake_remainder[0])
            hold(sim, stop, Controls())
            self.assertEqual(sim.brake_requests[0], 0)
            self.assertFalse(sim._brake_remainder.get(0))

    def test_native_proportional_reverse_and_crossing_zero(self):
        self.assertEqual(brake_ticks(-.25, 25., .4, window=1), (1, 0.))
        self.assertEqual(brake_ticks(-.25, 26., window=1), (0, .25))
        for sign in (1., -1.):
            speeds = []
            for pressure in (.1, .25, .5, 1.):
                sim = moving(0)
                hold(sim, Controls(throttle=-sign*pressure), Controls())
                self.assertEqual(sim.brake_requests[0], 0)
                speeds.append(-sign*sim.frame(0).me.vel[0])
            self.assertTrue(all(0 < a < b for a, b in zip(speeds, speeds[1:])), speeds)
            sim = moving(300*sign)
            for _ in range(12):
                hold(sim, Controls(throttle=-sign*.5), Controls())
            self.assertLess(sim.frame(0).me.vel[0]*sign, 0)
            self.assertEqual(sim.brake_requests[0], 0)

    def test_touch_aggregates_and_disappears_after_window(self):
        sim = Simulation(88, 2, reference=True)
        sim.reset("kickoff")
        sim._cars[3].set_state(rs.CarState(
            pos=rs.Vec(0, 155, 17), vel=rs.Vec(0, -1200, 0),
            rot_mat=rs.Angle(yaw=-pi/2).as_rot_mat()))
        sim._observe()
        seen = []
        idle = [Controls()] * 4

        def track(tick, frames):
            seen.append(frames[3].touched)
            return idle

        self.assertFalse(sim.step_neural(*idle, refine=track))
        self.assertTrue(any(seen))
        self.assertEqual(seen, sorted(seen))
        self.assertEqual([sim.frame(i).touched for i in range(4)], [False]*3+[True])
        self.assertFalse(sim.frame(3).kickoff)
        self.assertFalse(hold(sim, *idle))
        self.assertFalse(any(sim.frame(i).touched for i in range(4)))

    def test_recovery_receives_the_applied_command_per_physics_tick(self):
        sim = moving()
        samples = []

        class Probe:
            def recovery_tick(self, car, action, wheels):
                samples.append((car.pos, action.steer))

        def controls(i):
            return Controls(steer=i/8), Controls()

        sim.step_neural(*controls(0), recovery=Probe(), refine=lambda tick, f: controls(tick))
        self.assertEqual([x[1] for x in samples], [i/8 for i in range(8)])
        self.assertEqual(samples[-1][0], sim.frame(0).me.pos)

    def test_score_ends_on_exact_physics_tick(self):
        for sign in (1., -1.):
            for y, expected in ((5200, 1), (5160, 3), (5050, 7), (5030, 8)):
                sim = moving()
                sim._arena.ball.set_state(rs.BallState(
                    pos=rs.Vec(0, sign*y, 100), vel=rs.Vec(0, sign*3000, 0)))
                commands = [Controls(throttle=-.25), Controls()]
                seen = []
                self.assertTrue(sim.step_neural(*commands, refine=lambda i, f: seen.append(i) or commands))
                self.assertEqual(seen, list(range(1, expected)))
                self.assertEqual(sim.brake_requests[0], expected)
                self.assertEqual(sim.frame(0).time, expected/120)
                self.assertEqual(sim.frame(0).scores, (1, 0) if sign > 0 else (0, 1))
                with self.assertRaises(RuntimeError):
                    hold(sim, *commands)
