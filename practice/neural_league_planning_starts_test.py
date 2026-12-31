"""The planner must get a physical choice before contact or goal."""
import random
from unittest import TestCase

import numpy as np
import RocketSim as rs
import torch

from gpu_observations import _flight
from league_branches import COPIES
from league_memory import SHAPE
from league_planning_starts import SLOTS, build
from simulation import _init_field


class PlanningStarts(TestCase):
    def test_training_includes_recoveries_forward_blocks_and_shot_followers(self):
        # Verify the actual approach after the preparation inputs. An
        # unchallenged shot must still be live when control is handed over.
        _init_field()
        arena = rs.Arena(rs.GameMode.SOCCAR)
        actor = arena.add_car(rs.Team.BLUE)
        shots = []
        for mode in (1, 2, 3):
            probe = build(mode, 12048, "cpu", held_out=False, count=96)
            (state, _), info = probe.prepared
            back, forward, fast, empty, pressure = (set() for _ in range(5))
            for i, kind in enumerate(info.kinds):
                if kind != "defense":
                    continue
                seat = info.actors[i]
                side = seat//mode
                sign = 1-2*side
                row = state[i*COPIES].numpy()
                cars = row[9:].reshape(-1, 19)
                car = cars[seat]
                behind = (cars[:, 1]-row[1])*sign
                gap = np.linalg.norm(cars[:, :2]-row[:2], axis=1)
                for k in np.flatnonzero((gap < 1400.) & (behind > 600.)):
                    self.assertNotEqual(k//mode, side)
                    self.assertLess(sign*cars[k, 4], 0.)
                    pressure.add(side)
                basis = rs.RotMat(*(rs.Vec(*v) for v in car[9:18].reshape(3, 3)))
                actor.set_state(rs.CarState(pos=rs.Vec(*car[:3]), vel=rs.Vec(*car[3:6]),
                                            rot_mat=basis, boost=car[18]))
                arena.ball.set_state(rs.BallState(pos=rs.Vec(*row[:3]), vel=rs.Vec(*row[3:6]),
                                                  ang_vel=rs.Vec(*row[6:9])))
                for u in probe.warmup[i].tolist():
                    actor.set_controls(rs.CarControls(throttle=u[0], steer=u[1]))
                    arena.step(4)
                    me, ball = actor.get_state(), arena.ball.get_state()
                    self.assertGreater(np.linalg.norm(np.subtract(me.pos.as_tuple(), ball.pos.as_tuple())), 300.)
                self.assertTrue(me.is_on_ground)
                if sign*me.rot_mat.forward.y < -.25:
                    back.add(side)
                if sign*me.rot_mat.forward.y > .6:
                    forward.add(side)
                if np.linalg.norm(me.vel.as_tuple()) > 1050.:
                    fast.add(side)
                if me.boost < 1.:
                    empty.add(side)
                shots.append((*ball.pos.as_tuple(), *ball.vel.as_tuple(), *ball.ang_vel.as_tuple()))
            for coverage in (back, forward, fast, pressure):
                self.assertEqual(coverage, {0, 1})
            self.assertTrue(empty)
        _, _, scored = _flight(torch.tensor(shots), torch.arange(61)/30.)
        self.assertTrue(scored.any(-1).all())

    def test_teams_seeds_shapes_and_copies(self):
        host, device = random.getstate(), torch.get_rng_state()
        for mode in (1, 2, 3):
            for held_out in (False, True):
                probe = build(mode, 301, "cpu", held_out=held_out)
                (state, clock), info = probe.prepared
                self.assertIs(probe.held_out, held_out)
                self.assertEqual(state.shape, (8*COPIES, 9+38*mode))
                self.assertEqual(state.dtype, torch.float32)
                self.assertEqual(info.mode, mode)
                self.assertEqual(probe.warmup.shape, (8, 14, 8))
                self.assertTrue((probe.warmup.abs() <= 1).all())
                self.assertEqual(clock.shape, (8*COPIES, 3))
                for kind in ("aerial", "defense"):
                    teams = [seat//mode for seat, name in zip(info.actors, info.kinds) if name == kind]
                    self.assertEqual(sorted(teams), [0, 0, 1, 1])
                memory, previous = probe.seats()
                self.assertEqual(memory.shape, (8*COPIES*2*mode, *SHAPE))
                self.assertEqual(previous.shape, (8*COPIES, 2*mode, 8))
                for data in (memory, previous):
                    self.assertFalse(data.any())
                for data in (state, clock):
                    self.assertTrue(torch.equal(data, data[::COPIES].repeat_interleave(COPIES, 0)))
                same = build(mode, 301, "cpu", held_out=held_out)
                self.assertTrue(torch.equal(state, same.prepared[0][0]))
                for seed, split in ((302, held_out), (301, not held_out)):
                    other = build(mode, seed, "cpu", held_out=split)
                    self.assertTrue((state[:, :3] != other.prepared[0][0][:, :3]).any(-1).all())
        self.assertEqual(host, random.getstate())
        self.assertTrue(torch.equal(device, torch.get_rng_state()))

    def test_valid_rotations_separation_and_no_synthetic_air_poses(self):
        for m in (1, 2, 3):
            probe = build(m, 93, "cpu", held_out=True, count=127)
            x = probe.prepared[0][0][::COPIES]
            self.assertTrue(x.isfinite().all())
            cars = x[:, 9:].reshape(len(x), m*2, 19)
            np.testing.assert_allclose(cars[..., 2].numpy(), 17.)
            self.assertTrue((cars[..., 1].abs() <= 4900).all())
            self.assertTrue(((cars[..., 18] >= 0.) & (cars[..., 18] <= 100.)).all())
            self.assertTrue((x[:, 2] >= 93.).all())
            self.assertTrue((x[:, :2].abs() < 3950.).all())
            forward, right, up = cars[..., 9:18].reshape(len(x), m*2, 3, 3).unbind(-2)
            torch.testing.assert_close(torch.linalg.cross(forward, right), up)
            for i in range(m*2):
                gap = (cars[:, i:i+1, :2]-cars[:, :i, :2]).norm(dim=-1)
                self.assertTrue((gap >= 1749.).all())

    def test_physical_air_intercepts_and_goal_bound_shots(self):
        # Use independent CPU physics, including floor bounces. No car
        # can touch the ball during setup. A defensive miss must concede.
        _init_field()
        arena = rs.Arena(rs.GameMode.SOCCAR)
        actor = arena.add_car(rs.Team.BLUE)
        shots = []
        for mode in (1, 2, 3):
            probe = build(mode, 418, "cpu", held_out=True, count=24)
            (state, _), info = probe.prepared
            for i, kind in enumerate(info.kinds):
                seat = info.actors[i]
                row = state[i*COPIES].numpy()
                car = row[9:].reshape(-1, 19)[seat]
                basis = rs.RotMat(*(rs.Vec(*v) for v in car[9:18].reshape(3, 3)))
                actor.set_state(rs.CarState(pos=rs.Vec(*car[:3]), vel=rs.Vec(*car[3:6]),
                                            rot_mat=basis, boost=car[18]))
                arena.ball.set_state(rs.BallState(pos=rs.Vec(*row[:3]), vel=rs.Vec(*row[3:6]),
                                                  ang_vel=rs.Vec(*row[6:9])))
                for u in probe.warmup[i].tolist():
                    actor.set_controls(rs.CarControls(throttle=u[0], pitch=u[2], jump=bool(u[5]),
                                                      boost=bool(u[6])))
                    arena.step(4)
                    me, ball = actor.get_state(), arena.ball.get_state()
                    separation = np.subtract(me.pos.as_tuple(), ball.pos.as_tuple())
                    self.assertGreater(np.linalg.norm(separation), 500.)
                if kind == "aerial":
                    self.assertFalse(me.is_on_ground)
                    self.assertGreater(me.pos.z, 140.)
                    self.assertGreater(me.vel.z, 260.)
                    self.assertGreater(ball.pos.z, 310.)
                    velocity = np.subtract(me.vel.as_tuple(), ball.vel.as_tuple())
                    self.assertLess(velocity @ separation, 0.)
                    continue
                self.assertTrue(me.is_on_ground)
                sign = 1 if seat < mode else -1
                self.assertLess(me.pos.y*sign, -4000.)
                self.assertLess(ball.vel.y*sign, -1200.)
                shots.append((*ball.pos.as_tuple(), *ball.vel.as_tuple(), *ball.ang_vel.as_tuple()))
                actor.set_controls(rs.CarControls())
                deepest = 0.
                for _ in range(30):
                    arena.step(8)
                    deepest = max(deepest, -sign*arena.ball.get_state().pos.y)
                self.assertGreater(deepest, 5213.)
        self.assertEqual(SLOTS, 14)
        _, _, scored = _flight(torch.tensor(shots), torch.arange(1, 31)/15.)
        self.assertTrue(scored.any(-1).all())
