"""Training origins, their physics and the opportunities given to the driver."""
from math import atan2, hypot, pi
import random
from unittest import TestCase

import numpy as np
import RocketSim as rs
import torch

from gpu_observations import _flight
from league_branches import COPIES
from league_skill_schedule import SKILLS
from league_skill_starts import build
from simulation import _init_field


def _intercept(car, ball):
    # Independent feasibility control for the test only. Estimate arrival
    # from measured speed and steer at the future crossing without boost.
    dx, dy = ball.pos.x-car.pos.x, ball.pos.y-car.pos.y
    speed = hypot(car.vel.x, car.vel.y)
    for k in range(1, 36):
        t = k*.06
        x, y = dx+ball.vel.x*t, dy+ball.vel.y*t
        if hypot(x, y) < speed*t+430.*t*t+70.:
            break
    forward = car.rot_mat.forward
    turn = (atan2(y, x)-atan2(forward.y, forward.x)+pi) % (2*pi)-pi
    return rs.CarControls(throttle=1., steer=max(-1., min(1., 3.5*turn)))


class SkillStarts(TestCase):
    def test_seeded_matched_fields_preserve_training_rng_and_vary_seats(self):
        host, device = random.getstate(), torch.get_rng_state()
        for mode in (1, 2, 3):
            kinds = SKILLS*2
            (state, clock), info = build(mode, 73, "cpu", kinds)
            self.assertIs(info.held_out, False)
            self.assertEqual((info.mode, info.kinds), (mode, kinds))
            self.assertEqual(state.shape, (len(kinds)*COPIES, 9+38*mode))
            self.assertEqual(clock.shape, (len(kinds)*COPIES, 3))
            for v, repeated, changed in zip((state, clock), build(mode, 73, "cpu", kinds)[0],
                                             build(mode, 74, "cpu", kinds)[0]):
                self.assertTrue(torch.equal(v, repeated))
                self.assertTrue((v != changed).any(1).all())
                self.assertTrue(torch.equal(v, v[::COPIES].repeat_interleave(COPIES, 0)))
                self.assertTrue(v.is_contiguous() and v.dtype == torch.float32)
            for kind in SKILLS:
                seats = [seat for k, seat in zip(kinds, info.actors) if k == kind]
                self.assertEqual({seat//mode for seat in seats}, {0, 1})
            self.assertEqual({a for seed in range(4) for a in build(mode, seed, "cpu", kinds)[1].actors},
                             set(range(2*mode)))
        self.assertEqual(random.getstate(), host)
        self.assertTrue(torch.equal(torch.get_rng_state(), device))

    def test_legal_grounded_imports_and_distinct_training_tasks(self):
        heights = set()
        for mode in (1, 2, 3):
            for seed in range(10):
                (batch, clocks), info = build(mode, seed, "cpu", SKILLS*2)
                self.assertTrue((clocks[:, 0] > 8).all())
                state = batch[::COPIES].numpy()
                self.assertTrue(np.isfinite(state).all())
                self.assertTrue((state[:, 2] >= 93.).all() and (state[:, 2] < 1950.).all())
                cars = state[:, 9:].reshape(len(state), -1, 19)
                self.assertTrue((cars[..., 2] == 17.).all())
                self.assertTrue(((cars[..., 18] >= 0.) & (cars[..., 18] <= 100.)).all())
                self.assertTrue((np.abs(cars[..., :2]).sum(-1) < 7800.).all())
                self.assertTrue((np.abs(cars[..., :2]) < [3890., 4920.]).all())
                self.assertTrue((np.linalg.norm(cars[..., :2]-state[:, None, :2], axis=-1) > 230.).all())
                i, j = np.triu_indices(2*mode, 1)
                self.assertTrue((np.linalg.norm(cars[:, i, :2]-cars[:, j, :2], axis=-1) > 180.).all())
                np.testing.assert_allclose(np.cross(cars[..., 9:12], cars[..., 12:15]),
                                           cars[..., 15:18], atol=1e-6)
                for row, team, seat, kind in zip(state, cars, info.actors, info.kinds):
                    car, sign = team[seat], 1-2*(seat//mode)
                    delta = row[:2]-car[:2]
                    heading = delta @ car[9:11]/np.linalg.norm(delta)
                    if kind == "recovery":
                        self.assertLess(heading, -.75)
                    elif kind == "powerslide":
                        self.assertLess(heading, -.09)
                        self.assertGreater(np.linalg.norm(car[3:5]), 1000.)
                    elif kind == "boost":
                        self.assertGreater(heading, .90)
                        self.assertTrue(0. < car[18] < 32.)
                        rivals = np.arange(2*mode)//mode != seat//mode
                        distance = np.linalg.norm(team[rivals, :2]-row[:2], axis=1)
                        self.assertTrue((distance <= 1.23*np.linalg.norm(delta)).any())
                    elif kind == "aerial":
                        heights.add(np.sign(row[5]))
                        t = np.arange(.85, 1.4, .02)
                        offset = delta+row[3:5]*(-np.expm1(-.03*t[:, None])/.03)
                        height = row[2]+row[5]*t-325.*t*t
                        advance = offset @ car[9:11] - np.linalg.norm(car[3:5])*t
                        self.assertTrue(((height > 300.) & (height < 750.) &
                                         (advance > 100.*t*t) & (advance < 430.*t*t)).any())
                    elif kind == "attack":
                        self.assertGreater(heading, .8)
                        self.assertGreater(sign*row[1], 1300.)
                        self.assertGreater(sign*delta[1], 0.)
        self.assertEqual(heights, {-1, 1})

    def test_turns_can_clear_upfield_with_both_fast_and_delayed_pressure(self):
        for kind in ("recovery", "powerslide"):
            forward, delayed = [], []
            for seed in range(6):
                (state, _), info = build(1, seed, "cpu", (kind,)*16)
                for row, seat in zip(state[::COPIES].numpy(), info.actors):
                    car, rival = row[9:].reshape(2, 19)[[seat, 1-seat]]
                    forward.append((row[1]-car[1])*(1-2*seat) > 0.)
                    delayed.append(np.linalg.norm(rival[:2]-row[:2]) >= 2700.
                                   and np.linalg.norm(rival[3:5]) <= 450.)
            self.assertGreater(np.mean(forward), .70)
            self.assertLess(np.mean(forward), 1.)
            self.assertGreater(np.mean(delayed), .5)
            self.assertLess(np.mean(delayed), .95)

    def test_goal_bound_reachable_shots_and_active_rebound_pressure(self):
        _init_field()
        empty, field = rs.Arena(rs.GameMode.SOCCAR), rs.Arena(rs.GameMode.SOCCAR)
        actor = field.add_car(rs.Team.BLUE)
        shots, variations = [], set()
        reached = idle_hits = 0
        for mode in (1, 2, 3):
            (batch, _), info = build(mode, 1097, "cpu", ("defense",)*16)
            for row, seat in zip(batch[::COPIES].numpy(), info.actors):
                sign = 1-2*(seat//mode)
                team = row[9:].reshape(-1, 19)
                car = team[seat]
                self.assertLess(sign*car[1], sign*row[1])
                rival = team[np.arange(2*mode)//mode != seat//mode]
                gap = np.linalg.norm(rival[:, :2]-row[:2], axis=1)
                self.assertTrue(((gap < 1420.) & (sign*(rival[:, 1]-row[1]) > 600.) &
                                 (sign*rival[:, 4] < 0.)).any())
                shots.append(row[:9])
                variations.add((row[2] > 100., abs(row[4]) > 2550.))
                ball = rs.BallState(pos=rs.Vec(*row[:3]), vel=rs.Vec(*row[3:6]), ang_vel=rs.Vec(*row[6:9]))
                empty.ball.set_state(ball)
                for _ in range(39):
                    empty.step(8)
                    if -sign*empty.ball.get_state().pos.y >= 5213.:
                        break
                else:
                    self.fail("Uncontested shot missed goal")
                basis = rs.RotMat(*(rs.Vec(*v) for v in car[9:18].reshape(3, 3)))
                for drive in (False, True):
                    field.ball.set_state(ball)
                    actor.set_state(rs.CarState(pos=rs.Vec(*car[:3]), vel=rs.Vec(*car[3:6]),
                                               rot_mat=basis, boost=car[18], is_on_ground=True,
                                               wheels_with_contact=(True,)*4))
                    for _ in range(39):
                        actor.set_controls(_intercept(actor.get_state(), field.ball.get_state())
                                           if drive else rs.CarControls())
                        field.step(8)
                        if actor.get_state().ball_hit_info.is_valid:
                            reached += int(drive)
                            idle_hits += int(not drive)
                            break
                        if -sign*field.ball.get_state().pos.y >= 5213.:
                            break
        _, _, scored = _flight(torch.tensor(np.asarray(shots)), torch.arange(41)/15.)
        self.assertTrue(scored.any(-1).all())
        self.assertEqual(len(variations), 4)
        self.assertEqual(idle_hits, 0)
        self.assertGreaterEqual(reached, .8*len(shots))

    def test_invalid_requests(self):
        for mode, seed, kinds in ((0, 1, SKILLS), (1, -1, SKILLS), (2, 0, ()), (3, 4, ("unknown",)),
                                  (1, 1, ("attack",)*17)):
            with self.assertRaises(ValueError):
                build(mode, seed, "cpu", kinds)
