"""Exercise autonomous self-play inputs without requiring native GPU physics."""
from collections import Counter
from dataclasses import astuple
from math import cos, pi, sin
import unittest

import numpy as np
import torch

from arena import Car, Controls, Frame
from gpu_observations import History, PADS, _contact_cones, _flight, observe, spawn_role
from match_context import Context
from match_forecast import forecast
from match_free_play import _observation
from match_freedom import INPUTS
from match_policy import BASE_WIDTH, WIDTH, goal_lane
from match_rotation import Rotation, SIGNALS
from neural_features import FIELD, V3_WIDTH, V4_WIDTH, V5_WIDTH
from neural_intercept import Intercept
from neural_pressure import read_play


FIELD_OFFSET = BASE_WIDTH + FIELD.start - (V5_WIDTH - V4_WIDTH)


def car_state(car):
    cp, sp = cos(car.pitch), sin(car.pitch)
    cy, sy = cos(car.yaw), sin(car.yaw)
    cr, sr = cos(car.roll), sin(car.roll)
    return (*car.pos, *car.vel, *car.angular, cp*cy, cp*sy, sp,
            -cr*sp*cy-sr*sy, -cr*sp*sy+sr*cy, cp*cr, car.boost, car.grounded,
            True, car.demolished)


def opening(size, device="cpu"):
    state = torch.zeros(2, 2*size, 19, device=device)
    for i in range(2*size):
        x, y = ((-2048, -2560), (2048, -2560), (0, -4608))[i % size]
        d = 1 if i < size else -1
        state[:, i, 0] = x*d
        state[:, i, 1] = y*d
        state[:, i, 10] = d
    state[..., 2] = 17
    state[..., 14:18] = 1
    state[..., 15] = 33
    ball = state.new_zeros((2, 9))
    ball[:, 2] = 93.
    return state, ball, state.new_zeros((2, 34)), state.new_zeros((2, 2*size, 8))


class GPUObservationsTest(unittest.TestCase):
    def test_long_ground_race_plans_rotation_and_pad_choices(self):
        # Reaching this rolling-height ball near the forecast horizon does
        # not require an immediate jump or spending boost on vertical lift.
        pads = tuple((x, y, i >= 28, 0.) for i, (x, y) in enumerate(PADS))
        for size in (1, 2, 3):
            lineup = []
            for i in range(2*size):
                side = int(i >= size)
                d = 1-2*side
                x, y = ((0, -3600), (200, -4300), (3000, -400))[i % size]
                lineup.append(Car(i, side, (d*x, d*y, 17), (0, 800*d, 0), d*pi/2, 15.))
            cars = torch.tensor([[car_state(car) for car in lineup]])
            ball = torch.tensor([[0., 650., 93., 0., 0., 0., 0., 0., 0.]])
            previous = torch.zeros((1, 2*size, 8))
            history = History(cars)
            rows = observe(cars, ball, torch.zeros(1, 34), previous, history=history)
            roles = {}
            frames = [Frame(0., c, tuple(o for o in lineup if o != c), (0., 650., 93.),
                            (0., 0., 0.), flip_available=True, pads=pads, remaining=300.,
                            spin=(0., 0., 0.)) for c in lineup]
            if size > 1:
                for side in (0, 1):
                    first = forecast(frames[side*size])
                    assignments, _ = Rotation().observe(first, goal_lane(first, 1-side), Counter())
                    roles.update(assignments)
            for i, f in enumerate(frames):
                cpu = _observation(f, Context(), roles.get(i), None, None, None, Controls(), None)
                # Traffic around a support pad is approximated. Compare
                # route scores/choices on the first car's unobstructed run.
                stop = -17 if i == 0 else WIDTH+SIGNALS+29
                np.testing.assert_allclose(rows[0, i, :stop].numpy(), cpu[:stop], atol=.02,
                                           err_msg=f"{size}v{size} seat {i}")
            self.assertEqual(rows[0, 0, -29], 1.)  # small pickup on the approach
            if size > 1:
                second = observe(cars, ball, torch.zeros(1, 34), previous, history=history)
                self.assertTrue(second[..., WIDTH+7].all())  # retained leader
                history.reset(torch.tensor([True]))
                fresh = observe(cars, ball, torch.zeros(1, 34), previous, history=history)
                torch.testing.assert_close(rows, fresh)
            else:
                self.assertFalse(rows[..., WIDTH:WIDTH+SIGNALS].any())

    def test_moving_ball_does_not_create_car_progress(self):
        cars, ball, pads, previous = opening(3)
        history = History(cars)
        ball[:, 1] = 250.
        observe(cars, ball, pads, previous, history=history)
        ball[:, 1] += 600.
        rows = observe(cars, ball, pads, previous, history=history)
        end = BASE_WIDTH+V4_WIDTH
        self.assertFalse(rows[..., end-5:end].any())
        self.assertTrue(rows[..., 31].abs().gt(.01).all())

    def test_parity_with_cpu_driver(self):
        cars = [Car(0, 0, (106, -670, 17), (-90, 520, 0), 1.69, 30, angular=(.5, -.1, .8)),
                Car(1, 1, (230, 760, 207), (400, -800, -200), -1.05, 16,
                    grounded=False, pitch=.48, roll=-1.1, angular=(.3, -1., 2.))]
        ball = (390, 410, 300, 170, 160, 330, 2, 1, -.2)
        cooldowns = [i*.075 for i in range(len(PADS))]
        pads = tuple((a, b, i >= 28, cooldowns[i]) for i, (a, b) in enumerate(PADS))
        commands = [Controls(.7, -.6, jump=True, boost=True), Controls(-.4, .55, .77, .65, -.4)]
        rows = observe(torch.tensor([[car_state(c) for c in cars]]), torch.tensor([ball]),
                       torch.tensor([cooldowns]), torch.tensor([[astuple(c) for c in commands]]),
                       scores=torch.tensor([[3, 1]]), remaining=torch.tensor([42.]),
                       touched=torch.tensor([[True, False]]))
        for seat, car in enumerate(cars):
            frame = Frame(0., car, (cars[1-seat],), ball[:3], ball[3:6], (3, 1), not seat,
                          spin=ball[6:], flip_available=True, pads=pads, remaining=42.)
            cpu = _observation(frame, Context(), None, None, None, None, commands[seat], None)
            gpu = rows[0, seat].numpy()
            np.testing.assert_array_equal(gpu[WIDTH:WIDTH+16], cpu[WIDTH:WIDTH+16])
            # Compare the measured channels separately from both forecasters'
            # projected intercepts and tactical estimates.
            for block in (slice(0, 21), slice(26, 69), slice(71, 97),
                          slice(97, BASE_WIDTH+165), slice(BASE_WIDTH+173, BASE_WIDTH+175),
                          slice(BASE_WIDTH+176, BASE_WIDTH+185),
                          slice(FIELD_OFFSET, FIELD_OFFSET+137), slice(-17, None)):
                np.testing.assert_allclose(gpu[block], cpu[block], atol=2e-6, err_msg=str(block))

    def test_kickoff_rank_and_unused_seats(self):
        for size in (1, 2, 3):
            cars, ball, pads, previous = opening(size)
            rank = spawn_role(cars)
            expected = [0] if size == 1 else [1, 0, 2][:size]
            self.assertEqual(rank[0].tolist(), expected*2)
            cars[:, 0, 1] += 600.
            rows = observe(cars, ball, pads, previous, opening=rank)
            self.assertEqual(rows.shape, (2, size*2, INPUTS))
            self.assertTrue(torch.isfinite(rows).all())
            self.assertTrue(rows[..., 13].all())
            torch.testing.assert_close(rows[..., 26], rank*.5)
            self.assertEqual(rows[0, 0, 32:97:13].sum().item(), 2*size-1)
            self.assertFalse(rows[..., WIDTH:-17].any())
            self.assertFalse(rows[..., -8:].any())

    def test_team_symmetry_and_pads(self):
        cars, ball, pads, previous = opening(2)
        pads[0, 28] = 8.
        pads[1, 29] = 8.
        rows = observe(cars, ball, pads, previous)
        slots = rows[..., FIELD_OFFSET+1:FIELD_OFFSET+137].reshape(2, 4, 34, 4)
        torch.testing.assert_close(slots[0, 0], slots[1, 2])
        self.assertEqual((slots[0, 0, :, 2] > 0).sum(), 6)
        index = int(slots[0, 0, :, 3].argmax())
        torch.testing.assert_close(slots[0, 0, index], torch.tensor([-.875, 0., 1., .8]))
        torch.testing.assert_close(rows[0, 0, :32], rows[1, 2, :32])

    def test_shot_and_demolition(self):
        cars, ball, pads, previous = opening(1)
        ball[:, 1], ball[:, 4] = -4700., -1500.
        cars[0, 1, 18] = 1.
        rows = observe(cars, ball, pads, previous)
        self.assertTrue(rows[:, 0, 27].all())
        self.assertFalse(rows[:, 1, 27].any())
        self.assertFalse(rows[0, 1, WIDTH:-17].any())
        self.assertEqual(rows[0, 0, 69], 1.)
        self.assertEqual(rows[0, 0, 70], 1.)
        self.assertFalse(rows[..., FIELD_OFFSET+144:FIELD_OFFSET+165].any())

    def test_contact_cones_match_cpu_for_identical_intercepts(self):
        team = (Car(0, 0, (0, -2500, 17), (0, 50, 0), 1.57, 5.),
                Car(1, 1, (0, -500, 17), (0, -1310, 0), -1.57, 58.))
        pos, vel = (0., -910., 93.), (0., -120., 0.)
        times = (.9, .24)
        race = {i: Intercept(times[i], pos, vel, team[i]) for i in range(2)}
        cars = torch.tensor([[car_state(c) for c in team]])
        paths, risk, cover = _contact_cones(
            cars, torch.tensor([[pos, pos]]), torch.tensor([[vel, vel]]), torch.tensor([times]),
            cars[..., 9:11], torch.eye(2, dtype=torch.bool)[None], torch.tensor([[1., -1.]]),
            torch.tensor([[False]]), torch.tensor([[-.66, .66]]), torch.tensor([[.24, .24]]))
        for i in range(2):
            cpu = read_play(Frame(0., team[i], (team[1-i],), pos, vel), race)
            np.testing.assert_allclose(paths[0, i], cpu.paths, atol=.001)
            self.assertAlmostEqual(float(risk[0, i]), cpu.danger, places=5)
            np.testing.assert_allclose(cover[0, i], cpu.cover[:2] if cpu.cover else (0., 0.), atol=.001)
        self.assertGreater(float(risk[0, 0]), 0.)

    def test_high_power_projections_remain_inside_arena(self):
        balls = torch.tensor([[0., 0., 800., 0., 0., 6000.],
                              [0., 0., 800., 0., 0., -6000.],
                              [3900., 0., 94., 6000., 0., 0.],
                              [1200., 4700., 94., -650., 3100., 0.]])
        paths, valid, goal = _flight(balls, torch.arange(31)/10)
        self.assertTrue(valid.all())
        self.assertFalse(goal.any())
        self.assertTrue((paths[..., 2] >= 93).all())
        self.assertTrue((paths[..., 2] <= 1955).all())
        self.assertTrue((paths[..., 0].abs() <= 4003).all())
        self.assertTrue((paths[..., 1].abs() <= 5027).all())

    def test_history_crosses_ring_boundary_and_resets_only_selected_field(self):
        cars, ball, pads, previous = opening(1)
        history = History(cars)
        ball[:, 1] = 140.
        for _ in range(228):
            rows = observe(cars, ball, pads, previous, history=history)
        start = BASE_WIDTH+V4_WIDTH
        self.assertTrue(rows[..., start:start+72:12].all())
        history.reset(torch.tensor([True, False]))
        ball[:, 1] += 400.
        previous[..., 5] = 1.
        rows = observe(cars, ball, pads, previous, history=history)
        self.assertFalse(rows[0, :, BASE_WIDTH+V3_WIDTH:start+112].any())
        self.assertTrue(rows[1, :, start:start+72:12].all())
        self.assertTrue(rows[1, :, BASE_WIDTH+V3_WIDTH+5].all())
        self.assertFalse(rows[0, :, 30:32].any())
        self.assertTrue(rows[1, :, 31].all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_graph_replay_tracks_dynamic_inputs(self):
        args = opening(3, "cuda")
        history = History(args[0])
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            observe(*args, history=history)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            rows = observe(*args, history=history)
        args[1][:, 4] = 1300
        graph.replay()
        self.assertTrue(torch.isfinite(rows).all())
        self.assertFalse(rows[..., 13].any())
        torch.testing.assert_close(rows[:, 0, 30], torch.full_like(rows[:, 0, 30], 1300/6000))


if __name__ == "__main__":
    unittest.main()
