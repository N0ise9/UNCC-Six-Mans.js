"""Behavior proxies, horizon masks and pre/post-contact coordinate checks."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import numpy as np
import torch

from league_design_cpu import ENTITIES, PRESENT
from league_interaction_targets import _lines
from league_replay_features import encode
from league_world_data import replay, sim
from tests.league.neural_league_world_cars_test import timeline
from tests.league.neural_league_world_data_test import rollout


def scene(first=6):
    frames, cars, batch = timeline(2)
    frames[:, 7:13] = (0., 0., 100., 180., 0., 0.)
    frames[first:, 10:13] = (0., -3000., 0.)
    cars[..., 1] = (-2000., -1000., 1800., 150.)
    cars[..., 3:6] = 0.
    cars[:, 3, 0] = 0.
    cars[:, 3, 4] = -600.
    cars[:, 3, 6:10] = np.array((0., 0., -1., 1.))/np.sqrt(2.)
    batch.x = encode(frames, "cpu").flatten(0, 1)
    return frames, cars, batch


def sim_rows(batch):
    rows = rollout()
    for tick, row in enumerate(rows):
        x = batch.x[8*tick:8*tick+4].clone()
        x[:, 14] = 0.
        rows[tick] = row._replace(x=x)
    rows[3].x[3, 14] = 1.
    return rows


def recorded(frames, batch):
    capture = {}
    replay(batch, frames, 0, capture=capture)
    return capture["interactions"]


def simulated(rows):
    capture = {}
    sim(rows, 2, capture=capture)
    return capture["interactions"]


class InteractionTargets(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_first_hitter_slot_precontact_axes_and_velocities_use_observer_frame(self):
        frames, cars, batch = scene()
        # Change both post-hit car orientation and velocity, then the ball
        # velocity again. Only the first hit's outgoing velocity should count.
        cars[6:, 3, 6:10] = (1., 0., 0., 0.)
        cars[6:, 3, 4] = 1200.
        frames[15:, 10:13] = (2000., 0., 0.)
        y = recorded(frames, batch)
        self.assertEqual(y.shape[1:], (6, 3, 24))
        for observer in range(4):
            row = y[observer]
            live = torch.cat((torch.ones(1), batch.x[observer, ENTITIES[1:, PRESENT]])).bool()
            self.assertTrue(row[~live].isnan().all())
            self.assertTrue(row[live, :, :6].isfinite().all())
            self.assertEqual(row[live, :, 5].sum(0).tolist(), [1.]*3)
            slot = int(row[:, 0, 5].nan_to_num().argmax())
            self.assertEqual(slot == 0, observer == 3)
            self.assertEqual(slot >= 3, observer < 2)
            self.assertTrue((row[slot, :, 1] == 1).all())
            self.assertTrue((row[live, :, 2] == 0).all())
            self.assertTrue(row[..., 6:][row[..., 5] != 1].isnan().all())
            expected = torch.tensor([[0., -.5, 0.], [0., -600./2300., 0.],
                                     [0., -1., 0.], [0., 0., 1.],
                                     [0., -150./520., 83./520.], [.03, 0., 0.]])
            if observer >= 2:
                expected[:, :2] *= -1.
            torch.testing.assert_close(row[slot, :, 6:], expected.flatten().expand(3, -1))

    def test_masks_after_cut_unidentified_hitters_unknown_rotation_and_no_touch(self):
        frames, cars, batch = scene(first=18)
        frames[36:, 4] += 1.
        y = recorded(frames, batch)
        self.assertEqual(y[3, 0, :, 5].nan_to_num(-1.).tolist(), [0., 1., -1.])
        self.assertTrue(y[3, 0, 0, 6:].isnan().all())
        self.assertTrue(y[:4, :, 2].isnan().all())
        cars[17, 3, 6:10] = 0.
        batch.x[0, ENTITIES[3:, PRESENT]] = 0.
        masked = recorded(frames, batch)
        self.assertTrue(masked[0, :, 1].isnan().all())
        self.assertEqual(masked[3, 0, 1, 5], 1.)
        self.assertTrue(masked[3, 0, 1, 12:18].isnan().all())
        cars[18, 1, :3] = (20., 0., 17.)
        ambiguous = recorded(frames, batch)
        self.assertTrue(ambiguous[:4, :, 1:].isnan().all())
        torch.testing.assert_close(ambiguous[3, :, 0], y[3, :, 0], equal_nan=True)
        frames[:, 2] = np.arange(len(frames))
        self.assertEqual(recorded(frames, batch).shape, (0, 6, 3, 24))

    def test_shot_and_receiver_lines_use_3d_height_direction_and_team(self):
        ball = torch.tensor([[0., 0., 100., 0., 3200., 0.],
                             [0., 0., 100., 0., 3200., 1200.],
                             [0., 0., 100., 1600., 0., 0.],
                             [0., 0., 100., 1600., 0., 0.],
                             [0., 0., 100., 1600., 0., 0.],
                             [0., 0., 100., 1600., 0., 1200.]])
        cars = torch.zeros(6, 4, 6)
        cars[:, 1, :3] = torch.tensor([1200., -600., 17.])
        cars[:, 1, 4] = 800.
        cars[3, 1, 4] = -800.  # moving away
        cars[4, [1, 2]] = cars[4, [2, 1]]  # only the opponent can receive
        shots, passes = _lines(cars, ball, torch.zeros(6, dtype=torch.long),
                               torch.tensor([1., 1., -1., -1.]))
        self.assertEqual(shots.tolist(), [True]+[False]*5)
        self.assertEqual(passes.tolist(), [False, False, True, False, False, False])

    def test_challenge_withdraw_and_rotation_depend_on_actual_motion_and_teammate(self):
        frames, cars, batch = timeline(2)
        frames[:, 9] = 100.
        cars[..., 0] = (0., 150., 0., 900.)
        cars[..., 1] = (-1300., -250., 900., 1600.)
        cars[:16, 0, 1] = np.linspace(-1300., -500., 16)
        cars[15:31, 0, 1] = np.linspace(-500., -1000., 16)
        batch.x = encode(frames, "cpu").flatten(0, 1)
        y = recorded(frames, batch)
        self.assertEqual(y[0, 0, 1, :6].tolist(), [1., 0., 0., 1., 0., 0.])
        self.assertEqual(y[1, 0, 1, 0], 0.)  # stationary next to the ball
        cars[15:31, 0, 1] = np.linspace(-500., -1750., 16)
        self.assertEqual(recorded(frames, batch)[0, 0, 1, 4], 1.)
        cars[:, 1, 1] = -2300.
        self.assertEqual(recorded(frames, batch)[0, 0, 1, 4], 0.)
        cars[:, 2, 1] = 2300.
        self.assertEqual(recorded(frames, batch)[0, 0, 1, [0, 3]].tolist(), [0., 0.])

    def test_sim_and_replay_agree_on_contact_and_ambiguous_or_missing_labels(self):
        frames, _, batch = scene()
        rows = sim_rows(batch)
        torch.testing.assert_close(simulated(rows), recorded(frames, batch)[:4], equal_nan=True)
        rows[3].x[1, 14] = 1.
        self.assertTrue(simulated(rows).isnan().all())
        rows[3].x[1, 14] = 0.
        rows[7].terminal[0] = True
        y = simulated(rows)
        self.assertEqual(y[3, 0, 0, 5], 1.)
        self.assertTrue(y[:, :, 1:].isnan().all())
        self.assertEqual(simulated(rows[:3]).shape, (0, 6, 3, 24))

    @skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_gpu_matches_cpu(self):
        frames, _, batch = scene()
        gpu = SimpleNamespace(**{k: v.cuda() for k, v in vars(batch).items()})
        rows = sim_rows(batch)
        gpu_rows = [type(row)(*(v.cuda() for v in row)) for row in rows]
        torch.testing.assert_close(recorded(frames, batch), recorded(frames, gpu).cpu(), equal_nan=True)
        torch.testing.assert_close(simulated(rows), simulated(gpu_rows).cpu(), equal_nan=True)
