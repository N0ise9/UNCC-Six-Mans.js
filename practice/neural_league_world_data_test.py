"""Alignment, discontinuity masks and outcome isolation for the training model."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import numpy as np
import torch

from league_branches import Branches
from league_design_sim import Step
from league_fuel import DEMO
from league_world_data import replay, sim


def recorded(n=96, mode=2):
    count = 2*mode
    frames = np.zeros((n, 16+count*21), np.float32)
    frames[:, 0] = np.arange(n)/30
    frames[:, 1] = mode
    frames[:, 9] = 300.
    cars = frames[:, 16:].reshape(n, count, 21)
    cars[..., 0] = 1000.+np.arange(count)*300.
    cars[..., 2] = 17.
    cars[..., 9] = 1.
    cars[..., 13] = 55.
    x = torch.zeros(n*count, DEMO+1)
    x[:, 0] = torch.arange(len(x))
    a = torch.zeros(len(x), 8)
    a[:, 0] = x[:, 0]/1000.
    batch = SimpleNamespace(x=x, history=x[:, None, :2].clone(), actions=a)
    return frames, cars, batch


def rollout(n=31, seats=4):
    rows = []
    for t in range(n):
        x = torch.zeros(seats, 22)
        x[:, 21] = torch.arange(seats)+t*seats
        x[:, 2] = 17./2050.
        x[:, 10] = .55
        x[:, 17] = 283./2050.
        active = torch.ones(seats, dtype=torch.bool)
        a = torch.zeros(seats, 8)
        a[:, 0] = x[:, 21]/1000.
        rows.append(Step(x, x.clone(), x[:, None, 21:].clone(), a, -a, torch.zeros(seats),
                         torch.zeros(seats), torch.zeros(seats), active, active.clone(), ~active))
    return rows


class Native(TestCase):
    def test_first_hit_ending_kickoff_teaches_physics_without_crossing_a_cut(self):
        from league_reconstruction import _links
        from match_freedom import INPUTS
        frames, cars, batch = recorded()
        batch.x = torch.nn.functional.pad(batch.x, (0, INPUTS-batch.x.shape[1]))
        frames[:12, 6] = 1.
        frames[12:, 10] = 750.
        cars[12, 0, :3] = [0., 100., 200.]
        self.assertFalse(_links(torch.tensor(frames))[11].item())
        labels = {}
        result = replay(batch, frames, 0, capture=labels)
        self.assertEqual(result.touch[:4].tolist(), [[k]*3 for k in (1, 2, 3, 3)])
        self.assertEqual(labels["impact"][0, :, 0].tolist(), [1., 1., 1.])
        self.assertAlmostEqual(float(result.motion[0, 0, 10]), .125)
        # A contested kickoff still teaches the actual path, never a guessed hitter.
        cars[12, 2, :3] = [0., -100., 200.]
        result = replay(batch, frames, 0)
        self.assertEqual(result.touch[0].tolist(), [-1]*3)
        self.assertTrue(result.motion[0].isfinite().all())
        for column in (0, 2, 4, 5, None):
            with self.subTest(column=column):
                changed = frames.copy()
                if column is None:
                    batch.x[12*4, DEMO] = 1.
                else:
                    changed[12:, column] += 1.
                self.assertGreaterEqual(replay(batch, changed, 0).x[0, 0].item(), 12*4)

    def test_physical_changes_use_each_teams_frame_and_boost_unknown_stays_unknown(self):
        frames, cars, batch = recorded()
        cars[12:, :, :6] += (230., -115., 46., -69., 460., 23.)
        cars[12:, :, 13] += 25.
        cars[12, 1, 13] = np.nan
        frames[12:, 7:13] += (600., -300., 120., -120., 30., 60.)
        result = replay(batch, frames, 0)
        expect = torch.tensor([.1, -.05, .02, -.03, .2, .01, .25, .1, -.05, .02, -.02, .005, .01])
        torch.testing.assert_close(result.motion[0], expect.expand(3, 13))
        expect[[0, 1, 3, 4, 7, 8, 10, 11]] *= -1
        torch.testing.assert_close(result.motion[2, 0], expect)
        self.assertTrue(result.motion[1, 0, 6].isnan())
        self.assertEqual(result.motion[1, 1, 6], .25)

    def test_native_timestamps_actions_stay_with_seat_and_before_prefix_end(self):
        frames, cars, batch = recorded()
        frames[:, 0] = np.arange(len(frames))/50.
        batch.actions[3*4+1, 2] = torch.nan
        batch.actions[10*4:] = -1.
        result = replay(batch, frames, 0)
        slots = torch.tensor((0, 2, 3, 5, 7, 8))*4+1
        torch.testing.assert_close(result.actions[1], batch.actions[slots], equal_nan=True)
        batch.actions[10*4:] = .75
        frames[20:, 7] += 300.
        changed = replay(batch, frames, 0)
        self.assertTrue(changed.motion[1].ne(result.motion[1]).any())
        for a, b in zip(changed[:3], result[:3]):
            torch.testing.assert_close(a[1], b[1], equal_nan=True)

    def test_strict_event_window_and_first_ambiguous_contact(self):
        frames, cars, batch = recorded()
        # Ignore the exact prefix endpoint. A single car reaches the ball
        # at 400 ms. Later contacts by other players do not replace it.
        frames[6:, 10] += 310.
        cars[6, 3, :3] = [0., 100., 200.]
        for i in (12, 16):
            frames[i:, 10] -= 300.
            cars[i, int(i != 12), :3] = [0., 100., 200.]
        result = replay(batch, frames, 0)
        self.assertEqual(result.touch[:4].tolist(), [[k]*3 for k in (1, 2, 3, 3)])
        cars[12, 2, :3] = [0., -100., 200.]
        result = replay(batch, frames, 0)
        self.assertEqual(result.touch[0].tolist(), [-1]*3)
        self.assertTrue(result.motion[0].isfinite().all())
        self.assertEqual(result.touch[8*4].tolist(), [2, 2, 2])

    def test_chunk_offset_and_end_cannot_supply_a_later_target(self):
        frames, _, batch = recorded()
        chunk = SimpleNamespace(**{k: v[24:24+30*4] for k, v in vars(batch).items()})
        result = replay(chunk, frames, 24)
        self.assertEqual(result.x[0, 0], 24)
        self.assertTrue(result.motion[:, 1:].isnan().all())
        self.assertTrue((result.touch[:, 1:] == -1).all())
        self.assertEqual(len(result.x), 18*4)
        with self.assertRaises(ValueError):
            replay(chunk, frames, 23)

    def test_gaps_demolitions_and_scores_block_only_crossing_windows(self):
        frames, _, batch = recorded()
        for column in (0, 2, 4, 5, 6, None):
            with self.subTest(column=column):
                changed = frames.copy()
                batch.x[:, DEMO] = 0.
                if column is None:
                    batch.x[20*4+3, DEMO] = 1.
                else:
                    changed[20:, column] += 1.
                result = replay(batch, changed, 0)
                self.assertEqual(result.touch[0].tolist(), [0, -1, -1])
                self.assertTrue(result.motion[0, 1:].isnan().all())
                self.assertTrue(result.motion[-4, 0].isfinite().all())
        frames[:, 2] = np.arange(len(frames))
        self.assertEqual(len(replay(batch, frames, 0).x), 0)


class Simulated(TestCase):
    def test_clamping_refinement_and_absolute_ball_motion_from_relative_inputs(self):
        rows = rollout()
        rows[0].a[0, :2] = torch.tensor([1.35, -1.24])
        rows[1].refined[0] = False
        rows[3].a[0, 0] = 1.
        # The ball moves 150 units and the car 230, so relative x falls by 80.
        rows[6].x[0, :4] += torch.tensor([230./4100, 0., 0., .25])
        rows[6].x[0, 10] += .25
        rows[6].x[0, 15] -= 80./8200
        rows[6].x[0, 18] = -.7
        result = sim(rows, 2)
        self.assertEqual(result.actions[0, 0, :2].tolist(), [1., -1.])
        torch.testing.assert_close(result.actions[0, 2], result.actions[0, 3])
        torch.testing.assert_close(result.actions[0, -1], rows[2].b[0])
        torch.testing.assert_close(result.motion[0, 0], torch.tensor(
            [.1, 0., 0., .25, 0., 0., .25, .025, 0., 0., -.7, 0., 0.]))

    def test_sim_first_contact_masks_contested_contacts_and_confines_to_own_field(self):
        rows = rollout(seats=12)
        rows[3].x[0, 14] = 1.
        rows[7].x[4, 14] = 1.
        rows[9].x[1, 14] = 1.
        rows[4].x[[7, 10], 14] = 1.
        result = sim(rows, 3)
        self.assertEqual(result.touch[:6].tolist(), [[0, k, k] for k in (3, 3, 3, 2, 1, 2)])
        self.assertTrue((result.touch[6:] == -1).all())

    def test_branch_copies_keep_order_and_mask_resets_or_demos_without_dropping_rows(self):
        rows = rollout(seats=32)
        info = Branches(2, (3, 1), (10, 20), ("jump", "air"), (True, False))
        rows[6].terminal[0] = True
        rows[8].x[4:8, 13] = 1.
        rows[1].active[11] = False
        rows[3].x[12:16, 13] = 1.
        result = sim(rows, 2, info, limit=1)
        self.assertEqual(result.x[:, 21].tolist(), [3, 7, 11, 15, 17, 21, 25, 29])
        self.assertEqual(result.touch[:4].tolist(), [[0, -1, -1]]*2+[[-1]*3]*2)
        self.assertTrue(result.motion[2:4].isnan().all())
        self.assertTrue(result.actions[2:4].isnan().all())
        self.assertTrue(result.motion[4:].isfinite().all())

    def test_regulation_sampling_tracks_history_and_does_not_advance_rng(self):
        rows = rollout(n=96, seats=36)
        state = torch.random.get_rng_state()
        for limit in (4, 36, 132, 1024, 4096):
            result = sim(rows, 3, limit=limit)
            self.assertEqual(len(result.x), min(66*36, limit))
            torch.testing.assert_close(result.past[:, 0, 0], result.x[:, 21])
            torch.testing.assert_close(result.actions[:, 0, 0], (result.x[:, 21]/1000.).clamp_max(1.))
            self.assertEqual(result.x[:, 21].unique().numel(), len(result.x))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))

    @skipUnless(torch.cuda.is_available(), "GPU required")
    def test_gpu_replay_and_simulator_match_cpu(self):
        frames, _, batch = recorded()
        rows = rollout(n=96, seats=18)
        gpu = SimpleNamespace(**{k: v.cuda() for k, v in vars(batch).items()})
        gpu_rows = [Step(*(v.cuda() for v in row)) for row in rows]
        for cpu, cuda in ((sim(rows, 3), sim(gpu_rows, 3)),
                          (replay(batch, frames, 0), replay(gpu, frames, 0))):
            torch.testing.assert_close(tuple(cpu), tuple(a.cpu() for a in cuda), equal_nan=True)
