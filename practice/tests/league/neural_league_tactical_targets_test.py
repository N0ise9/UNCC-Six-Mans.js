"""Only observed outcomes can supervise the longer advisory forecasts."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import numpy as np
import torch

from league_design_cpu import ENTITIES, PRESENT
from league_replay_features import encode
from league_world_data import replay, sim
from tests.league.neural_league_world_data_test import recorded, rollout


def setup(mode=2):
    frames, cars, batch = recorded(193, mode)
    cars[..., 0] = 1100.+np.arange(2*mode)*300.
    cars[..., 1] = -1000.+np.arange(2*mode)*400.
    return frames, cars, batch


def simulate(mode=2, copies=1):
    frames, _, _ = setup(mode)
    x = encode(frames, "cpu")
    rows = rollout(96, 2*mode*copies)
    for t, row in enumerate(rows):
        rows[t] = row._replace(x=x[2*t].repeat(copies, 1))
        rows[t].x[:, 14] = 0.
    return rows


def labels(rows, *, mode=2, **kwargs):
    capture = {}
    data = sim(rows, mode, capture=capture, **kwargs)
    assert capture["tactics"].shape == (len(data.x), 4, 13)
    return capture["tactics"]


class TacticalTargets(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_distinct_contacts_keep_relative_team_and_mask_uncertain_events(self):
        rows = simulate()
        for t in (1, 2, 3):
            rows[t].x[0, 14] = 1.
        rows[30].x[1, 14] = 1.
        rows[31].x[2, 14] = 1.
        y = labels(rows)
        self.assertEqual(y[0, :, 6:8].tolist(), [[1., 0.]]+[[1., 2.]]*3)
        self.assertEqual(y[1, :, 7].tolist(), [0., 1., 1., 1.])
        self.assertEqual(y[2, :, 6:8].tolist(), [[3., 0.]]+[[3., 3.]]*3)
        # The opening touch predates this origin. Continuing it isn't a new hit.
        self.assertEqual(y[4, :, 6:8].tolist(), [[0., 0.]]+[[2., 3.]]*3)
        rows[30].x[3, 14] = 1.
        uncertain = labels(rows)
        self.assertTrue(uncertain[0, 1:, 7].isnan().all())
        self.assertTrue(uncertain[0, :, 6].eq(1.).all())
        self.assertTrue(uncertain[4, 1:, 6:8].isnan().all())
        self.assertTrue(uncertain[4, 1:, :6].isfinite().all())
        rows[11].x[0, 14] = 1.
        self.assertEqual(labels(rows)[0, :, 7].tolist(), [1.]*4)

    def test_sustained_control_requires_contact_no_rival_and_no_reacquisition_by_proximity(self):
        rows = simulate()
        for t, row in enumerate(rows):
            if 11 <= t < 29 or t >= 31:
                row.x[1, :3] = torch.tensor([0., 0., 180./2050.])
            if t >= 55:
                row.x[2, :3] = torch.tensor([0., 0., 180./2050.])
        for t in (12, 42, 57):
            rows[t].x[1, 14] = 1.
        y = labels(rows)
        self.assertEqual(y[0, :, 8].tolist(), [1., 0., 1., 0.])
        self.assertEqual(y[2, :, 8].tolist(), [2., 0., 2., 0.])
        rows[12].x[1, 14] = 0.
        rows[14].x[1, 14] = 1.
        self.assertEqual(labels(rows)[0, 0, 8], 0)
        rows[13].x[1, 14] = 1.
        self.assertEqual(labels(rows)[0, 0, 8], 1)

    def test_scores_follow_first_actual_goal_from_each_side_even_at_a_deadline(self):
        rows = simulate(copies=2)
        events = torch.zeros(len(rows), 2)
        events[14, 0], events[15, 1], events[28, 0] = 1., -1., -1.
        y = labels(rows, goals=list(events))
        self.assertEqual(y[0, :, 9].tolist(), [1.]*4)
        self.assertEqual(y[2, :, 9].tolist(), [2.]*4)
        self.assertEqual(y[4, :, 9].tolist(), [0., 2., 2., 2.])
        self.assertEqual(y[6, :, 9].tolist(), [0., 1., 1., 1.])
        self.assertTrue(y[0, :, :9].isnan().all())
        self.assertTrue(y[4, 1:, 10:].isnan().all())
        # The second play starts cleanly after a score at the end of tick 14.
        self.assertEqual(y[15*8, :, 9].tolist(), [2.]*4)
        self.assertTrue(labels(rows)[..., 9].isnan().all())
        with self.assertRaises(ValueError):
            labels(rows, goals=events[:-1])

    def test_grouped_goals_require_a_complete_prefix_and_never_cross_a_reset(self):
        rows = simulate(copies=4)
        info = SimpleNamespace(mode=2, actors=(0,))
        events = torch.zeros(len(rows), 4)
        events[2, 0] = 1.
        events[50, 1:] = 1.
        rows[21].terminal[4] = True
        rows[32].active[9] = False
        y = labels(rows, info=info, goals=events)
        self.assertTrue(y[0].isnan().all())
        self.assertTrue(y[1, 1:].isnan().all())
        self.assertTrue(y[2, 2:].isnan().all())
        self.assertTrue(y[3, :3, :6].isfinite().all())
        self.assertEqual(y[3, :, 9].tolist(), [0., 0., 0., 1.])
        self.assertTrue(y[3, 3, :9].isnan().all())
        short = labels(rows[:31], info=info, goals=events[:31])
        self.assertTrue(short[:, 2:].isnan().all())
        events[29, 3] = 1.
        short = labels(rows[:30], info=info, goals=events[:30])
        self.assertTrue(short[:, 2:].isnan().all())
        self.assertEqual(short[3, 1, 9], 1.)
        self.assertEqual(short[2, 1, 9], 0.)

    def test_replay_offsets_are_in_3d_and_future_changes_cannot_alter_inputs(self):
        frames, cars, batch = setup()
        batch.x = encode(frames, "cpu").flatten(0, 1)
        before = replay(batch, frames, 0, limit=1024)
        cars[120:, :, :3] += (230., -230., 46.)
        frames[120:, 7:10] += (600., -300., 120.)
        frames[120:, 10] += 300.
        cars[120, 1, :3] = (600., -280., 310.)
        capture = {}
        after = replay(batch, frames, 0, capture=capture, limit=1024)
        for a, b in zip(before[:3], after[:3]):
            torch.testing.assert_close(a[:4], b[:4], equal_nan=True)
        y = capture["tactics"]
        self.assertEqual(y[0, :, 6].tolist(), [0., 0., 0., 2.])
        self.assertTrue(y[..., 9].isnan().all())
        self.assertTrue(y[0, :3, :6].eq(0.).all())
        torch.testing.assert_close(y[0, 3, :6], torch.tensor([.1, -.1, .02, .1, -.05, .02]))
        torch.testing.assert_close(y[2, 3, :6], torch.tensor([-.1, .1, .02, -.1, .05, .02]))
        # A goal observed after the replay's missing interval has no known time.
        frames[61:, 4] += 1.
        replay(batch, frames, 0, capture=capture, limit=1024)
        self.assertTrue(capture["tactics"][0, :2, :6].isfinite().all())
        self.assertTrue(capture["tactics"][0, 2:].isnan().all())
        frames[:, 2] = np.arange(len(frames))
        replay(batch, frames, 0, capture=capture)
        self.assertEqual(capture["tactics"].shape, (0, 4, 13))

    def test_replay_ambiguous_hit_cannot_create_a_possession_negative(self):
        frames, cars, batch = setup()
        cars[20:, 0, :3] = [0., 100., 200.]
        cars[20, 1, :3] = [0., -80., 200.]
        frames[20:, 10] = 300.
        batch.x = encode(frames, "cpu").flatten(0, 1)
        capture = {}
        replay(batch, frames, 0, capture=capture, limit=1024)
        self.assertTrue(capture["tactics"][0, :, 6:9].isnan().all())
        self.assertTrue(capture["tactics"][0, :, :6].isfinite().all())
        frames[37:, 10] = 0.
        replay(batch, frames, 0, capture=capture, limit=1024)
        self.assertTrue(capture["tactics"][0, 1:, 8].eq(1.).all())

    @skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_grouped_four_second_labels_match_gpu_on_all_seats(self):
        rows = simulate(mode=3, copies=4)
        events = torch.zeros(len(rows), 4)
        events[54, 1] = -1.
        rows[5].x[3, 14] = 1.
        rows[12].x[0, 14] = 1.
        rows[41].terminal[12] = True
        info = SimpleNamespace(mode=3, actors=(3,))
        actual = [row._replace(**{k: v.cuda() for k, v in row._asdict().items()}) for row in rows]
        y = labels(rows, mode=3, info=info, goals=events)
        gpu = labels(actual, mode=3, info=info, goals=events.cuda())
        torch.testing.assert_close(y, gpu.cpu(), equal_nan=True)

    def test_opponent_reaction_uses_own_motion_and_original_slots(self):
        for mode in (1, 2, 3):
            rows = simulate(mode)
            for t, row in enumerate(rows):
                if t >= 1:
                    row.x[0, ENTITIES[3:]] = row.x[0, ENTITIES[3:]].flip(0)
                if t >= 15:
                    row.x[mode, 0] += 200./4100.
                if t >= 30:
                    row.x[mode, 0] -= 200./4100.
                if t >= 40:
                    row.x[0, 15] += 500./8200.
            y = labels(rows, mode=mode)
            # Only the first orange car moved. Its token may be in any slot.
            self.assertEqual((y[0, 0, 10:] == 1.).sum(), 1)
            self.assertEqual((y[0, 1, 10:] == 2.).sum(), 1)
            self.assertEqual(y[0, 0, 10:].isfinite().sum(), mode)
            self.assertEqual(y[0, 2:, 10:].nan_to_num().sum(), 0.)
            rows[0].x[0, ENTITIES[3:, PRESENT]] = 0.
            self.assertTrue(labels(rows, mode=mode)[0, :, 10:].isnan().all())
