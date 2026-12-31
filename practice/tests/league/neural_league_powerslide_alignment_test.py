"""Keep measured powerslides with their steering interval in replay lessons."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

import league_design_lessons as lessons
import league_intent as intent
import league_large_targets as sequence
import league_world_data
from league_imitation import BASE_WIDTH, V3_WIDTH, FORECAST
from league_large_cpu import INPUTS
from league_play_targets import LABELS, WIDTH
from league_retention import Retention
from tests.league.neural_league_replay_features_test import game
from tests.league.neural_league_retention_test import game as retained


SLIDE = BASE_WIDTH+V3_WIDTH+7


class PowerslideAlignment(TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_joint_turn_tap_hold_and_release_use_the_same_command_in_every_lesson(self):
        frames, cars = game(1, 96)
        frames[:, 6] = 0.
        cars[..., [15, 18]] = 0.
        cars[4:7, 1, 2] = 105.
        baseline = next(lessons.batches(frames, "cpu", large=True))
        # A two-packet slide, and a one-packet pre-landing tap on the other car.
        cars[6:8, 0, 15] = cars[6:8, 0, 18] = 1.
        cars[6:8, 0, 12] = 1.
        cars[7, 1, 15], cars[7, 1, 18] = -.5, 1.
        original = frames.copy()
        data = next(lessons.batches(frames, "cpu", large=True))
        check = next(lessons.batches(frames, "cpu", large=True, validation=True))
        old = next(lessons.batches(frames, "cpu"))
        self.assertEqual(old.actions[10, 7], 0.)
        self.assertEqual(old.actions[12, 7], 1.)
        self.assertEqual(data.actions[10:16:2, 7].tolist(), [1., 1., 0.])
        self.assertEqual(data.actions[10:16:2, 1].tolist(), [1., 1., 0.])
        self.assertEqual(data.actions[11:17:2, 7].tolist(), [0., 1., 0.])
        self.assertEqual(data.actions[13, 1], -.5)
        self.assertTrue(data.actions[-2:, 7].isnan().all())
        torch.testing.assert_close(check.actions, data.actions, equal_nan=True)
        torch.testing.assert_close(data.play[:, -3:], check.previous[:, 5:], equal_nan=True)
        self.assertEqual(check.previous[10:18:2, 7].tolist(), [0., 1., 1., 0.])
        self.assertEqual(data.x[10:18:2, -10].tolist(), [0., 1., 1., 0.])
        # The midpoint receives the tap, while the older main history stays released.
        self.assertEqual(data.x[15, -10], 1.)
        self.assertEqual(data.x[15, SLIDE], -1.)
        torch.testing.assert_close(data.x[:10], baseline.x[:10])
        torch.testing.assert_close(data.x[10], baseline.x[10])
        torch.testing.assert_close(data.history[:11], baseline.history[:11])
        # At t=2, the 100 ms horizon includes action 5, not packet 6.
        self.assertEqual(data.play[4, LABELS+WIDTH+7], 1.)
        self.assertEqual(check.plans[4, 2], 1.)
        self.assertEqual(check.plans[10, 5], 1.)
        # The world model gets the same command at t=5, with no second shift.
        world = league_world_data.replay(data, frames, 0)
        self.assertEqual(world.actions[0, 5, [1, 7]].tolist(), [1., 1.])
        np.testing.assert_array_equal(frames, original)

    def test_no_wrapping_cut_or_missing_flag_creates_a_false_press(self):
        frames, cars = game(3, 48)
        frames[:, 6] = 0.
        frames[20:, 4] = 1.
        frames[28:32, 6] = 1.
        frames[36:, 0] += .05
        cars[..., 18] = 1.
        cars[10, 0, 18] = np.nan
        cars[14, 0, 18] = .5
        whole = next(lessons.batches(frames, "cpu", large=True, validation=True))
        for i in (0, 10, 14, 20, 24, 28, 32, 36):
            self.assertEqual(whole.x[i*6, -10], 0.)
            self.assertEqual(whole.x[i*6, SLIDE], 0.)
            self.assertTrue(whole.previous[i*6, 7].isnan())
            if i:
                self.assertTrue(whole.actions[(i-1)*6, 7].isnan())
        self.assertEqual(whole.x[11*6, -10], 1.)
        self.assertEqual(whole.x[11*6, SLIDE], 0.)
        self.assertEqual(whole.actions[9*6+1, 7], 1.)
        with patch.object(lessons, "spans", return_value=[(0, 0, 7), (0, 7, len(frames))]):
            parts = list(lessons.batches(frames, "cpu", large=True, validation=True))
        for key in ("actions", "previous", "x", "history", "plans"):
            combined = torch.cat([getattr(part, key) for part in parts])
            torch.testing.assert_close(combined, getattr(whole, key), equal_nan=True)

    def test_only_obsolete_slide_history_targets_and_forecasts_are_masked_once(self):
        bank = Retention()
        sample = retained(1)
        sample.x[:, [-10, SLIDE]] = 1.
        sample.actions[:, 7] = 1.
        bank.observe(sample, 2, "pro", 1)
        old = dict(bank.state(), version=4)
        _, original_x, original_y = old["banks"]["pro", 2]["recent"][0][1]
        migrated = Retention(old)
        migrated.observe(sample, 2, "pro", 2)
        first, second = Retention(migrated.state()).state()["banks"]["pro", 2]["recent"]
        x, labels = first[1][1:]
        expected_x = original_x.clone()
        expected_x[:, [INPUTS-10, SLIDE]] = 0.
        expected_y = original_y.clone()
        start = 8+FORECAST+LABELS+WIDTH
        plan = start+sequence.WIDTH
        sequence_cols = [start+8*i+7 for i in range(len(sequence.HORIZONS))]
        intent_cols = [plan+i*6+j for i in range(len(intent.HORIZONS)) for j in (2, 5)]
        expected_y[:, [7, -1, *sequence_cols, *intent_cols]] = torch.nan
        torch.testing.assert_close(x, expected_x)
        torch.testing.assert_close(labels, expected_y, equal_nan=True)
        self.assertTrue(original_x[:, INPUTS-10].eq(1.).all())
        self.assertTrue(original_y[:, 7].eq(1.).all())
        self.assertTrue(second[1][1][:, INPUTS-10].eq(1.).all())
        self.assertTrue(second[1][2][:, 7].eq(1.).all())
