"""Causal jump history for the large replay learner."""
from unittest import TestCase
from unittest.mock import patch

import torch

import league_design_lessons as lessons
from league_imitation import BASE_WIDTH, V3_WIDTH
from league_replay_features import encode
from tests.league.neural_league_replay_mechanics_test import sample


RECENT = BASE_WIDTH + V3_WIDTH


def example(size, tick, vertical=False):
    rows, cars = sample(n=16, size=size)
    cars[8:, 0, 20] = 0.
    cars[8:, 0, 3] = 0.
    if vertical:
        cars[tick:, 0, 19] = 1.
        cars[tick:, 0, 5] += 255.
    else:
        cars[tick:, 0, 20] = 1.
        cars[tick:, 0, 3] = 650.
    return rows, cars


def batch(rows, **options):
    return next(lessons.batches(rows.numpy(), "cpu", large=True, **options))


class JumpHistory(TestCase):
    def test_observe_only_the_measured_launch_and_its_known_release(self):
        for held in (1, 2, 3):
            with self.subTest(held=held):
                rows, cars = example(2, 9)
                cars[3+held:, 0, 16] = 0.
                data = batch(rows, validation=True)
                x = data.x[::4]
                self.assertEqual(x[2:4+held, -12].tolist(), [0., *([1.]*held), 0.])
                torch.testing.assert_close(x[2:4+held, -12], data.previous[2*4:(4+held)*4:4, 5])
                self.assertEqual(x[3, RECENT+5], -1.)
                self.assertEqual(x[4, RECENT+5], -1. if held == 1 else 1.)
                # No future release is needed to recognize the launch now.
                cars[3:, 0, 16] = 1.
                open_hold = batch(rows)
                benchmark = batch(rows, validation=True)
                torch.testing.assert_close(open_hold.x[:(3+held)*4], data.x[:(3+held)*4])
                torch.testing.assert_close(open_hold.x, benchmark.x)
                # An unresolved pulse still appears in the causal history.
                # Keep the original wait/press pair for validation only.
                self.assertEqual(benchmark.actions[2*4:4*4:4, 5].tolist(), [0., 1.])
                self.assertTrue(open_hold.actions[2*4:4*4:4, 5].isnan().all())
                self.assertEqual(open_hold.actions[4*4, 5], 1.)
                self.assertEqual(data.actions[2*4, 5], 1.)

    def test_unknown_or_interrupted_first_hold_cannot_imply_release(self):
        for column, value in ((2, 2), (16+16, torch.nan), (16+20, 1)):
            rows, _ = example(1, 9)
            rows[6, column] = value
            x = encode(rows.numpy(), "cpu", align_jumps=True)
            prior = encode(rows.numpy(), "cpu")
            torch.testing.assert_close(x[6:9, 0, -12], prior[6:9, 0, -12])

    def test_press_is_seen_once_after_motion_and_flip_is_spent(self):
        for size in (1, 2, 3):
            for tick in (8, 9):
                with self.subTest(mode=size, tick=tick):
                    rows, cars = example(size, tick, vertical=tick == 9)
                    old = rows.clone()
                    seats = 2*size
                    data = batch(rows)
                    validation = batch(rows, validation=True)
                    x = data.x[::seats]
                    torch.testing.assert_close(data.x, validation.x)
                    torch.testing.assert_close(data.history, validation.history)
                    torch.testing.assert_close(rows, old)
                    self.assertEqual(x[tick-1:tick+2, -12].tolist(), [0., 1., 0.])
                    self.assertEqual(validation.previous[tick*seats, 5], 1.)
                    self.assertEqual(data.actions[tick*seats, 5], 0.)
                    self.assertEqual(data.play[tick*seats, -3], 1.)
                    self.assertEqual(x[tick-1:tick+2, 12].tolist(), [1., 0., 0.])
                    torch.testing.assert_close(x[:, 12], x[:, -9])
                    self.assertFalse(data.x[1::seats, -12].any())
                    # A midpoint sees new controls and flip availability but
                    # preserves its owner's signed command and detailed pose.
                    for t in range(8, 13):
                        owner = t - t % 2
                        self.assertEqual(x[t, RECENT+5], 2*x[owner, -12]-1)
                        self.assertEqual(x[t, BASE_WIDTH+6], x[owner, 12])
                    self.assertAlmostEqual(float(x[8, RECENT+11]), (2 if tick == 8 else -4)/15)
                    self.assertAlmostEqual(float(x[10, RECENT+11]), (-2 if tick == 8 else -6)/15)
                    # Store the main tick in the next decision's motion history.
                    self.assertEqual(data.history[10*seats, 31, 12], x[8, 12])
                    self.assertEqual(data.history[12*seats, 31, 12], 0.)
                    legacy = next(lessons.batches(rows.numpy(), "cpu"))
                    self.assertEqual(legacy.x[tick*seats, -12], 0.)
                    self.assertEqual(legacy.x[(tick+1)*seats, -12], 1.)

    def test_cuts_ambiguous_flags_and_missing_motion_keep_original_prior(self):
        for column, value in ((2, 2), (4, 1), (6, 1), (8, 700), (16+3, 0),
                              (16+19, 1), (16+20, torch.nan), (16+16, torch.nan)):
            with self.subTest(column=column):
                rows, cars = example(1, 8)
                cars[3, 0, 5] = 0.  # no measured launch
                rows[8, column] = value
                legacy = encode(rows.numpy(), "cpu")
                aligned = encode(rows.numpy(), "cpu", align_jumps=True)
                torch.testing.assert_close(aligned, legacy)

    def test_truncating_the_future_never_changes_an_input_or_memory(self):
        rows, _ = example(2, 9)
        full = batch(rows)
        for n in (3, 4, 6, 8, 9, 10, 11):
            # Includes an incomplete first pulse and a second press whose
            # target changes once the next packet supplies the impulse.
            prefix = batch(rows[:n])
            self.assertEqual(len(prefix.x), n*4)
            torch.testing.assert_close(prefix.x, full.x[:n*4])
            torch.testing.assert_close(prefix.history, full.history[:n*4])
        self.assertNotEqual(batch(rows[:9]).actions[-4, 5], full.actions[8*4, 5])
        with patch.object(lessons, "spans", return_value=[(0, 0, 9), (0, 9, len(rows))]):
            parts = list(lessons.batches(rows.numpy(), "cpu", large=True))
        torch.testing.assert_close(torch.cat([p.x for p in parts]), full.x)
        torch.testing.assert_close(torch.cat([p.history for p in parts]), full.history)
