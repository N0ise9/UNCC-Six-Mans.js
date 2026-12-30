"""Validation must measure a new command, not credit holding yesterday's input."""
from unittest import TestCase
from unittest.mock import patch

import torch

from league_design_lessons import Accuracy, batches
from league_large_accuracy import LargeAccuracy, Validation, held_out
from league_large_lessons import LargeStudent
from match_freedom import INPUTS


class Neutral:
    name = "large"

    def __call__(self, x, history):
        # Always jump and powerslide, never boost. All analog commands neutral.
        raw = x.new_zeros(len(x), 14)
        raw[:, 11] = -1.
        return raw, None


def packets(n):
    f = torch.zeros(n, 58)
    f[:, 0] = torch.arange(n)/30.
    f[:, 1] = 1.
    f[:, 3] = 300.-f[:, 0]
    f[:, 9] = 93.
    cars = f[:, 16:].view(n, 2, 21)
    cars[..., 0] = torch.tensor([500., -700.])
    cars[..., 2] = 17.
    cars[..., 9] = 1.
    return f, cars


class ChangeAccuracy(TestCase):
    def test_aligned_prior_does_not_cross_seats_or_cuts(self):
        f, _ = packets(20)
        for field in (0, 2, 4, 5, 6):
            f[3, field] += 1.
            a = torch.arange(20*2*8).view(20, 2, 8).float()
            data = Validation(None, None, a.flatten(0, 1), None)
            prior = held_out(data, f, a, slice(None)).previous.reshape_as(a)
            self.assertTrue(prior[[0, 3, 4]].isnan().all())
            torch.testing.assert_close(prior[1:3], a[:2])
            torch.testing.assert_close(prior[5:], a[4:-1])
            f[3, field] -= 1.

    def test_changes_and_missing_channels(self):
        prior = torch.zeros(5, 8)
        y = prior.clone()
        y[0, 0], prior[0, 0] = 1., -1.
        y[1, 1], prior[1, 1] = -.75, 0.
        y[2, 1] = .5
        y[3, 0], prior[3, 0] = .9, torch.nan
        y[4, 1], prior[4, 1] = torch.nan, 1.
        y[0, 5:7], prior[1, 5:7] = 1., 1.
        y[2, 5:], prior[2, 5:] = 1., torch.nan
        y[3, 5:], prior[3, 5:] = torch.nan, 1.
        data = Validation(torch.zeros(5, INPUTS), torch.zeros(5, 32, 32), y, prior)
        acc = LargeAccuracy()
        values = acc.measure(Neutral(), data, torch.zeros(3))
        primary = Accuracy().measure(Neutral(), data, torch.zeros(3))
        torch.testing.assert_close(values[:21], primary)
        acc.rows.append(values.tolist())
        change = acc.result()["changes"]
        self.assertEqual(change["axes"], 2)
        self.assertEqual(change["mae"], .875)
        self.assertEqual(change["repeatMae"], 1.375)
        self.assertEqual((change["presses"], change["releases"]), (2, 2))
        self.assertEqual((change["pressRecall"], change["releaseRecall"]), (.5, .5))
        self.assertEqual(change["buttons"]["jump"]["pressRecall"], 1.)
        self.assertEqual(change["buttons"]["boost"]["releaseRecall"], 1.)
        self.assertIsNone(change["buttons"]["handbrake"]["releaseRecall"])
        self.assertIsNone(change["buttons"]["handbrake"]["pressRecall"])

    def test_chunk_boundary_matches_one_pass_with_same_policy_inputs(self):
        f, cars = packets(32)
        cars[13:, 0, 14] = 1.
        cars[14:, 0, 17] = 1.
        ordinary = next(batches(f.numpy(), "cpu", large=True))
        kwargs = dict(large=True, validation=True)
        full = next(batches(f.numpy(), "cpu", **kwargs))
        torch.testing.assert_close(full.x, ordinary.x)
        torch.testing.assert_close(full.history, ordinary.history)
        with patch("league_design_lessons.spans", return_value=[(0, 0, 13), (0, 13, 32)]):
            parts = list(batches(f.numpy(), "cpu", **kwargs))
        validation = LargeAccuracy()
        count = lambda data: validation.measure(Neutral(), data, torch.zeros(3))
        torch.testing.assert_close(count(full), sum(map(count, parts)))
        validation.rows.append(count(full).tolist())
        result = validation.result()["changes"]
        self.assertEqual(result["presses"], 1)
        self.assertEqual(result["axes"], 1)
        self.assertIsNone(result["releaseRecall"])

    def test_checkpoint_window_keeps_primary_and_excludes_unmeasured_changes(self):
        student = LargeStudent("cpu")
        acc = student.validation
        old = [1.]*21
        acc.rows.extend([old]*32)
        self.assertEqual(acc.result(), Accuracy([old]*32).result())
        acc.rows.append([0.]*acc.width)
        self.assertNotIn("changes", acc.result())
        acc.rows.append([0.]*21+[1., .4, 1.]+[0.]*12)
        state = student.state()
        self.assertEqual(len(state["metrics"]), 32)
        restored = LargeStudent("cpu", state).validation
        self.assertEqual(restored.result(), acc.result())
        self.assertEqual(restored.result()["changes"]["games"], 1)
        self.assertEqual(restored.result()["airSamples"], 30)
