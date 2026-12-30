"""Pinned progress tests are reproducible, balanced and never training data."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

import league_progress_replay as progress
from league_large_accuracy import LargeAccuracy


def game(mode, i):
    f = np.zeros((960, 16+42*mode), np.float32)
    f[:, 0] = np.arange(len(f))/10.
    f[:100, 0] = np.arange(100)/30.
    f[:, 1] = mode
    f[:, 3] = 300.-f[:, 0]
    f[:, 9] = 93.
    cars = f[:, 16:].reshape(len(f), 2*mode, 21)
    cars[..., 0] = np.arange(2*mode)*500.+i
    cars[..., 2] = 17.
    cars[..., 9] = 1.
    cars[5:8, :, 17] = 1.
    return f


def entry(i):
    return {}, f"{10*i:08x}"+"a"*56, "elite", bytes([i])


class Neutral(torch.nn.Module):
    plan = True

    def forward(self, x, history, *, planning):
        if self.training or torch.is_grad_enabled() or not planning:
            raise AssertionError("Expected evaluation only")
        torch.rand(())  # Verify even a stochastic forward cannot advance trainer RNG.
        return x.new_zeros(len(x), 14), None, x.new_zeros(len(x), 48)


class ProgressReplays(TestCase):
    def setUp(self):
        self.entries = [entry(i) for i in range(9)]
        self.frames = {bytes([i]): game(1+i%3, i) for i in range(9)}
        self.reader = self.enterContext(patch.object(progress, "DecoderPool"))
        self.decode = self.reader.return_value.__enter__.return_value.decode
        self.decode.side_effect = self.frames.get
        self.stream = self.enterContext(patch.object(
            progress, "stream", side_effect=lambda home: (e for e in self.entries)))

    def test_duplicate_pov_training_games_and_short_clips_do_not_fill_slots(self):
        self.frames[b"x"] = game(1, 99)[:300]
        self.entries[:0] = [({}, "00000001"+"a"*56, "elite", b"private"),
                             (*entry(50)[:3], b"x"), entry(0), entry(98)]
        bench = progress.ReplayBenchmark(None)
        bench.load()
        self.assertEqual([p[:64] for p in bench.keys], [entry(i)[1] for i in range(9)])
        self.assertNotIn(b"private", [call.args[0] for call in self.decode.call_args_list])
        self.entries.reverse()
        restored = progress.ReplayBenchmark(None, bench.keys)
        restored.load()
        self.assertEqual(restored.keys, bench.keys)
        self.assertEqual([f[0, 16] for f in restored._frames], list(range(9)))
        self.assertEqual(self.stream.call_count, 2)
        restored.load()
        self.assertEqual(self.stream.call_count, 2)

    def test_pinned_games_cannot_be_silently_replaced(self):
        bench = progress.ReplayBenchmark(None)
        bench.load()
        self.frames[b"\x00"] = game(1, 45)
        self.frames[b"\x09"] = game(1, 9)
        self.entries.append(entry(9))
        restored = progress.ReplayBenchmark(None, bench.keys)
        with self.assertRaises(FileNotFoundError):
            restored.load()
        self.assertFalse(restored._frames)
        self.entries.append((*entry(0)[:3], b"original"))
        self.frames[b"original"] = game(1, 0)
        restored.load()
        self.assertEqual(restored.keys, bench.keys)
        with patch.object(progress, "_SCHEMA", b"new-target-version"):
            with self.assertRaises(FileNotFoundError):
                progress.ReplayBenchmark(None, bench.keys).load()

    def test_rate_checks_exclude_all_permanent_games_and_alternate_recordings(self):
        permanent = progress.ReplayBenchmark(None)
        permanent.load()
        self.entries.append((*entry(0)[:3], b"other"))
        self.frames[b"other"] = game(1, 35)
        dev = progress.ReplayBenchmark(None, exclude=permanent.keys)
        with self.assertRaises(FileNotFoundError):
            dev.load()
        for i in range(9, 18):
            self.entries.append(entry(i))
            self.frames[bytes([i])] = game(1+i%3, i)
        dev.load()
        self.assertFalse({p[:64] for p in permanent.keys} & {p[:64] for p in dev.keys})
        with self.assertRaises(ValueError):
            progress.ReplayBenchmark(None, permanent.keys, exclude=permanent.keys)

    def test_bad_checkpoints_and_partial_panels_fail_closed(self):
        bench = progress.ReplayBenchmark(None)
        bench.load()
        for bad in ("malformed", bench.keys[1], "00000001"+bench.keys[0][8:]):
            with self.assertRaises(ValueError):
                progress.ReplayBenchmark(None, [bad]+bench.keys[1:])
        self.entries.pop()
        with self.assertRaises(FileNotFoundError):
            progress.ReplayBenchmark(None).load()
        self.entries.append(entry(8))
        with patch.object(progress, "_MAX_SCAN", 8):
            with self.assertRaises(FileNotFoundError):
                progress.ReplayBenchmark(None).load()

    def test_scoring_uses_all_seats_and_does_not_change_live_state(self):
        bench = progress.ReplayBenchmark(None)
        student = SimpleNamespace(model=Neutral(), bias=torch.zeros(3), validation=LargeAccuracy())
        student.model.frozen = torch.nn.Identity().eval()
        seed = torch.get_rng_state()
        with patch("league_design_lessons.spans", return_value=[(0, 0, 5), (0, 5, 80)]):
            first = bench.measure(student, None)
            self.assertEqual(first, bench.measure(student, None))
        self.assertTrue(student.model.training)
        self.assertFalse(student.model.frozen.training)
        self.assertEqual(len(student.validation.rows), 0)
        self.assertTrue(torch.equal(seed, torch.get_rng_state()))
        self.assertEqual(first["planning"]["games"], 9)
        self.assertEqual(first["planning"]["timing"]["boost"]["presses"], 36)
        self.assertEqual(self.stream.call_count, 1)
        student.model.eval()
        with patch.object(progress, "batches", side_effect=ValueError):
            with self.assertRaises(ValueError):
                bench.measure(student, None)
        self.assertFalse(student.model.training)
