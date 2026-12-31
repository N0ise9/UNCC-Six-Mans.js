"""Fixed diagnostic scenarios, all-seat cue masking and paired comparisons."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import neural_transfer_probe as probe
import neural_watch as watch
from neural_features import VERSION
from neural_live import SHAPES


class TransferTests(TestCase):
    def export(self, folder, name, generation):
        data = {k: np.zeros(shape, np.float32) for k, shape in SHAPES.items() if shape}
        for axis, choice in enumerate((2, 1, 1, 1, 1, 0, 0, 0)):
            data["actor.bias"][axis * 3 + choice] = 1
        path = folder / name
        np.savez(path, **data, version=np.int64(VERSION), generation=np.int64(generation))
        return path

    def test_stable_fixtures_outside_training_seed_range(self):
        starts = [probe.fixture(skill, size, i)
                  for skill in probe.DEFAULT_SKILLS for size in (2, 3) for i in range(10)]
        self.assertEqual(len({seed for seed, _ in starts}), len(starts))
        self.assertTrue(all(seed > 2**112 for seed, _ in starts))
        self.assertEqual([level for _, level in starts[:10]], list(probe.LEVELS) * 2)

    def test_same_physics_and_weights_without_cues_on_every_seat(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            path = self.export(folder, "candidate.npz", 5)
            before = path.read_bytes()
            starts = []

            def play(skill, size, start, weights, **kw):
                starts.append((watch._snapshot(start[0]), start[-1].getstate(), weights))
                return watch._play(skill, size, start, weights, **kw)

            with patch("neural_watch.Driver", wraps=watch.Driver) as driver, \
                    patch.object(probe, "_play", side_effect=play), \
                    patch("neural_watch._training_level", side_effect=AssertionError), \
                    patch("neural_watch.controller", side_effect=AssertionError):
                report = probe.benchmark(path, ["joint_pass", "powerslide"], [3], 1)
            self.assertEqual(report["generation"], 5)
            self.assertEqual(len(starts), 4)
            self.assertEqual(starts[0][:2], starts[1][:2])
            self.assertEqual(starts[2][:2], starts[3][:2])
            self.assertTrue(all(pin is starts[0][2] for _, _, pin in starts))
            roles = [call.args[1] for call in driver.call_args_list]
            self.assertEqual(sorted(roles[:3]), ["joint_pass", "receive_pass", "support_pass"])
            self.assertEqual(roles[3:6], [None] * 3)
            self.assertEqual(roles[6:], ["powerslide", None, None, None, None, None])
            reordered = probe.benchmark(path, ["powerslide", "joint_pass"], [3], 1)
            self.assertEqual(report["rows"], reordered["rows"][::-1])
            self.assertEqual({p: p.read_bytes() for p in folder.iterdir()}, {path: before})

    def test_changes_are_matched_by_exact_start_and_both_controllers_are_frozen(self):
        current, previous = object(), object()
        # Cued-only, both, uncued-only, neither. The older model succeeded
        # without a cue on the first two (equal totals but different starts).
        results = [True, False, True, True, False, True, False, False,
                   False, True, False, True, False, False, False, False]
        with patch.object(probe, "load_approved", side_effect=[(12, current), (9, previous)]) as read, \
                patch.object(probe, "_trial", side_effect=results) as trial:
            report = probe.benchmark(Path("now.npz"), ["defense"], [1], 4, previous=Path("old.npz"))
        self.assertEqual((report["generation"], report["previousGeneration"]), (12, 9))
        self.assertEqual(read.call_count, 2)
        row, = report["rows"]
        self.assertEqual([row[name] for name in ("pairs", "cued", "uncued", "cueOnly",
                                                 "uncuedOnly", "both", "neither", "gained", "lost")],
                         [4, 2, 2, 1, 1, 1, 1, 1, 1])
        self.assertEqual(row["previous"]["uncued"], 2)
        for i, call in enumerate(trial.call_args_list):
            self.assertIs(call.args[0], current if i < 8 else previous)
            self.assertEqual(call.args[1:], ("defense", 1, *probe.fixture("defense", 1, i % 8 // 2),
                                              i % 2 == 0))

    def test_invalid_or_mismatched_requests_rejected_before_running(self):
        for skills, sizes, pairs in ((["joint_pass"], [1], 1), (["unknown"], [2], 1),
                                     (["wall"], [1, 2], 1), (["wall"], [2], 0)):
            with self.assertRaises(ValueError):
                probe.benchmark(Path("approved-2.v6.npz"), skills, sizes, pairs)

    def test_stopping_mid_pair_discards_the_incomplete_result(self):
        with patch.object(probe, "_trial", return_value=True) as trial:
            with self.assertRaises(InterruptedError):
                probe._score({}, "joint_pass", 2, 3, stop=lambda: trial.call_count > 0)
            self.assertEqual(trial.call_count, 1)
