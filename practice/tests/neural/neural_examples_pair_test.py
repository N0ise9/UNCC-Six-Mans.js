"""Verified decisions from both sides of a pass survive evictions and restarts."""
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Controls
import neural_demonstrations as archive
from neural_examples import Examples
from neural_features import V4_WIDTH, V5_WIDTH, WIDTH


class PairedExamplesTests(TestCase):
    def test_real_receptions_both_sizes_and_only_with_active_controls(self):
        demos = Examples(0)
        for size, seeds in ((2, (2, 14, 278, 415)), (3, (3, 50, 32, 228))):
            for name, seed in zip(("short", "back", "wall", "long"), seeds, strict=True):
                demos.rng = Random(seed)
                self.assertTrue(demos.buildup(size))
                for bank in demos.pairs:
                    x, y = bank[f"{size}-{name}"][0]
                    self.assertTrue(np.all(x[:, 4] == (size-1)/2))
                    self.assertTrue(np.any(y[:, 0] != 1))
                    np.testing.assert_array_equal(x[2:, WIDTH:], x[:-2, :WIDTH])
                    for frame in (0, WIDTH):
                        self.assertFalse(x[:, frame+V4_WIDTH:frame+V5_WIDTH].any())
        # A missed pass cannot enter the archive or the imitation ring.
        with patch("neural_examples._pass_move", return_value=Controls()):
            demos.rng = Random(2)
            self.assertFalse(demos.buildup(2))
        self.assertEqual(demos.metrics()["pairs"], 8)
        self.assertEqual(demos.count, 0)

    def test_paired_rehearsal_uses_two_distinct_roles_without_either_hint(self):
        demos = Examples(0, capacity=32)
        demos.rng = Random(14)
        self.assertTrue(demos.passing(2))
        original = [bank["2-control"][0][0] for bank in demos.pairs]
        # Expire the general examples and make every non-paired slot visible.
        demos.y.fill(-1)
        demos.x.fill(0)
        demos.launch.fill(False)
        demos.kickoff.fill(False)
        for n in (1, 2, 11, 13, 22, 34, 127, 128, 256):
            x, y = demos.sample(n)
            count = len(x[12::22])
            self.assertEqual((y[:, 0] >= 0).sum(), 2*count)
            for offset in (1, 12):
                chosen = x[offset::22][:count]
                self.assertTrue(np.all(y[offset::22][:count] >= 0))
                for frame in (0, WIDTH):
                    self.assertFalse(chosen[:, frame+V4_WIDTH:frame+V5_WIDTH].any())
        self.assertTrue(all(x[:, V4_WIDTH:V5_WIDTH].any() for x in original))

    def test_archive_evicts_whole_pairs_and_rejects_an_incomplete_pair(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            demos = Examples(0, root=root)
            demos.rng = Random(14)
            self.assertTrue(demos.passing(2))
            sender, receiver = (bank["2-control"][0] for bank in demos.pairs)
            self.assertFalse(archive.retain_pair(demos.pairs, "2-control", sender, receiver))
            for index in range(4):
                paths = []
                for x, y in (sender, receiver):
                    states = x.copy()
                    states[:, 2] = index/10
                    paths.append((states, y))
                self.assertTrue(archive.retain_pair(demos.pairs, "2-control", *paths))
            demos.save(force=True)
            self.assertFalse(demos.file.exists())
            restored = Examples(0, root=root)
            self.assertEqual(restored.metrics()["pairs"], 3)
            self.assertEqual(restored.metrics()["pairKinds"], 1)
            for bank in restored.pairs:
                np.testing.assert_allclose([x[0, 2] for x, _ in bank["2-control"]], [.1, .2, .3])
            restored.pairs[1]["2-control"].pop()
            archive.save(restored.pair_file, restored.pairs, paired=True)
            with self.assertRaises(ValueError):
                archive.load(restored.pair_file, paired=True)
            with self.assertRaises(ValueError):
                archive.load(restored.pair_file)
