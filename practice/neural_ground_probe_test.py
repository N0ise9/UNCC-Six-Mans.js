from collections import Counter
from unittest import TestCase
from unittest.mock import patch

import torch

from neural_ground_probe import benchmark, starts
from neural_model import Agent


class ShotProbeTests(TestCase):
    def test_distinct_starts_with_balanced_sides_and_clock_variation(self):
        for size in (1, 2, 3):
            cases = list(starts(size, 96))
            self.assertEqual(cases, list(starts(size, 96)))
            self.assertTrue(all(c.seed >> 98 == 1 for c in cases))
            self.assertEqual(len(set(c.seed for c in cases)), 96)
            counts = Counter((c.slot, c.attack) for c in cases)
            self.assertEqual(len(counts), 4 * size)
            self.assertEqual(set(counts.values()), {24 // size})
            self.assertEqual({c.seconds for c in cases}, {5, 13, 60, 190, 300})

    def test_no_corrections_or_exclusion_of_misses(self):
        torch.set_num_threads(1)
        weights = Agent().state_dict()
        with patch("neural_ground_probe._shoot", side_effect=[("shot", []), ("wide", []), ("other", [])]*3) as shoot:
            rows = benchmark(weights, cases=3)
        self.assertTrue(all(len(c.args) == 4 and not c.kwargs for c in shoot.call_args_list))
        self.assertEqual(rows, [dict(size=n, cases=3, onTarget=1, wide=1, other=1) for n in (1, 2, 3)])
