"""GPU replay self-play stays identical when arena operations use CUDA graphs."""
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch

from gpu_fields import LIBRARY
from league_brain import DesignTrace, Trace
from league_design_lessons import Student
import league_design_sim as sim
from tests.league.neural_league_replay_features_test import game


def scenes(size, count, seed):
    rows, cars = game(size, 700)
    cars[:, :, 0] = np.linspace(-1900, 1900, size*2)
    rows[:, 4:6] = (1, 2)
    state, clock = sim.starts(rows, count, seed, "cuda")
    # The opening car will see both a real goal and inactive decisions.
    state[0, :6] = state.new_tensor([0., 4690., 120., 0., 2900., 30.])
    return state, clock


@skipUnless(torch.cuda.is_available() and LIBRARY.is_file(), "Native CUDA physics required")
class DesignRollout(TestCase):
    def setUp(self):
        self.fast = sim.Practice()
        self.eager = sim.Practice(graphs=False)
        self.addCleanup(self.fast.close)
        self.addCleanup(self.eager.close)
        torch.manual_seed(1963)
        self.students = {n: Student(n, "cuda") for n in ("residual", "joint")}

    def compare(self, mode, count, seed):
        initial = scenes(mode, count, seed)
        view = Trace(Path("."), 77, 125)
        first = DesignTrace(view, "joint", count, 1, mode)
        second = DesignTrace(view, "joint", count, 1, mode)
        rng = torch.cuda.get_rng_state()
        a, left = self.eager.play(self.students, mode, initial, seed, 9, first)
        expected = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(rng)
        b, right = self.fast.play(self.students, mode, initial, seed, 9, second)
        self.assertTrue(torch.equal(expected, torch.cuda.get_rng_state()))
        self.assertTrue(any(step.terminal[0] for step in a))
        self.assertTrue(any(not step.active[0] for step in a))
        for col in a[0]._fields:
            x, y = (torch.stack([getattr(step, col) for step in rows]) for rows in (a, b))
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        for name in self.students:
            self.assertEqual(left[name][0], right[name][0])
            torch.testing.assert_close(left[name][1], right[name][1], rtol=0, atol=0)
        for attr in ("states", "credits", "boost"):
            torch.testing.assert_close(torch.stack(getattr(first, attr)), torch.stack(getattr(second, attr)),
                                       rtol=0, atol=0)
        return b

    def test_graph_preserves_all_decisions_goals_and_rng_when_changing_batches(self):
        for size in (1, 2, 3):
            with self.subTest(size=size):
                result = self.compare(size, 12, 36)
                frozen = result[0].x.clone()
                batch = self.fast.pool[size]
                self.assertIsNotNone(batch.graphs)
                self.compare(size, 7, 63)
                self.assertIs(self.fast.pool[size], batch)
                self.assertTrue(torch.equal(result[0].x, frozen))
        self.assertEqual(len(self.fast.pool), 3)

    def test_capture_failure_discards_only_warmup_and_uses_exact_eager_inputs(self):
        with patch.object(sim._Rollout, "capture", side_effect=RuntimeError("unsupported graph")):
            self.compare(1, 7, 105)
        self.assertFalse(self.fast.graphs)
        self.assertIsNone(self.fast.pool[1].graphs)
