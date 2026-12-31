"""Per-car, per-decision counting, with the same sample restored after a save."""
from io import BytesIO
from unittest import TestCase

import torch

import league_reward_diagnostics as diagnostics
from league_rewards import KEYS


class RewardDiagnostics(TestCase):
    def test_events_and_polarity_exclude_inactive_cars_and_shared_conflicts(self):
        credits = torch.zeros(2, 4, len(KEYS))
        credits[0, :, KEYS.index("team")] = -5.
        credits[0, :, KEYS.index("touch")] = .03
        credits[0, 1, KEYS.index("wrongSide")] = -.002
        credits[1, :, KEYS.index("team")] = 6.
        credits[1, :, KEYS.index("rotation")] = -.024
        active = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 1]], dtype=torch.bool)
        blocked = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 0]], dtype=torch.bool)
        out = diagnostics.buffer(credits)
        for _ in range(2):
            diagnostics.tally(out, credits, active, blocked)
        stats = diagnostics.record([], 2, 224, out.tolist())
        self.assertEqual(stats["decisions"], 10)
        self.assertEqual(stats["conflicts"], 2)
        self.assertEqual(stats["blocked"], 2)
        self.assertEqual(stats["byMode"], {"1": 0, "2": 10, "3": 0})
        self.assertEqual(stats["totals"]["team"], dict(earned=36., cost=20., positive=6, negative=4))
        self.assertEqual(stats["totals"]["touch"], dict(earned=.12, cost=0., positive=4, negative=0))
        self.assertEqual(stats["totals"]["rotation"], dict(earned=0., cost=.144, positive=0, negative=6))

    def test_bounded_window_and_weights_only_round_trip(self):
        sample = diagnostics.buffer(torch.zeros(1))
        sample[0, -1] = 7
        history = [(n, 1, sample.tolist()) for n in range(diagnostics.WINDOWS)]
        state = diagnostics.record(history, 3, diagnostics.WINDOWS, sample.tolist())
        self.assertEqual(len(history), diagnostics.WINDOWS)
        self.assertEqual(state["windows"], diagnostics.WINDOWS)
        self.assertEqual(state["since"], 1)
        self.assertEqual(state["decisions"], diagnostics.WINDOWS*7)
        self.assertEqual(state["byMode"]["3"], 7)
        saved = BytesIO()
        torch.save(dict(search=state, rewardHistory=history), saved)
        saved.seek(0)
        loaded = torch.load(saved, weights_only=True)
        self.assertEqual(loaded["search"], diagnostics.report(loaded["rewardHistory"]))
