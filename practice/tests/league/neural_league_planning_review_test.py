"""Count opportunities per origin and rejected options per play."""
from copy import deepcopy
from unittest import TestCase

import torch

from league_planning_review import Review


class ReviewTests(TestCase):
    def test_selected_play_is_compared_to_driver_and_rejects_to_selected(self):
        review = Review()
        review.train(iter(("ground", "defense", "aerial", "defense")))
        scores = torch.tensor([
            [0., 1., 2., -2., 0., 0., 0., 0.],  # Two improvements, one missed start.
            [0., 1., 2., 3., 0., 2., 1., 1.],   # Won, but another option was better.
            [2., 0., 0., 0., 0., 0., 0., 1.],   # Only the original driver was better.
            [0., 0., 0., 0., 0., 0., 0., 0.],
            [1., 0., 0., 0., 0., 0., 0., 0.],
        ])
        choices = torch.tensor([0, 2, 7, 4, 0])
        audit = review.assess(("ground", "aerial", "defense", "defense", "ground"), choices, scores)
        self.assertEqual(audit, dict(origins=5, changed=3, won=1, lost=1, tied=1))
        state = review.state()
        self.assertEqual(state["ground"], dict(training=1, origins=2, changed=0, won=0, lost=0,
                         tied=0, rejected=14, better=2, equal=4, worse=8, missed=1, regret=2.))
        self.assertEqual(state["aerial"], dict(training=1, origins=1, changed=1, won=1, lost=0,
                         tied=0, rejected=6, better=1, equal=1, worse=4, missed=0, regret=1.))
        self.assertEqual(state["defense"], dict(training=2, origins=2, changed=2, won=0, lost=1,
                         tied=1, rejected=12, better=0, equal=6, worse=6, missed=0, regret=1.))
        restored = Review(state)
        self.assertEqual(restored.state(), state)
        state["ground"]["changed"] += 1
        self.assertEqual(restored.state(), review.state())
        restored.train(["ground"])
        self.assertEqual(review.state()["ground"]["training"], 1)

    def test_exact_tolerance_and_empty_batches(self):
        review = Review()
        before = review.state()
        self.assertEqual(review.assess([], torch.empty(0, dtype=torch.long), torch.empty(0, 8)),
                         dict(origins=0, changed=0, won=0, lost=0, tied=0))
        self.assertEqual(before, review.state())
        scores = torch.tensor([[0., .001, -.001, .00001, -.00001, 0., 0., 0.],
                               [.001, -.001, .001, 0., .0011, -.0011, 0., 0.]])
        audit = review.assess(["defense"]*2, torch.tensor([0, 3]), scores)
        self.assertEqual(audit, dict(origins=2, changed=1, won=0, lost=0, tied=1))
        row = review.state()["defense"]
        self.assertEqual((row["better"], row["worse"], row["equal"], row["missed"]), (1, 1, 11, 0))
        self.assertAlmostEqual(row["regret"], .0021)

    def test_corrupt_batch_cannot_leak_partial_counts(self):
        review = Review()
        review.train(["aerial"])
        saved = review.state()
        kinds, choice, returns = ["ground", "aerial"], torch.tensor([1, 7]), torch.zeros(2, 8)
        with self.assertRaises(ValueError):
            review.train(["ground", "unknown"])
        for args in ((kinds, choice.float(), returns), (kinds, choice, returns.double()),
                     (kinds, choice, returns[:, :7]), (kinds, choice[:1], returns),
                     (["aerial", "testing"], choice, returns),
                     (kinds, torch.tensor([1, 8]), returns), (kinds, torch.tensor([0, -1]), returns)):
            with self.assertRaises(ValueError):
                review.assess(*args)
        for bad in (torch.nan, torch.inf, -torch.inf):
            returns[1, 4] = bad  # Unselected play must also be valid.
            with self.assertRaises(ValueError):
                review.assess(kinds, choice, returns)
        self.assertEqual(review.state(), saved)

    def test_invalid_checkpoints_are_rejected(self):
        review = Review()
        review.assess(["aerial"], torch.tensor([0]), torch.arange(8.).reshape(1, 8))
        saved = review.state()
        for invalid in (dict(saved, version=2), dict(saved, version=True), {}, [], dict(saved, ground=None)):
            with self.assertRaises(ValueError):
                Review(invalid)
        for k, value in (("regret", torch.inf), ("regret", -1.), ("regret", 0.), ("regret", torch.nan),
                         ("won", 2), ("lost", False), ("training", -2), ("missed", 2), ("missed", 0),
                         ("rejected", 5), ("changed", 2), ("equal", 2), ("origins", 1.)):
            bad = deepcopy(saved)
            bad["aerial"][k] = value
            with self.subTest(key=k, value=value), self.assertRaises(ValueError):
                Review(bad)
