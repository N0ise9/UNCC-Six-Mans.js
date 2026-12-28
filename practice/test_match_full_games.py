"""The match learners receive complete, separate on-policy trajectories."""
from concurrent.futures import Future
from itertools import product
from types import SimpleNamespace
from unittest import TestCase

import match_full_games as full


def game(mode, rival):
    ticks = 4650
    path = [(None, .0, False)]*(ticks-1)+[(None, 1., True)]
    return dict(source="regulation", rival=rival, mode=mode, paths=[path]*mode,
                regulation=dict(seconds=300, ticks=ticks, kickoffs=4, capped=False, overtimeTicks=30),
                counts=dict(games=1, goalsFor=2, goalsAgainst=1, touches=18, decisions=mode*ticks))


class FullMatches(TestCase):
    def setUp(self):
        self.learner = SimpleNamespace(reference="protected", learner=SimpleNamespace(export=lambda: "assisted"),
                                       autonomy=SimpleNamespace(learner=SimpleNamespace(export=lambda: "direct")),
                                       report={})
        self.calls = []

    def submit(self, reference, weights, size, side, exercise, seed, seconds, training):
        self.assertEqual(reference, "protected")
        self.assertTrue(training)
        self.assertEqual((exercise.start, exercise.source, seconds), ("kickoff", "regulation", 300))
        self.assertEqual(exercise.weights, "current" if exercise.rival == "standard" else None)
        self.calls.append((weights, size, side, exercise, seed))
        result = Future()
        result.set_result(game(size, exercise.rival))
        return result

    def schedule(self, generation):
        return full.schedule(self.learner, self.submit, "current", generation)

    def test_rotation_and_cadence_persist_using_only_a_completed_pair(self):
        cases = set()
        for i in range(12):
            generation = 10000+i*16
            pair = self.schedule(generation)
            self.assertEqual(self.calls[-2][0], "assisted")
            self.assertEqual(self.calls[-1][0], "direct")
            self.assertEqual(self.calls[-2][1:], self.calls[-1][1:])
            cases.add((pair.mode, pair.side, pair.rival))
            results = pair.wait_for_results(self.fail)
            pair.record(self.learner.report, results)
            saved = self.learner.report["regulation"]
            self.assertEqual(saved["games"], i+1)
            self.assertEqual(saved["assisted"]["decisions"], 4650*pair.mode)
            self.assertNotIn("paths", saved["autonomous"])
            self.assertIsNone(self.schedule(generation+15))
        self.assertEqual(cases, set(product([1, 2, 3], [0, 1], ["protected", "standard"])))
        self.assertEqual(len({j[-1] for j in self.calls}), 12)

    def test_no_partial_games_count_as_full_games(self):
        for mutate in (lambda r: r["regulation"].update(seconds=12),
                       lambda r: r["regulation"].update(overtimeTicks=180),
                       lambda r: r["paths"][0].pop(),
                       lambda r: r.update(source="varied")):
            pair = self.schedule(201)
            mutate(pair.autonomous.result())
            with self.assertRaises(ValueError):
                pair.wait_for_results(self.fail)
            self.assertNotIn("regulation", self.learner.report)

    def test_wait_for_both_learners_before_the_first_full_game(self):
        self.learner.autonomy.learner = None
        self.assertIsNone(self.schedule(12))
        self.assertFalse(self.calls)
