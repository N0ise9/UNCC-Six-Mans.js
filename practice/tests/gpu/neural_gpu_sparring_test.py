"""Deterministic GPU checkpoint sparring, independent of any installed bot."""
import unittest
from unittest.mock import patch

import torch

import gpu_sparring as spar
from match_learn import network
from tests.gpu.neural_gpu_moves_test import fixture


class Sparring(unittest.TestCase):
    def test_competition_can_learn_new_sequences_but_must_keep_its_foundation(self):
        academy = dict(run=219, generation=56, count=84)
        parent = dict(generation=98, competitiveUpdates=0, academy=academy, moves=fixture(),
                      model=spar.DirectLearner("cpu").model.state_dict(), foundation=network().state_dict())
        moves = [v.clone() for v in parent["moves"]]
        moves[1], moves[2] = moves[1][:0], moves[2][:0]
        moves[-1][-1] += 1.
        child = dict(parent, moves=moves, competitiveUpdates=17)
        with patch.object(spar, "_academy", return_value=academy), patch.object(
                spar, "_play", return_value=dict(goalsFor=0, goalsAgainst=0)):
            report = spar.compare(child, parent, opponent="protected")
            self.assertEqual((report["competitiveUpdates"], report["parentUpdates"]), (17, 0))
            self.assertNotIn("gpuUpdates", report)
            for bad in (dict(competitiveUpdates=-1), dict(competitiveUpdates=True), dict(gpuUpdates=0),
                        dict(academy=None), dict(academy=dict(academy, run=221)),
                        dict(moves=[torch.zeros_like(moves[0]), *moves[1:]]),
                        dict(foundation=network().state_dict()),
                        dict(moves=[*moves[:-1], torch.full_like(moves[-1], float("nan"))])):
                with self.assertRaises(ValueError):
                    spar._drivers({**child, **bad}, parent)
            with self.assertRaises(ValueError):
                spar._drivers(child, child)
            with self.assertRaises(ValueError):
                spar._drivers(child, {k: v for k, v in parent.items() if k != "competitiveUpdates"})
        with patch.object(spar, "_academy", return_value=dict(academy, generation=57)):
            with self.assertRaises(ValueError):
                spar._drivers(child, parent)

    def test_first_touch_can_lose_the_play_and_never_provides_a_training_path(self):
        calls = []

        def trial(home, foundation, driver, size, side, start, seed, seconds, train, *, kickoff_test):
            self.assertEqual((start, seconds, train, kickoff_test), ("kickoff", 6, False, True))
            calls.append((seed, side))
            return dict(paths=[], kickoffs=dict(games=1, first=1, losses=1))

        with patch.object(spar, "available", return_value=True), patch.object(
            spar, "_drivers", return_value=("frozen", dict(candidate=1, parent=2))
        ), patch.object(spar.match_free_play, "play", side_effect=trial):
            report = spar.kickoffs({}, dict(generation=12), seeds=2)
        self.assertEqual(report["settleSeconds"], 1.2)
        self.assertEqual(calls[::2], calls[1::2])
        self.assertEqual(calls[0][0], calls[2][0])
        self.assertEqual([side for _, side in calls[::2]], [0, 1, 0, 1])
        for counts in report["totals"].values():
            self.assertEqual(counts["firstThenLosses"], 4)
            self.assertEqual(counts["wins"], 0)

    def test_every_start_is_paired_on_both_colors_against_the_same_opponent(self):
        drivers = {"candidate": "challenger", "parent": "starting"}
        calls = []

        def play(reference, driver, size, side, rival, start, seed, seconds):
            self.assertEqual((reference, size, rival, seconds), ("frozen", 3, "protected", 12))
            calls.append((driver, side, start, seed))
            score = int(driver == "challenger" and not side and start == "attack")
            return dict(goalsFor=score, goalsAgainst=1, touches=5)

        with patch.object(spar, "_drivers", return_value=("frozen", drivers)), patch.object(
            spar, "_play", side_effect=play
        ):
            result = spar.compare(
                dict(gpuUpdates=92), dict(generation=5), opponent="protected", seeds=2
            )
        self.assertEqual(result["gpuUpdates"], 92)
        self.assertEqual(result["runsPerDriver"], 4)
        self.assertEqual(result["totals"]["parent"]["touches"], 20)
        self.assertEqual(result["candidateGoalDifferenceBySeed"], dict(ahead=1, tied=1, behind=0))
        for index, start in enumerate(("kickoff", "attack")):
            seed = calls[4 * index][3]
            expected = [(d, side, start, seed) for side in (0, 1) for d in drivers.values()]
            self.assertEqual(calls[4 * index : 4 * index + 4], expected)

    def test_rejects_missing_opponent_and_inconsistent_libraries(self):
        with patch.object(spar, "available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "Nexto"):
                spar.compare({}, {})
        for seconds in (0, 13, 301):
            with self.assertRaises(ValueError):
                spar.compare({}, {}, seconds=seconds)
        original = dict(generation=6, foundation={"a": torch.ones(1)}, moves=[torch.zeros(1)])
        for changed in (
            dict(generation=7),
            dict(moves=None),
            dict(moves=[torch.ones(1)]),
            dict(foundation={"a": torch.zeros(1)}),
        ):
            with self.assertRaises(ValueError):
                spar._drivers({**original, **changed}, original)

    def test_brief_run_uses_read_only_exam_with_deterministic_actions(self):
        def rollout(*args, **kwargs):
            self.assertEqual(args[1:5], ("frozen", "driver", 2, 1))
            self.assertEqual(args[5], spar.Exercise("loft", "probe", "Nexto"))
            self.assertEqual(args[6:], (111, 12, False, False, 0))
            self.assertEqual(kwargs["exam_interval"], 12 * spar.MOTOR_HZ)
            yield dict(
                mode=2, side=1, rival="Nexto", paths=[],
                counts=dict(games=1, decisions=24 * spar.MOTOR_HZ),
                finalStats=dict(kickoffWins=1),
            )

        with patch.object(spar.match_free_play, "_rollout", side_effect=rollout):
            stats = spar._play("frozen", "driver", 2, 1, "Nexto", "loft", 111, 12)
        self.assertEqual(stats["kickoffWins"], 1)
        self.assertNotIn("wins", stats)

    def test_regulation_requires_a_complete_exam_without_training_samples(self):
        def exam(*args):
            self.assertEqual(args[1:], ("frozen", "driver", 1, 0, "protected", 77))
            yield dict(remaining=90.0)
            yield dict(
                paths=paths, mode=1, side=0, rival="protected",
                counts=dict(games=1, wins=1, draws=0, losses=0, goalsFor=2),
                finalStats=dict(shotGoals=1),
                regulation=dict(seconds=300, ticks=ticks, overtimeTicks=0, capped=False),
            )

        args = ("frozen", "driver", 1, 0, "protected", "kickoff", 77, 300)
        with patch.object(spar.match_free_play, "exam", side_effect=exam):
            paths, ticks = [], 300 * spar.MOTOR_HZ
            row = spar._play(*args)
            self.assertEqual((row["wins"], row["shotGoals"]), (1, 1))
            paths = [object()]
            with self.assertRaises(RuntimeError):
                spar._play(*args)
            paths, ticks = [], 299 * spar.MOTOR_HZ
            with self.assertRaises(RuntimeError):
                spar._play(*args)
