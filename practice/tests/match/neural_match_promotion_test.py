"""Protect the player that actually passed the exam, including after restarts."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from arena import Controls
from match_freedom import Direct, DirectLearner, INPUTS, _lesson_batch
from match_independent import Independent
from match_learn import network
from match_promotion import Promotion, schedule


class ExamTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.a = DirectLearner("cpu").export()
        self.report = dict(selected=False)
        self.p = Promotion(self.report, None)
        self.p.install(100, 30, self.a.weights)
        self.p.nominate(132, 24, self.a, True)

    def run_exam(self, result, *, resume=True):
        seen = []
        def simulate(home, ref, actor, mode, side, rival, seed):
            challenger = isinstance(actor, Direct)
            seen.append((challenger, mode, side, rival, seed))
            yield dict(remaining=240., overtime=False)
            gf, ga = result(challenger, mode, rival)
            yield dict(counts=dict(games=1, wins=int(gf > ga), losses=int(gf < ga),
                                    draws=int(gf == ga), goalsFor=gf, goalsAgainst=ga),
                       paths=[], regulation=dict(seconds=300, ticks=4600, overtimeTicks=0),
                       mode=mode, side=side, rival=rival)
        with patch("match_free_play.exam", simulate):
            for i in range(24):
                self.p.advance(None, (), 200+i, True)
                self.assertFalse(self.report["selected"])
                self.assertEqual(self.report["promotion"]["generation"], 100)
                if resume and i == 5:
                    self.report = deepcopy(self.report)
                    # Legacy checkpoints kept these only in the exam state.
                    trial = self.report["promotion"]["trial"]
                    self.assertEqual(len(trial.pop("results")), 5)
                    self.p = Promotion(self.report, self.p.state())
                    self.assertEqual(len(self.p.games), 5)
                    self.assertEqual(trial["results"], self.p.games)
                    self.assertNotIn("current", trial)
                    self.assertIsNot(trial["results"][0]["stats"], self.p.games[0]["stats"])
                    self.p.advance(None, (), 205, True)
                    self.assertEqual(seen[-1], seen.pop(-2))
                self.p.advance(None, (), 200+i, True)
        self.assertEqual(seen, [(key == "challenger", *args) for key, *args in schedule(132, True)])
        self.assertEqual(len({s[-1] for s in seen}), 6)
        self.assertEqual(self.report["promotion"]["rounds"], 1)
        self.assertEqual(self.report["promotion"]["last"]["incumbent"]["games"], 12)
        last = self.report["promotion"]["last"]
        self.assertEqual(len(last["results"]), 24)
        self.assertEqual(self.report["promotion"]["history"], [
            {k: v for k, v in last.items() if k != "results"}])

    def test_frozen_challenger_can_win_after_interrupted_exam(self):
        self.run_exam(lambda candidate, mode, rival: (int(candidate), 0))
        self.assertTrue(self.report["selected"])
        self.assertEqual(self.report["promotion"]["generation"], 132)
        self.assertEqual(self.report["promotion"]["promotions"], 1)
        self.assertIsInstance(Promotion(self.report, self.p.state()).incumbent, Direct)

    def test_one_mode_or_nexto_collapse_cannot_win(self):
        self.run_exam(lambda candidate, mode, rival: (int(candidate and mode == 2), 0))
        self.assertFalse(self.report["selected"])
        self.p.nominate(258, 150, self.a, True)
        self.assertEqual(self.report["promotion"]["trial"]["generation"], 258)

    def test_no_promotion_on_nexto_regression_despite_protected_wins(self):
        self.run_exam(lambda candidate, mode, rival: (int(candidate and rival == "protected"),
                                                      int(candidate and mode == 1 and rival == "Nexto")))
        self.assertFalse(self.report["selected"])

    def test_missing_or_bad_checkpoint_fails_closed(self):
        with self.assertRaises(ValueError):
            Promotion(self.report, None)
        state = self.p.state()
        state["challenger"]["controls"][0][0, 0] = float("nan")
        with self.assertRaises(ValueError):
            Promotion(self.report, state)

    def test_never_advance_champion_on_optimizer_updates_or_short_tests(self):
        report = dict(generation=10)
        player = Independent(report, network())
        player.install_incumbent(10)
        frozen = player.published()
        with torch.no_grad():
            player.learner.model[-1].bias[0].add_(1.)
        self.assertNotEqual(frozen[-1][0], player.learner.export()[-1][0])
        player.challenge(42, True)
        self.assertIs(frozen, player.published())
        restored = Independent(dict(report, generation=42), network(), player.state())
        np.testing.assert_array_equal(restored.published()[-1], frozen[-1])
        np.testing.assert_array_equal(restored.promotion.challenger[-1], player.learner.export()[-1])

    def test_opponent_change_restarts_without_carrying_over_scores(self):
        self.p.advance(None, (), 200, False)
        self.assertIsNone(self.p.challenger)
        self.assertEqual(self.report["promotion"]["rounds"], 0)
        self.assertFalse(self.report["selected"])

    def test_completed_history_is_bounded_and_resume_keeps_only_known_results(self):
        self.p.advance(None, (), 200, False)  # Cancel the initial nomination.

        def tied(home, ref, actor, mode, side, rival, seed):
            yield dict(counts=dict(games=1, draws=1, shots=2, openTouches=11), paths=[],
                       regulation=dict(seconds=300, ticks=4600, overtimeTicks=0),
                       mode=mode, side=side, rival=rival)

        p = self.report["promotion"]
        with patch("match_free_play.exam", tied):
            for i in range(33):
                g = 201 + i*32
                self.p.nominate(g, g-100, self.a, False)
                for j in range(12):
                    self.p.advance(None, (), g+j, False)
        self.p = Promotion(self.report, self.p.state())
        self.assertEqual([item["generation"] for item in p["history"]], [201+i*32 for i in range(1, 33)])
        self.assertFalse(any("results" in item for item in p["history"]))
        self.assertEqual(len(p["last"]["results"]), 12)
        self.assertEqual(p["history"][-1]["challenger"]["openTouches"], 66)
        del p["history"], p["last"]["results"]
        self.p = Promotion(self.report, self.p.state())
        self.assertEqual(p["history"], [p["last"]])
        self.assertNotIn("results", p["last"])
        self.assertEqual(p["rounds"], 33)


class TimingTests(TestCase):
    def test_release_and_rare_press_have_more_weight_than_idling(self):
        x = np.zeros(INPUTS, np.float32)
        x[10:12] = 1.
        held = x.copy()
        held[-12] = 1.
        examples = [(x, Controls(), 1.)]*20+[(held, Controls(jump=True), 1.),
                                            (x, Controls(jump=True), 1.), (held, Controls(), 1.)]
        _, _, weights = _lesson_batch(examples, direct=True)
        self.assertAlmostEqual(weights[-3, 5], weights[0, 5])
        self.assertAlmostEqual(weights[-2, 5], 3*weights[0, 5])
        self.assertAlmostEqual(weights[-1, 5], 4*weights[0, 5])
        self.assertAlmostEqual(weights[:, 5].sum(), .30, places=5)
        self.assertTrue(np.isfinite(weights).all())
        self.assertGreater(weights[0, 5], 0.)

    def test_raw_press_and_release_diagnostic_bypasses_suggestions(self):
        actor = DirectLearner("cpu")
        x = np.zeros((8, INPUTS), np.float32)
        x[:, 10:12] = 1.
        y = np.zeros((8, 8), np.float32)
        y[:2, 5] = 1.
        x[1:, -12:-9] = y[:-1, 5:]
        actor.memory = SimpleNamespace(entries=[("teacher", "shot", x, y)])
        self.assertEqual(actor.button_check()["jump"],
                         dict(presses=1, matched=0, extra=0, releases=1, released=1))
        with torch.no_grad():
            actor.model[-1].bias[10] = 10.
        self.assertEqual(actor.button_check()["jump"],
                         dict(presses=1, matched=1, extra=5, releases=1, released=0))
