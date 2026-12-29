"""Regression tests for independent, resumable league assessments."""
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

import league_exam as exam
from match_freedom import DirectLearner
from match_moves import SPAWNS, STEPS, Strategy
from match_retention import Retention
from competitive_checks import freeze


def snapshots():
    model = DirectLearner("cpu")
    model.strategy = Strategy("cpu")
    model.launches = torch.zeros(len(SPAWNS), STEPS, 8).numpy()
    model.launches[:, 0, 0] = 1.
    model.memory = Retention()
    old = freeze(model, 1)
    model.model[0].weight.data.fill_(.125)
    return freeze(model, 2), old


def results(head=(1, 0), candidate=(0, 2), champion=(0, 2)):
    state = exam.begin(dict(update=3), dict(update=1), 25024)
    for i, (_, _, _, pairing) in enumerate(exam._plan(state["seed"])):
        state["scores"][i] = dict(zip(exam.PAIRINGS, (head, candidate, champion)))[pairing]
    state["done"] = True
    if head[0] > head[1]:
        for i, (_, _, _, pairing) in enumerate(exam._plan(state["seed"], True)[exam.TOTAL:], exam.TOTAL):
            state["scores"][i] = dict(zip(exam.PAIRINGS, (head, candidate, champion)))[pairing]
    return state


class Coverage(TestCase):
    def test_fresh_draws_and_fixed_size_chart_sample(self):
        state = results()
        plan = exam._plan(state["seed"], True)
        self.assertEqual(len(plan), 144)
        self.assertEqual(plan[:exam.TOTAL], exam._plan(state["seed"]))
        old = {s for _, s, _, _ in plan[:exam.TOTAL]}
        extra = plan[exam.TOTAL:]
        self.assertTrue(old.isdisjoint(s for _, s, _, _ in extra))
        for m in exam.MODES:
            for pairing, expected in zip(exam.PAIRINGS, (8, 2, 2)):
                teams = [{s for size, s, side, p in extra if size == m and p == pairing and side == t}
                         for t in (0, 1)]
                self.assertEqual(len(teams[0]), expected)
                self.assertEqual(teams[0], teams[1])
        chart = exam.strength(exam.summary(state))
        self.assertEqual(chart["headToHead"]["games"], 24)
        self.assertEqual(chart["modes"]["1"]["wins"], 8)
        self.assertTrue(chart["promote"])
        self.assertNotIn("scores", chart)
        self.assertNotIn("seed", chart)

    def test_marginal_leads_earn_retest_never_promotion(self):
        for lead, goals, expected in ((2, -5, True), (1, 1, True), (0, 4, True),
                                      (0, 3, False), (-1, 10, False), (1, -1, False)):
            self.assertEqual(exam.promising(dict(wins=10+lead, losses=10,
                                                 goalsFor=20+goals, goalsAgainst=20)), expected)
        state = results(head=(0, 1))
        report = exam.summary(state)
        self.assertEqual(report["total"], 72)
        self.assertFalse(report["promote"])
        state["scores"][exam.TOTAL] = 3, 0
        with self.assertRaises(ValueError):
            exam.summary(state)

    def test_nexto_must_be_severe_repeatable_and_measured_on_paired_starts(self):
        state = results(candidate=(0, 25), champion=(0, 25))
        plan = exam._plan(state["seed"], True)
        games = [i for i, (m, _, _, p) in enumerate(plan) if m == 3 and p == "candidateNexto"]
        # A 14-goal gap in one 8-game mode formerly vetoed a big direct win.
        for i in games[:7]:
            state["scores"][i] = 0, 27
        self.assertTrue(exam.summary(state)["promote"])
        # Even a large deficit must recur in confirmation.
        for i in games[:8]:
            state["scores"][i] = 0, 34
        self.assertTrue(exam.summary(state)["promote"])
        state["scores"][games[-1]] = 0, 80
        self.assertTrue(exam.summary(state)["promote"])  # One blowout.
        for i in games[8:]:
            state["scores"][i] = 0, 31
        report = exam.summary(state)
        self.assertFalse(report["promote"])
        self.assertIn("Nexto", report["reason"])
        self.assertIn("3v3", report["reason"])

    def test_screen_cannot_supply_the_confirmation_votes(self):
        state = results()
        jobs = exam._plan(state["seed"], True)
        for i, (m, _, side, p) in enumerate(jobs):
            if i >= exam.TOTAL and p == "headToHead":
                # Most two-color pairs split. The initial clean sweep
                # cannot contribute to the fresh sign test.
                state["scores"][i] = (3, 0) if not side or i < exam.TOTAL+12 else (0, 1)
        report = exam.summary(state)
        self.assertFalse(report["promote"])
        self.assertIn("mirrored", report["reason"])

    def test_balanced_color_pairs_in_every_mode_with_matching_nexto_starts(self):
        jobs = exam._plan(100)
        self.assertEqual(len(set(jobs)), exam.TOTAL)
        self.assertEqual(jobs, exam._plan(100))
        self.assertFalse(set(jobs).intersection(exam._plan(101)))
        for m in exam.MODES:
            for p in exam.PAIRINGS:
                blue = {s for mode, s, side, k in jobs if mode == m and side == 0 and k == p}
                orange = {s for mode, s, side, k in jobs if mode == m and side == 1 and k == p}
                self.assertEqual(blue, orange)
                self.assertEqual(len(blue), exam.SEEDS)
                self.assertEqual(blue, {s for mode, s, _, _ in jobs if mode == m})

    def test_promotion_requires_finished_games_and_consistent_mirrored_gains(self):
        state = results()
        report = exam.summary(state)
        self.assertIs(report["promote"], True)
        self.assertEqual(report["headToHead"]["wins"], 72)
        self.assertEqual(report["modes"]["3"]["candidateNexto"]["losses"], 12)
        self.assertNotIn("seed", report)
        del state["scores"][37]
        with self.assertRaises(ValueError):
            exam.summary(state)
        state["done"] = False
        with self.assertRaises(ValueError):  # Missing screen, yet extension already recorded.
            exam.summary(state)
        state["scores"] = {i: score for i, score in state["scores"].items() if i < exam.TOTAL}
        self.assertIsNone(exam.summary(state)["promote"])
        state = results(head=(0, 0))
        # Four wins from just two draws qualify for a second look but
        # cannot by themselves decide the title, even on a big goal margin.
        for i in (0, 3, 6, 9):
            state["scores"][i] = 8, 0
        state["done"] = False
        self.assertEqual(exam.summary(state)["total"], exam.CONFIRMED)
        self.assertIsNone(exam.summary(state)["promote"])
        for i in range(exam.TOTAL, exam.CONFIRMED):
            state["scores"][i] = 0, 0
        state["done"] = True
        self.assertFalse(exam.summary(state)["promote"])
        state["scores"][-1] = (0, 1)
        with self.assertRaises(ValueError):
            exam.summary(state)

    def test_minor_goal_dip_allowed_but_block_a_real_regression(self):
        state = results()
        state["scores"][1] = 0, 3
        self.assertTrue(exam.summary(state)["promote"])
        self.assertFalse(exam.summary(results(candidate=(0, 8)))["promote"])
        for i, (size, _, _, pairing) in enumerate(exam._plan(state["seed"], True)):
            if size == 3 and pairing == "headToHead":
                state["scores"][i] = 0, 1
        self.assertIn("3v3", exam.summary(state)["reason"])
        self.assertFalse(exam.summary(results(head=(0, 1), candidate=(4, 0)))["promote"])

    def test_assessment_supplies_only_autonomous_proposals_and_no_ppo_data(self):
        candidate, champ = snapshots()
        c, p = exam.driver(candidate), exam.driver(champ)
        for rival in exam.PAIRINGS:
            with patch("match_free_play._rollout") as run:
                exam._game(Path("."), c, p, (2, 193, 1, rival))
                args = run.call_args.args
                self.assertIsNone(args[1])
                self.assertIs(args[2], p if rival == "championNexto" else c)
                self.assertIs(args[5].weights, p if rival == "headToHead" else None)
                self.assertEqual(args[5].rival, "self" if rival == "headToHead" else "Nexto")
                self.assertEqual(args[6:], (193, 300, False, False, 0))

    def test_incomplete_regulation_wrong_side_and_training_trajectories_block_grading(self):
        ticks = exam.SECONDS*exam.MOTOR_HZ
        row = dict(source="regulation", rival="Nexto", mode=3, side=0, paths=[],
                   counts=dict(games=1, goalsFor=0, goalsAgainst=2, wins=0, losses=1,
                               draws=0, decisions=ticks*3),
                   regulation=dict(ticks=ticks, seconds=300, overtimeTicks=0))
        job = 3, 221, 0, "candidateNexto"
        self.assertEqual(exam._score(row, job), (0, 2))
        for change in (dict(side=1), dict(paths=[1]), dict(rival="self"),
                       dict(regulation={**row["regulation"], "ticks": ticks-1}),
                       dict(counts={**row["counts"], "wins": 1})):
            with self.assertRaises(ValueError):
                exam._score({**row, **change}, job)


class Asynchronous(TestCase):
    def setUp(self):
        self.pool = Mock(workers=4)
        self.runner = exam.Examiner(Path("."), self.pool)
        self.addCleanup(self.runner.close)
        self.candidate, self.champion = snapshots()
        self.state = exam.begin(self.candidate, self.champion, 42)

    def test_nonblocking_only_finished_games_persist_and_different_worker_count_can_resume(self):
        entered, release = Event(), Event()
        def wave(fn, jobs):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return [(i, (2, 1) if i == 1 else None) for _, _, i, *_ in jobs]
        self.pool.wave.side_effect = wave
        self.candidate["model"]["0.weight"].zero_()
        try:
            self.runner.schedule(self.state, 3)
            self.assertTrue(entered.wait(3))
            self.assertFalse(self.runner.poll(self.state))
            self.runner.schedule(self.state, 3)
            self.assertEqual(self.pool.wave.call_count, 1)
        finally:
            release.set()
        self.assertTrue(self.runner.poll(self.state, wait=True))
        self.assertEqual(exam.summary(self.state)["completed"], 1)
        data = BytesIO()
        torch.save(self.state, data)
        data.seek(0)
        saved = torch.load(data, weights_only=True, map_location="cpu")
        self.assertTrue((saved["candidate"]["model"]["0.weight"] == .125).all())
        self.assertEqual(saved["scores"], {1: (2, 1)})
        self.pool.wave.side_effect = lambda fn, jobs: [(i, (1, 0) if i is not None else None)
                                                      for _, _, i, *_ in jobs]
        self.runner.schedule(saved, 2)
        self.assertEqual(self.runner.indices, [0, 2])
        self.runner.poll(saved, wait=True)
        while not saved["done"]:
            self.runner.schedule(saved, 4)
            self.runner.poll(saved, wait=True)
        self.assertEqual(exam.summary(saved)["completed"], exam.CONFIRMED)

    def test_stable_lane_for_last_long_match_and_parked_match_reassignment(self):
        self.state = results()
        self.state["candidate"], self.state["champion"] = self.candidate, self.champion
        self.state["done"] = False
        self.state["scores"] = {i: v for i, v in self.state["scores"].items() if i < exam.TOTAL}
        for i in (3, 5, 7):
            del self.state["scores"][i]
        self.pool.wave.side_effect = lambda fn, jobs: [(i, (1, 0) if i == 3 else None)
                                                      for _, _, i, *_ in jobs]
        self.runner.schedule(self.state, 3)
        self.runner.poll(self.state, wait=True)
        self.runner.schedule(self.state, 3)
        self.assertEqual(self.runner.indices, [None, 5, 7])
        self.runner.poll(self.state, wait=True)
        self.runner.schedule(self.state, 1)
        self.assertEqual(self.runner.indices, [5])

    def test_existing_screen_extends_then_resumes_only_unfinished_confirmation(self):
        state = self.state
        state["scores"] = {i: (1, 0) for i in range(exam.TOTAL-1)}
        self.pool.wave.side_effect = lambda fn, jobs: [(i, (1, 0)) for _, _, i, *_ in jobs]
        self.runner.schedule(state, 4)
        self.assertEqual(self.runner.indices, [71])
        self.runner.poll(state, wait=True)
        self.assertFalse(state["done"])
        self.assertEqual(exam.summary(state)["phase"], "confirmation")
        self.runner.schedule(state, 3)
        self.assertEqual(self.runner.indices, [72, 73, 74])
        self.runner.poll(state, wait=True)
        saved = BytesIO()
        torch.save(state, saved)
        saved.seek(0)
        restored = torch.load(saved, weights_only=True, map_location="cpu")
        self.runner.schedule(restored, 2)
        self.assertEqual(self.runner.indices, [75, 76])
        self.runner.poll(restored, wait=True)
        self.assertEqual(exam.summary(restored)["completed"], 77)
        self.runner.poll(self.state, wait=True)
