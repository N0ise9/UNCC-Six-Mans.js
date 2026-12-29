"""Regression tests for independent, resumable league assessments."""
from concurrent.futures import Future
from io import BytesIO
from pathlib import Path
from queue import Queue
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
    def test_scheduling_fast_path_preserves_inputs_and_trajectory_with_fixed_commands(self):
        from arena import Controls
        from match_free_play import Adapter, _rollout
        from match_exchange import Exercise
        from match_regulation import Regulation
        from simulation import Simulation
        candidate, champ = snapshots()
        a, b = exam.driver(candidate), exam.driver(champ)
        exercise = Exercise("kickoff", "regulation", "self", weights=b)
        observed = []
        original = Simulation.step_neural

        class ShortClock(Regulation):
            def advance(self, end, score):
                super().advance(end, score)
                if self.ticks >= 90:
                    self.done = True

        def action(driver, frame, *_args, **_kwargs):
            # Every team gets the same fixed controls on both passes. Check
            # each driver's last executed command, including brake pulses.
            observed.append((frame, driver.previous))
            tick = round(frame.time*15)
            return Controls(throttle=1. if tick < 30 else -.4, boost=tick < 28,
                            jump=tick in (26, 33)), None

        def step(sim, *args, **kwargs):
            result = original(sim, *args, **kwargs)
            observed.append(tuple(sim.frame(i) for i in range(2)))
            return result

        with patch("match_free_play.Regulation", ShortClock), patch.object(Adapter, "step", action), \
                patch.object(Simulation, "step_neural", step):
            def run(fast):
                observed.clear()
                game = _rollout(Path("."), None, a, 1, 0, exercise, 8731, 300, False, False, 0,
                                exam_interval=15, league=fast, score_only=fast)
                *slices, final = game
                self.assertEqual("finalStats" in final, not fast)
                return observed.copy(), slices, final["regulation"], final["counts"]["decisions"]

            self.assertEqual(run(False), run(True))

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
        self.pool = Mock(workers=4, lanes=[None]*4, sizes={})
        self.runner = exam.Examiner(Path("."), self.pool)
        self.queue = Queue()
        self.requests = []
        self.pool.submit_slice.side_effect = self.submit
        self.addCleanup(self.release)
        self.candidate, self.champion = snapshots()
        self.state = exam.begin(self.candidate, self.champion, 42)

    def submit(self, lane, function, job):
        future = Future()
        self.requests.append(future)
        self.queue.put((lane, job, future))
        return future

    def release(self):
        if self.runner.round:
            self.runner.round.stop.set()
        for future in self.requests:
            if not future.done():
                future.set_exception(RuntimeError("Test finished"))
        self.runner.close()

    def take(self):
        return self.queue.get(timeout=5)

    @staticmethod
    def finish(job, score=None):
        _, args, future = job
        future.set_result((1000, (args[2], score)))

    def test_fast_lane_advances_without_waiting_for_gpu_or_slow_lane(self):
        self.candidate["model"]["0.weight"].zero_()
        self.runner.schedule(self.state, 2)
        slow, fast = self.take(), self.take()
        self.assertTrue((fast[1][4].weights[0] == .125).all())
        self.assertFalse(self.runner.poll(self.state))
        self.finish(fast)
        continuation = self.take()
        self.assertEqual(continuation[:1], fast[:1])
        self.assertEqual(continuation[1][1:4], fast[1][1:4])
        self.assertEqual(continuation[1][-2:], (None, None))
        self.finish(continuation, (2, 1))
        subsequent = self.take()
        self.assertEqual(subsequent[0], fast[0])
        self.assertNotEqual(subsequent[1][2], fast[1][2])
        self.assertTrue(self.runner.poll(self.state))
        self.assertEqual(self.state["scores"], {fast[1][2]: (2, 1)})
        self.assertIsNotNone(self.runner.future)
        self.assertFalse(slow[2].done())
        self.runner.round.stop.set()
        self.finish(slow)
        self.finish(subsequent)
        self.runner.poll(self.state, wait=True)
        data = BytesIO()
        torch.save(self.state, data)
        data.seek(0)
        saved = torch.load(data, weights_only=True, map_location="cpu")
        self.assertTrue((saved["candidate"]["model"]["0.weight"] == .125).all())
        self.assertGreater(saved["activeSeconds"], 0)
        self.runner.schedule(saved, 3)
        first = [self.take() for _ in range(3)]
        self.assertNotIn(fast[1][2], [j[1][2] for j in first])
        self.runner.round.stop.set()
        for j in first:
            self.finish(j, (1, 0))
        self.runner.poll(saved, wait=True)
        self.assertEqual(len(saved["scores"]), 4)

    def test_stable_lane_for_last_long_match_and_parked_match_reassignment(self):
        state = self.state
        state["scores"] = {i:(0, 1) for i in range(exam.TOTAL) if i not in (3, 5, 7)}
        self.runner.schedule(state, 3)
        a, b, c = [self.take() for _ in range(3)]
        self.finish(a, (1, 0))
        self.finish(c)
        again = self.take()
        self.assertEqual(again[0], c[0])
        self.assertEqual(again[1][2], c[1][2])
        self.runner.schedule(state, 1)
        self.finish(b, (1, 0))
        self.finish(again)
        moved = self.take()
        self.assertEqual(moved[0], 0)
        self.assertEqual(moved[1][2], c[1][2])
        self.assertIsNotNone(moved[1][4])
        self.finish(moved, (0, 1))
        self.runner.future.result(timeout=3)
        self.runner.poll(state)
        self.assertTrue(state["done"])
        self.assertEqual(exam.summary(state)["completed"], 72)

    def test_existing_screen_extends_then_resumes_only_unfinished_confirmation(self):
        state = self.state
        state.pop("activeSeconds")  # Existing partially graded legacy exam.
        state["scores"] = {i: (1, 0) for i in range(exam.TOTAL-1)}
        self.runner.schedule(state, 4)
        last = self.take()
        self.assertEqual(last[1][2], 71)
        self.finish(last, (1, 0))
        self.runner.future.result(timeout=3)
        self.runner.poll(state)
        self.assertFalse(state["done"])
        self.assertEqual(exam.summary(state)["phase"], "confirmation")
        self.assertNotIn("activeSeconds", exam.summary(state))
        self.runner.schedule(state, 3)
        first = [self.take() for _ in range(3)]
        self.runner.round.stop.set()
        for item in first:
            self.assertGreaterEqual(item[1][2], 72)
            self.finish(item, (1, 0))
        self.runner.poll(state, wait=True)
        saved = BytesIO()
        torch.save(state, saved)
        saved.seek(0)
        restored = torch.load(saved, weights_only=True, map_location="cpu")
        self.runner.schedule(restored, 2)
        for _ in range(69):
            pending = self.take()
            self.assertNotIn(pending[1][2], state["scores"])
            self.finish(pending, (1, 0))
        self.runner.future.result(timeout=5)
        self.runner.poll(restored)
        self.assertEqual(exam.summary(restored)["completed"], exam.CONFIRMED)

    def test_lost_process_replays_only_unfinished_starts(self):
        from concurrent.futures.process import BrokenProcessPool
        state = self.state
        self.pool.restarts = 0
        self.runner.schedule(state, 1)
        first = self.take()
        self.finish(first, (0, 1))
        second = self.take()
        second[2].set_exception(BrokenProcessPool("interrupted"))
        retry = self.take()
        self.assertEqual(retry[1][2], second[1][2])
        self.assertIsNotNone(retry[1][4])
        self.runner.round.stop.set()
        self.finish(retry, (2, 1))
        self.runner.poll(state, wait=True)
        self.assertEqual(sorted(state["scores"]), sorted((first[1][2], second[1][2])))
        self.assertEqual(self.pool.restarts, 1)
