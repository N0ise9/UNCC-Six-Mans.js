"""Independent direct qualification and read-only Nexto benchmarks."""
from concurrent.futures import Future
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

import league_exam as exam


def start(kind):
    return exam.begin({"update": 120}, {"update": 80}, 41329, kind=kind)


class SplitExam(TestCase):
    def test_champion_keeps_exact_initial_and_fresh_draws(self):
        for fresh, expected in ((False, 24), (True, 72)):
            jobs = exam._plan(41329, fresh, kind="champion")
            self.assertEqual(len(jobs), expected)
            self.assertEqual(jobs, [job for job in exam._plan(41329, fresh) if job[-1] == "headToHead"])
        first = exam._plan(41329, kind="champion")
        self.assertEqual(jobs[:24], first)
        self.assertTrue({draw for _, draw, *_ in first}.isdisjoint(draw for _, draw, *_ in jobs[24:]))

    def test_champion_screen_extension_and_fresh_sign_test(self):
        state = start("champion")
        self.assertEqual(exam.summary(state)["total"], 24)
        state["scores"] = dict.fromkeys(range(24), (1, 0))
        qualifying = exam.summary(state)
        self.assertEqual((qualifying["completed"], qualifying["total"]), (24, 72))
        self.assertIsNone(qualifying["promote"])
        state["scores"].update({i: (4, 0) if i % 2 == 0 or i < 32 else (0, 1) for i in range(24, 72)})
        state["done"] = True
        split = exam.summary(state)
        self.assertEqual(split["headToHead"]["games"], 72)
        self.assertFalse(split["promote"])
        self.assertIn("mirrored", split["reason"])
        self.assertEqual(exam.strength(split)["headToHead"]["games"], 24)
        state["scores"].update(dict.fromkeys(range(24, 72), (1, 0)))
        win = exam.summary(state)
        self.assertTrue(win["promote"])
        self.assertEqual(win["candidateNexto"]["games"], 0)
        self.assertEqual(win["championNexto"]["games"], 0)
        self.assertEqual(win["kind"], "champion")
        self.assertEqual(win["initial"]["headToHead"]["games"], 24)

    def test_nexto_is_a_balanced_measurement_even_if_the_candidate_sweeps(self):
        state = start("nexto")
        jobs = exam._plan(state["seed"], kind="nexto")
        self.assertEqual(jobs, exam._plan(state["seed"], True, kind="nexto"))
        self.assertEqual(len(jobs), 12)
        self.assertEqual({job[-1] for job in jobs}, {"candidateNexto"})
        for mode in (1, 2, 3):
            sides = [{draw for m, draw, side, _ in jobs if (m, side) == (mode, t)} for t in (0, 1)]
            self.assertEqual(len(sides[0]), 2)
            self.assertEqual(*sides)
        for score in ((30, 0), (0, 30)):
            state.update(done=True, scores=dict.fromkeys(range(12), score))
            report = exam.summary(state)
            self.assertEqual(report["phase"], "benchmark")
            self.assertEqual(report["kind"], "nexto")
            self.assertEqual(report["total"], 12)
            self.assertEqual(report["candidateNexto"]["games"], 12)
            self.assertEqual(report["headToHead"]["games"], 0)
            self.assertIsNone(report["promote"])
            self.assertNotIn("initial", report)
            with self.assertRaises(ValueError):
                exam.strength(report)

    def test_sparse_legacy_screen_resumes_exact_jobs_after_split(self):
        state = start("legacy")
        state.update(scores={i: (i, 0) for i in range(72) if i % 4}, activeSeconds=825.2)
        state["evidence"][1] = {"touches": 7}
        saved = deepcopy(state)
        direct, benchmark = exam.separate(state)
        self.assertEqual(state, saved)
        jobs = exam._plan(state["seed"])
        for part, pairing, limit in ((direct, "headToHead", 24), (benchmark, "candidateNexto", 12)):
            selected = [i for i, job in enumerate(jobs) if job[-1] == pairing][:limit]
            self.assertEqual(part["scores"], {i: (old, 0) for i, old in enumerate(selected) if old % 4})
            self.assertEqual(part["seed"], state["seed"])
            self.assertEqual(part["evidence"], {})
            self.assertEqual(part["activeSeconds"], 0.)
            self.assertFalse(part["done"])
            self.assertEqual(exam.summary(part)["total"], limit)

    def test_legacy_conversion_can_complete_without_waiting_for_external_games(self):
        state = start("legacy")
        jobs = exam._plan(state["seed"], True)
        state.update(scores={i: (1, 0) for i, job in enumerate(jobs)
                             if i < exam.TOTAL or job[-1] == "headToHead"})
        direct, benchmark = exam.separate(state)
        self.assertTrue(direct["done"] and benchmark["done"])
        self.assertTrue(exam.summary(direct)["promote"])
        self.assertIsNone(exam.summary(benchmark)["promote"])
        state["scores"].pop(len(jobs)-1)
        direct, benchmark = exam.separate(state)
        self.assertFalse(direct["done"])
        self.assertEqual(exam.summary(direct)["completed"], 71)
        self.assertTrue(benchmark["done"])

    def test_malformed_or_premature_scores_are_rejected(self):
        with self.assertRaises(ValueError):
            start("other")
        for kind, index in (("champion", 24), ("champion", 72), ("nexto", 12)):
            state = start(kind)
            state["scores"][index] = (1, 0)
            with self.assertRaises(ValueError):
                exam.summary(state)
        state = start("legacy")
        state["scores"][2] = (-1, 3)  # Even discarded external games require validation.
        with self.assertRaises(ValueError):
            exam.separate(state)
        with self.assertRaises(ValueError):
            exam.separate(start("nexto"))

    def test_worker_resumes_one_unfinished_benchmark_without_champion_or_evidence(self):
        benchmark = start("nexto")
        benchmark["scores"] = dict.fromkeys(range(11), (0, 3))
        pool = Mock(workers=1, lanes=[None], sizes={})
        runner = exam.Examiner(None, pool)
        self.addCleanup(runner.close)

        def submit(lane, function, payload):
            finished = Future()
            finished.set_result((1000, function(*payload)))
            return finished

        pool.submit_slice.side_effect = submit

        def game(home, candidate, champion, job, score_only):
            self.assertIsNone(champion)
            self.assertEqual(job[-1], "candidateNexto")
            self.assertTrue(score_only)
            yield {"remaining": 10}
            yield {"final": True}

        with patch("league_workers.league_capacity"), patch("league_exam._game", game), \
                patch("league_exam.driver") as driver, patch("league_exam._score", return_value=(2, 1)):
            runner.schedule(benchmark, 1)
            runner.future.result(timeout=5)
            runner.poll(benchmark)
            driver.assert_called_once_with(benchmark["candidate"])
        self.assertEqual(pool.submit_slice.call_count, 2)
        self.assertTrue(benchmark["done"])
        self.assertEqual(exam.summary(benchmark)["candidateNexto"]["wins"], 1)
        self.assertEqual(benchmark["evidence"], {})

    def test_workers_extend_champion_round_without_scheduling_external_games(self):
        state = start("champion")
        state["scores"] = dict.fromkeys(range(23), (1, 0))
        pool = Mock(workers=1, lanes=[None], sizes={})
        runner = exam.Examiner(None, pool)
        self.addCleanup(runner.close)
        jobs = {}

        def submit(lane, function, payload):
            _, _, index, assignment, *_ = payload
            self.assertNotIn(index, jobs)
            jobs[index] = assignment
            done = Future()
            done.set_result((1000, (index, (3, 1))))
            return done

        pool.submit_slice.side_effect = submit
        with patch("league_workers.league_capacity"), patch("league_exam.driver"):
            for expected in (24, 72):
                runner.schedule(state, 1)
                runner.future.result(timeout=5)
                runner.poll(state)
                self.assertEqual(len(state["scores"]), expected)
        self.assertEqual(jobs, dict(enumerate(exam._plan(state["seed"], True, kind="champion")[23:], 23)))
        self.assertTrue(exam.summary(state)["promote"])
