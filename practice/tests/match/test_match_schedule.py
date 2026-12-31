"""Continuous competition checks using deterministic results and no live data."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from match_train import EVERY, SCRIPT, STARTS, describe, evaluate, initial, seed


def report(round_number):
    state = initial()
    # describe() runs before the update, evaluate() runs after it.
    state.update(stage=7, generation=(99+round_number)*EVERY,
                 evaluations=99+round_number, stageUpdates=(round_number+1)*EVERY-1,
                 approvedGeneration=1024)
    describe(state)
    state["stageUpdates"] += 1
    return state


def result(goals):
    return dict(skills={}, counts=dict(games=1, actions=100, goalsFor=max(0, goals),
                goalsAgainst=max(0, -goals), wins=int(goals > 0), draws=int(goals == 0),
                losses=int(goals < 0)))


def run_check(state, score):
    jobs = []

    def simulate(executor, batch):
        jobs.extend(batch)
        return [result(score(j)) for j in batch]

    # The scheduler only needs the retention result from the Torch learner.
    learner = SimpleNamespace(retention=lambda *_: dict(checked=18, passed=18))
    with patch.dict(sys.modules, match_learn=learner), patch("match_train.batch", simulate):
        promoted = evaluate(Path(), None, state, "candidate", "incumbent", True)
    return promoted, jobs


class ContinuousCompetition(TestCase):
    def test_each_mode_sees_every_script_and_short_nexto_start(self):
        scripts, starts = defaultdict(set), defaultdict(list)
        for i in range(9):
            r = report(i)
            promoted, jobs = run_check(r, lambda _: 0)
            self.assertFalse(promoted)
            self.assertEqual(len(jobs), 28)
            self.assertTrue(all(j[3] == r["mode"] and not j[-1] for j in jobs))
            scripts[r["mode"]].add(jobs[12][2])
            starts[r["mode"]].extend(j[5] for j in jobs[24::2])
        for mode in (1, 2, 3):
            self.assertEqual(scripts[mode], set(SCRIPT))
            self.assertCountEqual(starts[mode], STARTS)

    def test_sparse_finalists_get_matched_cross_mode_tests(self):
        by_mode = defaultdict(list)
        r = report(2)
        for turn in range(3):
            incumbent = r["approvedGeneration"]
            promoted, jobs = run_check(r, lambda _: 1)
            self.assertTrue(promoted)
            self.assertEqual(len(jobs), 96)
            self.assertFalse(any(j[-1] for j in jobs))
            confirmation = jobs[24:48]
            candidate = [j for j in jobs[48:] if j[1] == "candidate"]
            reference = [j for j in jobs[48:] if j[1] == "incumbent"]
            self.assertEqual([j[2:] for j in candidate], [j[2:] for j in reference])
            self.assertTrue(all(j[2] == "Nexto" and j[7] == 16 for j in candidate))
            self.assertEqual(len({j[6] for j in jobs[:48]+candidate}), 36)
            for label, tests in (("confirmation", confirmation), ("nexto", candidate)):
                self.assertEqual(len(tests), 24)
                self.assertEqual(Counter(j[5] for j in tests), {s: 4 for s in STARTS})
                self.assertEqual(Counter(j[3] for j in tests), {1: 8, 2: 8, 3: 8})
                for a, b in zip(tests[::2], tests[1::2], strict=True):
                    self.assertEqual((a[4], b[4]), (0, 1))
                    self.assertEqual(a[5:], b[5:])
                    by_mode[label, a[3]].append(a[5])
            self.assertEqual([(b["mode"], b["games"]) for b in r["benchmarks"][-6:]],
                             [(1, 8), (2, 8), (3, 8)]*2)
            self.assertEqual(r["pairedReference"], r["pairedReferences"][r["mode"]-1])
            self.assertEqual([(b["generation"], b["testedAt"], b["mode"], b["games"])
                              for b in r["pairedReferences"]],
                             [(incumbent, r["generation"], i, 8) for i in (1, 2, 3)])
            # Qualifying at the same point in a later mode cycle should
            # still advance the scenario rotation for both tests.
            r["generation"] += 9*EVERY
            r["stageUpdates"] += 9*EVERY
        for starts in by_mode.values():
            self.assertCountEqual(starts, STARTS*2)

    def test_a_large_confirmation_win_cannot_hide_one_weak_mode(self):
        r = report(0)
        promoted, jobs = run_check(r, lambda j: -1 if j[3] == 2 else 1)
        self.assertFalse(promoted)
        self.assertIn("Confirmation slipped in 2v2", r["lastEvaluation"])
        self.assertEqual(r["approvedGeneration"], 1024)
        self.assertEqual(len(jobs), 52)  # Four Nexto screens, no paired final.

    def test_paired_per_mode_goal_and_win_regressions(self):
        for outcomes, expected in (((-1,), True), ((-2,), False), ((-1, -1, -1, 4), False)):
            r = report(0)
            def score(job):
                if job[2] != "Nexto":
                    return 1
                if job[1] == "incumbent":
                    return 0
                if job[3] != 3:
                    return 1
                i = (job[6]-seed(r["generation"], 40, True))*2 + job[4]
                return outcomes[i] if i < len(outcomes) else 0

            promoted, _ = run_check(r, score)
            self.assertEqual(promoted, expected, outcomes)
            if not expected:
                self.assertIn("Matched Nexto slipped in 3v3", r["lastEvaluation"])

    def test_small_per_mode_loss_still_requires_nonnegative_aggregate(self):
        r = report(1)
        def score(j):
            if j[2] != "Nexto":
                return 1
            return -1 if j[1] == "candidate" and not j[4] and not j[6] % 4 else 0
        promoted, _ = run_check(r, score)
        self.assertFalse(promoted)
        self.assertIn("Behind on matched Nexto tests", r["lastEvaluation"])
