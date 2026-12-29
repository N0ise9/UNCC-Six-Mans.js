"""Competitive progress, disjoint exams, pressure retests and checkpoint integrity."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

import competitive_course as c
import competitive_train as trainer
import competitive_precision as precision
from contested_starts import AREAS
from match_opponents import NAMES


def outcome(size, passed=True):
    return size, passed, {"Contest": True, "Follow-up": passed}


def rows(area, n, failures=0):
    sizes = c.modes(area)
    return [outcome(sizes[(i//2) % len(sizes)], i >= failures) for i in range(n)]


class Curriculum(TestCase):
    def setUp(self):
        self.r = c.new_course(42)
        self.state = c.fresh_state()
        self.skill = c.current(self.r)

    def test_matches_live_lessons_and_shrinks_opponent_delay(self):
        self.assertEqual(tuple(c.AREAS), AREAS)
        self.assertEqual(self.r["certificates"], 84)
        tier, delay, rate = 0, 401, 0.
        for level in range(1, 8):
            self.assertEqual(self.skill["tier"], level)
            self.assertLess(self.skill["delayMs"], delay)
            self.assertGreater(self.skill["requiredRate"], rate)
            tier, delay, rate = level, self.skill["delayMs"], self.skill["requiredRate"]
            c.practise(self.r, self.state, rows("kickoff", c.WINDOW))
            self.assertEqual(self.state["pending"]["kind"], "placement")
            c.assessed(self.r, self.state, rows("kickoff", c.WINDOW))
        self.assertEqual((tier, delay, rate), (7, 0, .98))
        self.assertFalse(self.skill["qualified"])
        self.assertEqual(self.state["pending"]["kind"], "exam")
        c.assessed(self.r, self.state, rows("kickoff", 599))
        self.assertFalse(self.skill["qualified"])
        c.assessed(self.r, self.state, [outcome(3)])
        self.assertTrue(self.skill["qualified"])
        self.assertEqual(self.r["active"], "defense")

    def test_overall_pass_cannot_hide_a_failed_mode_or_criterion(self):
        cases = rows("kickoff", c.EXAM)
        for i in [0, 1, 6, 7]:
            cases[i] = outcome(1, False)
        self.assertTrue(c.qualified(c.score(cases), "kickoff", 600, .98))
        cases[12] = outcome(1, False)
        result = c.score(cases)
        self.assertGreater(result["passed"], 588)
        self.assertFalse(c.qualified(result, "kickoff", 600, .98))
        result = c.score(rows("kickoff", 600))
        result["checks"]["Contest"] = 587
        self.assertFalse(c.qualified(result, "kickoff", 600, .98))

    def test_exam_freezes_learning_then_retains_failed_result_during_remediation(self):
        c.set_tier(self.skill, 7)
        c.begin(self.r, self.state, "exam", "kickoff")
        with self.assertRaises(ValueError):
            c.practise(self.r, self.state, [outcome(1)])
        c.assessed(self.r, self.state, rows("kickoff", 600, 13))
        self.assertFalse(self.skill["exam"]["qualified"])
        self.assertIsNone(self.state["pending"])
        c.practise(self.r, self.state, [outcome(1)])
        self.assertEqual(self.skill["exam"]["passed"], 587)
        self.assertEqual(self.r["active"], "kickoff")

    def test_extra_practice_for_a_weak_mode_never_changes_exam_balance(self):
        c.begin(self.r, self.state, "placement", "kickoff")
        c.assessed(self.r, self.state, [outcome(s, s != 3) for s, *_ in rows("kickoff", 120)])
        self.assertEqual(self.skill["focusMode"], 3)
        practice = c.plan(self.r, self.state, 12)
        self.assertEqual(sum(j[1] == 3 for j in practice), 8)
        self.assertEqual({j[1] for j in practice}, {1, 2, 3})
        c.begin(self.r, self.state, "placement", "kickoff")
        self.assertEqual(sum(j[1] == 3 for j in c.plan(self.r, self.state, 12)), 4)

    def test_rehearse_full_speed_on_both_colors_but_keep_placement_fixed(self):
        jobs = []
        for _ in range(10):
            wave = c.plan(self.r, self.state, 12)
            jobs.extend(wave)
            c.practise(self.r, self.state, [outcome(j[1]) for j in wave])
        full = [(j[1], j[2]) for j in jobs if j[3] == 7]
        self.assertEqual(len(full), 30)
        self.assertEqual(len(set(full)), 6)
        self.assertTrue(all(j[3] == 1 for j in c.plan(self.r, self.state, 12)))

    def test_separate_fresh_seeds_and_resumable_pressure_exam_both_colors(self):
        seen = {j[-2] for j in c.plan(self.r, self.state, 12)}
        for area in c.AREAS:
            self.r["active"] = area
            c.set_tier(c.current(self.r), 7)
            c.begin(self.r, self.state, "exam", area)
            combinations = set()
            while self.state["pending"]:
                jobs = c.plan(self.r, self.state, 11)
                self.assertEqual(jobs, c.plan(self.r, deepcopy(self.state), 11))
                for a, size, side, tier, seed, train in jobs:
                    combinations.add((size, side))
                    self.assertFalse(train)
                    self.assertEqual(tier, 7)
                    self.assertNotIn(seed, seen)
                    seen.add(seed)
                c.assessed(self.r, self.state, [outcome(j[1]) for j in jobs])
            self.assertEqual(combinations, {(m, s) for m in c.modes(area) for s in (0, 1)})
            c.current(self.r, area)["qualified"] = False

    def test_retention_fails_then_rechecks_other_skills_on_recovered_model(self):
        for area in ("kickoff", "defense"):
            c.set_tier(c.current(self.r, area), 7)
        self.skill["qualified"] = True
        self.r["active"] = "defense"
        c.begin(self.r, self.state, "exam", "defense")
        c.assessed(self.r, self.state, rows("defense", 600))
        self.assertEqual(self.r["assessing"], "kickoff")
        c.assessed(self.r, self.state, rows("kickoff", 300, 10))
        self.assertEqual(self.r["active"], "kickoff")
        self.assertFalse(self.skill["qualified"])
        c.begin(self.r, self.state, "exam", "kickoff")
        c.assessed(self.r, self.state, rows("kickoff", 600))
        self.assertEqual(self.r["assessing"], "defense")
        c.assessed(self.r, self.state, rows("defense", 300))
        self.assertEqual(self.r["active"], "challenge")

    def test_missing_final_credit_or_evaluation_paths_cannot_enter_training(self):
        train = ("kickoff", 1, 0, 7, 13, True)
        game = dict(area="kickoff", mode=1, side=0, tier=7, training=True, source="contested",
                    checks={"Contest": True}, passed=True, paths=[[(None, .1, False)]],
                    counts=dict(decisions=1), rival=NAMES[-1])
        with self.assertRaisesRegex(ValueError, "trajectory"):
            c.validate([game], [train])
        game["training"] = False
        with self.assertRaisesRegex(ValueError, "training path"):
            c.validate([game], [(*train[:-1], False)])
        with self.assertRaisesRegex(ValueError, "practice"):
            trainer.learn(None, [game])
        game.update(paths=[], passed=False)
        with self.assertRaisesRegex(ValueError, "evidence"):
            c.validate([game], [(*train[:-1], False)])

    def test_precision_records_every_result_without_replacing_failures(self):
        marks = [dict(qualified=p, passed=600 if p else 587, total=600) for p in [False, True, True, True]]
        with patch.object(precision, "check", side_effect=marks) as check:
            for _ in range(4):
                precision.recheck(Path("."), None, self.r, self.state)
        self.assertEqual(self.r["mechanical"]["failed"], ["driving"])
        self.assertEqual(self.r["mechanical"]["checked"], 1)
        self.assertEqual(check.call_args.args[-2:], ("car_control", 0))

    def test_persisted_state_reproduces_pending_exam(self):
        c.set_tier(self.skill, 7)
        c.begin(self.r, self.state, "exam", "kickoff")
        c.assessed(self.r, self.state, rows("kickoff", 24))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "check.pt"
            torch.save((self.r, self.state), path)
            loaded = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(c.plan(*loaded, 12), c.plan(self.r, self.state, 12))
