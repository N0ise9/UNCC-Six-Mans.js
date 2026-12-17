from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from policy import Model
from replay_prior import ReplayBook
import train


class GenerationTests(TestCase):
    def setUp(self):
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.multiple(train, HOME=home, BATCH=home / "batch.json"))
        self.enterContext(patch("builtins.print"))
        self.history = home / "generations.json"
        self.book = ReplayBook(home / "replays.json")
        self.experience = Model({"1/space/0/control": (0.5, 10)}, Counter(updates=10))
        self.current = {s: Model() for s in train.SIZES}
        self.next = {s: Model() for s in train.SIZES}
        self.results = {str(s): {"accepted": s == 1, "skills": {"accepted": s == 2}} for s in train.SIZES}
        self.calls = []

    def run_check(self):
        train.benchmark(self.current, self.next, self.experience, self.book, self.results)

    def score(self, model, opponent, count, seed, *, train, book, size, progress, experience, outcomes):
        self.assertFalse(train)
        self.assertIs(book, self.book)
        self.assertIs(experience, self.experience)
        self.assertEqual(opponent, Model())
        self.assertEqual(count, 96)
        self.calls.append((size, seed))
        if model is self.next[size]:
            outcomes.extend([1, 0, -1, 1])
        else:
            self.assertIs(model, self.current[size])
            outcomes.extend([-1, 1, -1, 0])
        outcomes.extend([0] * (count - len(outcomes)))
        progress(count)
        return Counter(drills=count, scored=outcomes.count(1), conceded=outcomes.count(-1), with_touch=52)

    def test_matching_reference_starts_and_results_are_comparable_across_generations(self):
        with patch("train.run_drills", side_effect=self.score):
            self.run_check()
            self.run_check()
        expected = [(s, train.REFERENCE_SEEDS[s]) for s in train.SIZES for _ in range(2)]
        self.assertEqual(self.calls, expected * 2)
        rows = json.loads(self.history.read_bytes())["rows"]
        self.assertEqual([r["generation"] for r in rows], [1, 2])
        for size in train.SIZES:
            mode = rows[0]["by_mode"][str(size)]
            self.assertEqual((mode["better"], mode["worse"]), (2, 1))
            self.assertEqual((mode["accepted"], mode["timing"]), (size == 1, size == 2))
            self.assertEqual(mode["current"]["conceded"], 2)
            self.assertEqual(mode["next"]["scored"], 2)
        self.assertNotIn("control", self.history.read_text())
        self.assertEqual(json.loads(train.BATCH.read_bytes())["completed"], 576)

    def test_partial_result_or_unreadable_history_does_not_overwrite_completed_comparisons(self):
        with patch("train.run_drills", side_effect=self.score):
            self.run_check()
        saved = self.history.read_bytes()
        with patch("train.run_drills", return_value=Counter(drills=96)), self.assertRaises(ValueError):
            self.run_check()
        self.assertEqual(self.history.read_bytes(), saved)
        self.history.write_text('{"version":2}')
        with self.assertRaises(ValueError):
            self.run_check()
        self.assertEqual(self.history.read_text(), '{"version":2}')

    def test_frozen_reference_never_changes_weights_or_learns_from_its_trials(self):
        candidate = Model({"1/space/0/control": (0.8, 9)}, Counter(updates=9))
        frozen = deepcopy((self.experience, candidate))
        outcomes = []
        result = train.run_drills(candidate, Model(), 4, 465, train=False, experience=self.experience,
                                  outcomes=outcomes, book=self.book)
        self.assertEqual((self.experience, candidate), frozen)
        self.assertEqual(len(outcomes), result["drills"])
        self.assertEqual(sum(outcomes), result["scored"] - result["conceded"])
        with self.assertRaises(ValueError):
            train.run_drills(candidate, Model(), 1, 465, train=True, experience=self.experience)

    def test_window_retains_monotonic_generation_numbers(self):
        rows = [{"generation": i} for i in range(1, 1001)]
        self.history.write_text(json.dumps({"version": 1, "benchmark": 1, "rows": rows}))
        with patch("train.run_drills", side_effect=self.score):
            self.run_check()
        kept = json.loads(self.history.read_bytes())["rows"]
        self.assertEqual((len(kept), kept[0]["generation"], kept[-1]["generation"]), (1000, 2, 1001))
