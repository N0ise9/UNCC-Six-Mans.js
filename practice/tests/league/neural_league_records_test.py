"""Skill records are independent of titles, recent history and rollout sampling."""
from copy import deepcopy
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import torch
import league_exam as exam
from league_records import Records, REGULATION
from tests.league.neural_league_exam_test import snapshots


def attempt(update, wins=8, against=5, *, overtime=0):
    state = exam.begin({"update": update}, {"update": 0}, seed=423+update)
    state["done"] = True
    for i, (mode, _, _, pairing) in enumerate(exam._plan(state["seed"])):
        if pairing == "candidateNexto":
            state["scores"][i] = (2, against)
            state["evidence"][i] = (wins, 20, 4, 1, 2, 8, overtime)
        else:
            state["scores"][i] = (0, 2)
    return state


class Leaders(TestCase):
    def test_holds_skills_independently_after_an_overall_loss(self):
        records = Records()
        old = attempt(1)
        self.assertFalse(exam.summary(old)["promote"])
        records.consider(old)
        self.assertEqual(len(records.snapshots), 1)
        improved = attempt(2, wins=12, against=9)
        for i, (mode, *_) in enumerate(exam._plan(improved["seed"])):
            if mode == 3 and i in improved["evidence"]:
                improved["evidence"][i] = old["evidence"][1]
        records.consider(improved)
        for mode, group in records.report().items():
            self.assertEqual(group["defense"], dict(update=1, value=5., games=8))
            self.assertEqual(group["kickoffs"]["update"], 1 if mode == "3" else 2)
            self.assertEqual(group["kickoffs"]["value"], 40 if mode == "3" else 60)
            self.assertEqual(group["control"]["value"], 20)
            self.assertEqual(group["finishing"]["value"], 25)
            self.assertEqual(group["attack"]["value"], 2)
            self.assertEqual(group["shots"]["value"], 4)
        self.assertEqual([s["update"] for s in records.snapshots], [1, 2])
        improved["candidate"]["update"] = 40
        self.assertEqual(records.snapshots[1]["update"], 2)
        restored = BytesIO()
        torch.save(records.state(), restored)
        restored.seek(0)
        again = Records(torch.load(restored, weights_only=True))
        self.assertEqual(again.report(), records.report())
        again.consider(attempt(3, wins=13, against=8))
        self.assertEqual([s["update"] for s in again.snapshots], [1, 3])

    def test_uneven_result_and_ties_do_not_displace_best(self):
        leaders = Records()
        leaders.consider(attempt(1))
        old = leaders.report()
        leaders.consider(attempt(2))
        self.assertEqual(leaders.report(), old)
        noisy = attempt(3, wins=20, against=1)
        for i in noisy["evidence"]:
            if i < exam.TOTAL//2:
                noisy["evidence"][i] = (7, 20, 4, 1, 2, 8, 0)
                noisy["scores"][i] = (2, 6)
        leaders.consider(noisy)
        self.assertEqual(leaders.report(), old)
        leaders.consider(attempt(4, wins=10, against=4))
        self.assertEqual(leaders.report()["2"]["defense"]["update"], 4)
        self.assertEqual(leaders.report()["2"]["kickoffs"]["update"], 4)

    def test_missing_opportunities_or_missing_old_game_cannot_be_assumed(self):
        leaders = Records()
        rare = attempt(10)
        for i in rare["evidence"]:
            rare["evidence"][i] = (1, 1, 1, 1, 1, 1, 0)
        del rare["evidence"][1]
        leaders.consider(rare)
        self.assertEqual(leaders.report()["1"], {})
        self.assertEqual(set(leaders.report()["2"]), {"defense", "shots", "attack"})
        rare["done"] = False
        with self.assertRaises(ValueError):
            leaders.consider(rare)
        bad = deepcopy(leaders.state())
        bad["drivers"].clear()
        with self.assertRaises(ValueError):
            Records(bad)

    def test_extra_games_ignored_and_overtime_normalized(self):
        leaders = Records()
        sample = attempt(14, overtime=REGULATION)
        for i in range(exam.TOTAL, exam.CONFIRMED):
            sample["scores"][i] = (10, 0)
            sample["evidence"][i] = (20, 20, 10, 10, 10, 0, 0)
        leaders.consider(sample)
        group = leaders.report()["1"]
        self.assertEqual(group["defense"]["value"], 2.5)
        self.assertEqual(group["attack"]["value"], 1)
        self.assertEqual(group["kickoffs"]["value"], 40)

    def test_slice_returns_only_candidate_nexto_evidence_during_screen(self):
        c, p = snapshots()
        full = dict(finalStats=dict(kickoffWins=5, kickoffAttempts=10, trackedShots=6,
                                    shotGoals=1, ourPossessions=7, theirPossessions=12),
                    regulation=dict(overtimeTicks=4))
        def game(*_):
            yield full
        with patch("league_exam._game", game), patch("league_exam._score", return_value=(1, 2)):
            for i in (0, 1, 2, exam.TOTAL+1):
                item = exam._slice(None, 12, i, exam._plan(354, True)[i], c, p)
                if i == 1:
                    self.assertEqual(item[2], (5, 10, 6, 1, 7, 12, 4))
                else:
                    self.assertEqual(item, (i, (1, 2)))
