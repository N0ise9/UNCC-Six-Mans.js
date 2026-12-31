"""Tests of real frozen driver packets and complete mirrored confirmations."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from league_contenders import Contenders
from league_design_check import packet
from league_exam import CONFIRMED
from league_large import Policy
from tests.league.neural_league_design_live_test import template


def result(update=178343, wins=(11, 15, 16), first=(4, 5, 4), champion=16934):
    def split(wins, n):
        def score(w, games):
            return dict(games=games, wins=w, losses=games-w, draws=0, goalsFor=w, goalsAgainst=games-w)
        return dict(headToHead=score(sum(wins), n*3), modes={
            str(mode): dict(headToHead=score(w, n)) for mode, w in enumerate(wins, 1)})
    return dict(candidateUpdate=update, championUpdate=champion, initial=split(first, 8),
                total=CONFIRMED, completed=CONFIRMED, promote=False, phase="confirmation",
                **split(wins, 24))


class ContenderTests(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.bank = Contenders(self.folder, "source")
        with torch.random.fork_rng(devices=[]):
            self.frozen = packet(Policy(), 178343, template())
        self.frozen["directSpawns"] = 31

    def test_close_candidate_is_preserved_once_with_only_its_strong_modes(self):
        rng = torch.get_rng_state()
        self.assertTrue(self.bank.consider(self.frozen, result()))
        self.assertFalse(self.bank.consider(self.frozen, result()))
        self.assertEqual(self.bank.report(), dict(version=1, count=1, latest=178343,
                                                  best={"2": 178343, "3": 178343}))
        self.assertIsNone(self.bank.best(1))
        before = self.bank.best(2)
        self.frozen["design"]["weights"]["actor.bias"].add_(2.)
        before["design"]["weights"]["actor.bias"].sub_(7.)
        again = Contenders(self.folder, "source")
        restored = again.best(3)
        self.assertEqual(restored["directSpawns"], 31)
        self.assertEqual(restored["design"]["weights"]["actor.bias"][0], 0.)
        self.assertEqual(self.bank.best(2)["design"]["weights"]["actor.bias"][0], 0.)
        self.assertEqual(again.report(), self.bank.report())
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(Contenders(self.folder, "another").report()["count"], 0)
        Policy().load_state_dict(restored["design"]["weights"])

    def test_discard_incomplete_weak_and_unrepeatable_results(self):
        for record in (dict(result(), completed=CONFIRMED-1), dict(result(), promote=None),
                       dict(result(), phase="screen"), result(wins=(12, 12, 12)),
                       result(wins=(15, 15, 15), first=(8, 8, 8))):
            self.assertFalse(self.bank.consider(self.frozen, record))
        self.assertFalse(self.bank.path.exists())
        bad = result()
        bad["headToHead"]["wins"] += 1
        with self.assertRaises(ValueError):
            self.bank.consider(self.frozen, bad)
        with self.assertRaises(ValueError):
            self.bank.consider(self.frozen, result(update=178344))
        self.frozen["design"]["version"] = 1
        with self.assertRaises(ValueError):
            self.bank.consider(self.frozen, result())

    def test_only_direct_confirmation_can_enter_new_archive(self):
        direct = dict(result(), kind="champion", completed=72, total=72)
        for bad in (dict(direct, kind="nexto"), dict(direct, phase="screen"), dict(direct, completed=71)):
            self.assertFalse(self.bank.consider(self.frozen, bad))
        self.assertTrue(self.bank.consider(self.frozen, direct))
        self.assertEqual(Contenders(self.folder, "source").best(2)["update"], self.frozen["update"])

    def test_overall_records_stay_bounded_and_a_specialist_survives(self):
        with patch("league_contenders.save"):
            self.assertTrue(self.bank.consider(self.frozen, result(wins=(18, 8, 8))))
            for k in range(178344, 178351):
                self.assertTrue(self.bank.consider(dict(self.frozen, update=k), result(k)))
        self.assertEqual(set(self.bank.entries), {178343, 178348, 178349, 178350})
        self.assertEqual(self.bank.report()["best"], {"1": 178343, "2": 178350, "3": 178350})

    def test_failed_write_leaves_last_archive_intact(self):
        self.bank.consider(self.frozen, result())
        with patch("academy_train.publish_checkpoint", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.bank.consider(dict(self.frozen, update=178352), result(178352))
        self.assertEqual(self.bank.report(), Contenders(self.folder, "source").report())
        self.assertEqual(list(self.bank.path.parent.iterdir()), [self.bank.path])
        self.assertEqual(self.bank.report()["latest"], 178343)

    def test_archive_must_match_source_and_contain_finite_policy(self):
        self.bank.consider(self.frozen, result())
        saved = torch.load(self.bank.path, map_location="cpu", weights_only=True)
        torch.save(dict(saved, source="different"), self.bank.path)
        with self.assertRaises(ValueError):
            Contenders(self.folder, "source")
        saved["entries"][178343]["packet"]["design"]["weights"]["actor.bias"][0] = float("nan")
        torch.save(saved, self.bank.path)
        with self.assertRaises(ValueError):
            Contenders(self.folder, "source")
