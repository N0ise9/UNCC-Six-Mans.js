import json
import unittest
from dataclasses import replace
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from arena import Car, Frame
from driver import Driver
from policy import Model, Policy
from replay_prior import ReplayBook


KEY = "solo/onBall/0/0/0/1/0/0"


def frame(t):
    return Frame(t, Car(1, 0, (0, 250 - 400 * (1 - t), 17), (0, 400, 0), pi / 2, 45),
                 (Car(2, 1, (0, 1600, 17), (0, 0, 0), -pi / 2, 45),), (0, 500, 93), (0, 0, 0))


class ReplayTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.file = Path(directory.name) / "replays.json"
        self.data = {"version": 1, "library": 10, "local": 1, "models": {
            mode: {"tactics": {}, "motion": {}, "metrics": {}} for mode in ("1", "2", "3")}}

    def publish(self, mode="1", score=0.13):
        self.data["models"][mode]["tactics"][KEY] = ["strike", "control", score]
        self.file.write_text(json.dumps(self.data))

    def drive(self, book):
        driver = Driver(Policy(Model(), explore=0), book=book)
        for i in range(91):
            driver.step(frame(i / 120 + 0.25))
        return driver

    def test_replay_changes_a_real_decision_only_after_matching_history_and_mode(self):
        book = ReplayBook(self.file)
        self.assertEqual(self.drive(book).action, "control")
        self.publish("2")
        book.refresh()
        self.assertEqual(self.drive(book).action, "control")
        self.publish()
        book.refresh()
        driver = self.drive(book)
        self.assertEqual(driver.action, "strike")
        self.assertEqual(driver.policy.model.counts["adjustments"], 1)
        driver.step(replace(frame(1.2), kickoff=True))
        self.assertEqual(driver.action, "challenge")
        self.assertEqual(len(driver.reader.recent), 0)

    def test_decisions_ignore_future_or_broken_measurements(self):
        self.publish()
        driver = Driver(Policy(Model(), explore=0), book=ReplayBook(self.file))
        driver.step(frame(0.5))
        driver.step(frame(1))
        self.assertEqual(driver.action, "control")
        self.assertEqual(driver.policy.model.counts["comparisons"], 0)

    @patch("driver.Model.save", autospec=True)
    def test_hot_refresh_does_not_discard_real_match_updates(self, save):
        book = ReplayBook(self.file)
        path = self.file.with_name("matches.json")
        with patch("driver.MATCH", path), patch("driver.ReplayBook", return_value=book), \
                patch("driver.PROMOTED", path.with_name("validated.json")):
            driver = Driver(path=path)
        driver.policy.explore = 0
        driver.policy.model.counts["scored"] = 4
        driver.step(frame(0))
        self.publish()
        for i in range(1, 110):
            driver.step(frame(i / 10))
        self.assertEqual(book.data["library"], 10)
        self.assertEqual(driver.policy.model.counts["scored"], 4)
        self.assertGreater(driver.policy.model.counts["updates"], 0)
        driver.save()
        self.assertIs(save.call_args.args[0], driver.policy.model)

    def test_bad_update_keeps_the_last_working_table(self):
        self.publish()
        book = ReplayBook(self.file)
        self.file.write_text("{")
        book.refresh()
        self.assertEqual(self.drive(book).action, "strike")
        self.publish(score=1.0)
        book.refresh()
        self.assertEqual(book.data["models"]["1"]["tactics"][KEY][-1], 0.13)

    def test_no_additional_choice_and_strong_live_evidence_wins(self):
        advice = ["strike", "control", 0.14]
        p = Policy(Model({"test/control": (1.3, 60)}), explore=0)
        self.assertEqual(p.choose("test", ("control", "strike"), advice), "control")
        self.assertEqual(p.choose("test", ("cover",), advice), "cover")
        self.assertFalse(p.used_advice)
