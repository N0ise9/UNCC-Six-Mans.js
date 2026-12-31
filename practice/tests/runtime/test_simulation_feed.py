import json
import unittest
from collections import Counter
from dataclasses import replace
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory

from arena import Car, Frame
from driver import Driver
from policy import Model, Policy, options


START = Frame(0, Car(1, 0, (0, -1200, 17), (0, 800, 0), pi / 2, 40), (), (0, 0, 93), (0, 0, 0))
STATE, CHOICES = options(START)


def checkpoint(size, action="strike", n=12):
    key = f"{size}/{STATE.split('/', 1)[1]}/{action}"
    return Model({key: (1.0, n)}, Counter(drills=1, updates=n))


def combined(parts, revision):
    values = {key: value for part in parts.values() for key, value in part.values.items()}
    modes = {str(size): part.counts for size, part in parts.items()}
    return Model(values, sum(modes.values(), Counter()), modes, revision)


class SimulationFeedTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.matches = self.home / "matches.json"
        self.accepted = self.home / "validated.json"
        self.candidate = self.home / "training.json"
        self.receipt = self.home / "driver.json"

    def test_live_driver_picks_up_promotion_without_resetting_the_play(self):
        checkpoint(1).save(self.candidate)
        checkpoint(1, "control").save(self.accepted)  # earlier solo-only format
        driver = Driver(path=self.matches)
        driver.policy.explore = 0
        self.assertFalse(self.receipt.exists())
        driver.step(START)
        self.assertEqual(driver.action, "control")
        self.assertEqual(json.loads(self.receipt.read_text())["revision"], "legacy")
        revision = "ab" * 16
        accepted = combined({1: checkpoint(1), 2: checkpoint(2)}, revision)
        accepted.save(self.accepted)
        for i in range(1, 25):
            driver.step(replace(START, time=i * 0.4))
        self.assertEqual(driver.action, "control")
        self.assertEqual(driver.policy.prior.revision, "legacy")
        live = driver.policy.model
        pending = list(driver.policy.history)
        updates = live.counts["updates"]
        self.assertGreater(updates, 0)
        self.assertTrue(pending)
        driver.step(replace(START, time=10))
        self.assertEqual(driver.action, "strike")
        self.assertIs(driver.policy.model, live)
        self.assertEqual(live.counts["updates"], updates + 1)
        self.assertEqual(list(driver.policy.history)[:-1], pending[1:])
        self.assertEqual(live.counts["sim_changes"], 1)
        receipt = json.loads(self.receipt.read_text())
        self.assertEqual(receipt["revision"], revision)
        self.assertEqual(receipt["by_mode"], accepted.by_mode)
        self.assertNotIn("values", receipt)
        driver.finish((1, 0))
        saved = Model.load(self.matches)
        self.assertEqual(saved, live)
        self.assertGreater(saved.counts["sim_comparisons"], 1)
        self.assertEqual(Model.load(self.accepted), accepted)

    def test_missing_unapproved_or_invalid_model_cannot_replace_good_tactics(self):
        checkpoint(1).save(self.candidate)
        driver = Driver(path=self.matches)
        driver.policy.explore = 0
        driver.step(START)
        self.assertEqual(driver.action, "control")
        self.assertFalse(self.receipt.exists())
        checkpoint(1).save(self.accepted)
        driver.reset()
        driver.step(START)
        self.assertEqual(driver.action, "strike")
        prior, receipt = driver.policy.prior, self.receipt.read_bytes()
        for raw in (None, "{", '{"version":1,"values":{},"counts":{}}',
                    '{"version":1,"values":{"1/space/16/control":[1,10]},"counts":{"updates":11}}'):
            if raw is None:
                self.accepted.unlink()
            else:
                self.accepted.write_text(raw)
            driver.reset()
            driver.step(START)
            self.assertIs(driver.policy.prior, prior)
            self.assertEqual(driver.action, "strike")
            self.assertEqual(self.receipt.read_bytes(), receipt)

    def test_simulation_comparison_keeps_replay_advice_and_ignores_exploration(self):
        policy = Policy(Model(), prior=checkpoint(1), explore=0)
        self.assertEqual(policy.choose(STATE, CHOICES), "strike")
        self.assertTrue(policy.used_simulation and policy.simulation_changed)
        advice = ("strike", "control", 0.14)
        self.assertEqual(policy.choose(STATE, CHOICES, advice), "strike")
        self.assertTrue(policy.used_simulation and policy.used_advice)
        self.assertFalse(policy.simulation_changed)  # replay alone also selects strike
        policy.choose(STATE, ("strike",))
        self.assertFalse(policy.used_simulation)
        policy.explore = 1
        policy.choose(STATE, CHOICES, advice)
        self.assertFalse(policy.used_simulation or policy.simulation_changed or policy.used_advice)

    def test_team_decisions_use_only_the_matching_tactics_and_count_real_comparisons(self):
        combined({2: checkpoint(2), 3: checkpoint(3, "challenge")}, "ef" * 16).save(self.accepted)
        driver = Driver(path=self.matches)
        driver.policy.explore = 0
        counts = driver.policy.model.counts
        for size, expected in ((1, "control"), (2, "strike"), (3, "challenge")):
            others = tuple(replace(START.me, id=i, team=i % 2, pos=(0, 3800 if i % 2 else -3800, 17))
                           for i in range(3, 2 * size + 2))
            frame = replace(START, others=others)
            driver.reset()
            driver.step(frame)
            self.assertEqual(driver.action, expected)
            self.assertEqual(counts["sim_comparisons"], size - 1)
            self.assertEqual(counts["sim_changes"], size - 1)
        driver.policy.explore = 1
        driver.step(replace(frame, time=0.4))
        self.assertEqual(counts["sim_comparisons"], 2)
        self.assertEqual(counts["sim_changes"], 2)
