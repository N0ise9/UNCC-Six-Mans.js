import json
import unittest
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import train
from arena import Car, Frame
from driver import Driver
from policy import Model, Policy, options
from replay_prior import ReplayBook


START = Frame(0, Car(1, 0, (0, -1200, 17), (0, 800, 0), pi / 2, 40), (), (0, 0, 93), (0, 0, 0))
STATE, CHOICES = options(START)


def checkpoint(size, action="strike", n=12):
    key = f"{size}/{STATE.split('/', 1)[1]}/{action}"
    return Model({key: (1.0, n)}, Counter(drills=1, updates=n))


class SimulationFeedTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.matches = self.home / "matches.json"
        self.accepted = self.home / "validated.json"
        self.candidate = self.home / "training.json"
        self.receipt = self.home / "driver.json"
        self.book = ReplayBook(self.home / "replays.json")
        isolated = patch.multiple(train, HOME=self.home, TRAINING=self.candidate, PROMOTED=self.accepted,
                                  BATCH=self.home / "batch.json", ReplayBook=lambda: self.book)
        isolated.start()
        self.addCleanup(isolated.stop)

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
        accepted = train.combine({1: checkpoint(1), 2: checkpoint(2)}, revision)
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
        train.combine({2: checkpoint(2), 3: checkpoint(3, "challenge")}, "ef" * 16).save(self.accepted)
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

    def test_team_drills_train_the_correct_mode_and_validation_is_frozen(self):
        checkpoint(1).save(self.accepted)
        for size in (2, 3):
            player, opponent = Model(), checkpoint(size)
            before = deepcopy(opponent)
            train.run_drills(player, opponent, 2, 17, train=True, size=size, book=self.book)
            self.assertGreater(player.counts["updates"], 0)
            self.assertTrue(all(key.startswith(f"{size}/") for key in player.values))
            frozen = deepcopy(player)
            train.run_drills(player, opponent, 1, 37, train=False, size=size, book=self.book)
            self.assertEqual(player, frozen)
            self.assertEqual(opponent, before)
        self.assertFalse(self.receipt.exists())
        self.assertFalse(self.matches.exists())

    def test_mixed_batch_promotes_only_winning_mode_and_retains_all_training(self):
        incumbent = {size: checkpoint(size, "control") for size in train.SIZES}
        candidates = {size: checkpoint(size, n=25) for size in train.SIZES}
        train.combine(incumbent, "cd" * 16).save(self.accepted)
        train.combine(candidates).save(self.candidate)
        comparisons = {}

        def drills(model, opponent, episodes, seed, *, train, size, book, progress, replay=None):
            self.assertEqual(replay is not None, train)
            self.assertIs(book, self.book)
            self.assertEqual(opponent, incumbent[size])
            scored = 5
            if train:
                self.assertEqual(model, candidates[size])
                model.counts["drills"] += episodes
            elif size not in comparisons:
                self.assertEqual(model, incumbent[size])
                comparisons[size] = (seed, episodes)
            else:
                self.assertEqual((seed, episodes), comparisons[size])
                self.assertEqual(model.values, candidates[size].values)
                scored += {1: 0, 2: 1, 3: -1}[size]
            progress(episodes)
            return Counter(drills=episodes, scored=scored, conceded=4, with_touch=2)

        with patch("train.run_drills", side_effect=drills), patch("train.benchmark") as benchmark, patch("builtins.print"):
            train.train_batch(7, 91)
        benchmark.assert_called_once()
        current, challenger, experience, book, decisions = benchmark.call_args.args
        self.assertEqual(current, incumbent)
        self.assertEqual(experience, Model())
        self.assertIs(book, self.book)
        self.assertFalse(decisions["3"]["accepted"])
        self.assertEqual(challenger[3].values, candidates[3].values)
        saved = Model.load(self.candidate)
        promoted = Model.load(self.accepted)
        self.assertEqual(saved.counts["drills"], 10)
        self.assertNotEqual(promoted.revision, "cd" * 16)
        for size in train.SIZES:
            self.assertEqual(train.split(saved)[size].values, candidates[size].values)
            expected = train.split(saved)[size] if size == 2 else incumbent[size]
            self.assertEqual(train.split(promoted)[size], expected)
        results = json.loads((self.home / "evaluation.json").read_text())["by_mode"]
        self.assertEqual({k: v["accepted"] for k, v in results.items()}, {"1": False, "2": True, "3": False})
        self.assertFalse(self.receipt.exists())

    def test_interrupted_batch_resumes_and_cannot_replace_accepted_tactics(self):
        checkpoint(1).save(self.accepted)
        accepted = self.accepted.read_bytes()

        def interrupted(model, *args, **kwargs):
            model.counts["drills"] += 1
            raise InterruptedError

        with patch("train.run_drills", side_effect=interrupted), patch("builtins.print"):
            for count in (2, 3):
                with self.assertRaises(InterruptedError):
                    train.train(12, 29)
                self.assertEqual(Model.load(self.candidate).counts["drills"], count)
                self.assertEqual(self.accepted.read_bytes(), accepted)
                self.assertFalse(train.BATCH.exists())
                self.assertFalse((self.home / "generations.json").exists())

    def test_dashboard_stop_preserves_partial_learning_without_evaluating_or_publishing(self):
        checkpoint(1).save(self.accepted)
        accepted = self.accepted.read_bytes()
        stop = self.home / "replays.stop"

        def drills(model, *args, **kwargs):
            self.assertTrue(kwargs["train"])
            model.counts["drills"] += 10
            stop.touch()
            kwargs["progress"](10)
            self.fail("Training did not stop at a checkpoint")

        with patch("train.run_drills", side_effect=drills), patch("builtins.print"):
            train.train(1000, 49, stop=stop)
        self.assertEqual(Model.load(self.candidate).counts["drills"], 11)
        self.assertEqual(self.accepted.read_bytes(), accepted)
        for file in ("generations.json", "batch.json", "evaluation.json"):
            self.assertFalse((self.home / file).exists())
