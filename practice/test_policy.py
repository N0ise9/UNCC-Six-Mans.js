import os
import unittest
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from arena import Car, Frame
from driver import Driver
from policy import HORIZON, Model, Policy, options
from train import improved, run_drills

CAR = Car(1, 0, (0, -1200, 17), (0, 800, 0), pi / 2, 40)
BALL = (0, 0, 93)
START = Frame(0, CAR, (), BALL, (0, 0, 0))


class LearningTests(unittest.TestCase):
    def test_same_perspective_for_each_team_and_role(self):
        orange = replace(CAR, team=1, pos=(0, 1200, 17), vel=(0, -800, 0), yaw=-pi / 2)
        self.assertEqual(options(START), options(replace(START, me=orange)))
        first = replace(CAR, id=2, pos=(0, -200, 17))
        support = replace(START, others=(first,))
        self.assertEqual(set(options(support)[1]), {"cover", "support"})
        self.assertEqual(options(replace(support, kickoff=True))[1], ("cover",))
        self.assertEqual(options(replace(START, kickoff=True))[1], ("challenge",))

    def test_result_changes_next_decision_and_does_not_cross_kickoff(self):
        policy = Policy(Model(), explore=0)
        car = Driver(policy)
        car.step(START)
        self.assertEqual(car.action, "control")
        car.finish((0, 1))
        self.assertFalse(policy.history)
        car.step(START)
        self.assertNotEqual(car.action, "control")
        won_with = car.action
        car.finish((1, 0))
        car.step(START)
        self.assertEqual(car.action, won_with)
        self.assertEqual(policy.model.counts["updates"], 2)

    def test_matures_while_playing_and_discards_interrupted_actions(self):
        policy = Policy(Model(), explore=0)
        car = Driver(policy)
        for i in range(HORIZON + 2):
            car.step(replace(START, time=i * 0.4))
        self.assertEqual(policy.model.counts["updates"], 2)
        car.step(replace(START, time=40))
        self.assertFalse(policy.history)
        car.step(replace(START, time=40.1, me=replace(CAR, demolished=True)))
        car.finish((0, 1))
        self.assertEqual(policy.model.counts["updates"], 2)
        self.assertFalse(policy.model.counts["conceded"])

    def test_live_estimates_start_from_the_tested_policy_then_outweigh_it(self):
        sim = Model({"move": (0.8, 150)})
        live = Policy(Model(), prior=sim)
        self.assertAlmostEqual(live.value("move"), Policy(sim).value("move"))
        for _ in range(15):
            live.observe("move", -1, None)
        self.assertLess(live.value("move"), 0)
        self.assertEqual(sim.values["move"], (0.8, 150))

    def test_failed_save_keeps_previous_weights(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "state.json"
            model = Model({"state": (1.25, 5)})
            model.save(path)
            with patch("policy.os.replace", side_effect=PermissionError), self.assertRaises(PermissionError):
                Model().save(path)
            self.assertEqual(Model.load(path), model)
            self.assertEqual(list(Path(folder).iterdir()), [path])

    @unittest.skipUnless(os.name == "nt", "Windows file sharing semantics")
    def test_model_reader_can_hold_previous_checkpoint_past_the_old_retry_window(self):
        from time import sleep
        with TemporaryDirectory() as folder:
            path = Path(folder) / "state.json"
            Model().save(path)
            replacement = Model({"state": (1.25, 5)})
            with path.open("rb") as reader:
                elapsed = 0.

                def wait(delay):
                    nonlocal elapsed
                    sleep(delay)
                    elapsed += delay
                    if elapsed >= .2:
                        self.assertEqual(Model.load(path), Model())
                        reader.close()

                with patch("policy.sleep", side_effect=wait):
                    replacement.save(path)
            self.assertGreaterEqual(elapsed, .2)
            self.assertEqual(Model.load(path), replacement)
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_persistent_lock_fails_safely_and_unrelated_errors_are_not_retried(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "state.json"
            Model().save(path)
            for code in (5, 32, 33, 123):
                busy = PermissionError()
                busy.winerror = code
                with patch("policy.os.replace", side_effect=busy), patch("policy.sleep") as wait:
                    with self.assertRaises(PermissionError):
                        Model({"state": (1.25, 5)}).save(path)
                delay = sum(c.args[0] for c in wait.call_args_list)
                if code == 123:
                    self.assertEqual(delay, 0.)
                else:
                    self.assertTrue(2. < delay < 10.)
                self.assertEqual(Model.load(path), Model())
                self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_checkpoint_retries_short_windows_lock_without_removing_last_good_file(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "state.json"
            Model().save(path)
            replacement = Model({"state": (1.25, 5)})
            replace_file = os.replace
            busy = PermissionError()
            busy.winerror = 5

            def locked(temp, target):
                self.assertEqual(Model.load(path), Model())
                if attempt.call_count < 3:
                    raise busy
                replace_file(temp, target)

            with patch("policy.os.replace", side_effect=locked) as attempt:
                replacement.save(path)
            self.assertEqual(attempt.call_count, 3)
            self.assertEqual(Model.load(path), replacement)
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_real_drills_update_only_training_side_and_evaluation_is_frozen(self):
        candidate, original = Model(), Model()
        run_drills(candidate, original, 3, 455, train=True)
        self.assertGreater(candidate.counts["updates"], 0)
        snapshot = deepcopy(candidate)
        run_drills(candidate, original, 2, 99, train=False)
        self.assertEqual(candidate, snapshot)
        self.assertEqual(original, Model())

    def test_promotion_requires_a_better_goal_difference_on_equal_samples(self):
        before = Counter(drills=128, scored=10, conceded=8)
        self.assertTrue(improved(Counter(drills=128, scored=9, conceded=5), before))
        self.assertFalse(improved(Counter(drills=128, scored=13, conceded=11, with_touch=128), before))
        self.assertFalse(improved(Counter(drills=12, scored=11), before))
