from collections import Counter
from copy import deepcopy
from dataclasses import replace
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from arena import Car, Frame
from driver import Driver, LiveLearning
from fleet import Fleet
from policy import Model, Policy, options
from replay_prior import ReplayBook


START = Frame(0, Car(1, 0, (0, -1200, 17), (0, 0, 0), pi / 2, 40), (), (0, 0, 93), (0, 0, 0))


class TrainingPauseTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        home = Path(folder.name)
        self.matches = home / "matches.json"
        self.flag = home / "training.paused"
        self.book = ReplayBook(home / "replays.json")

    def test_spawn_paused_still_uses_learned_choices_and_reports(self):
        model = Model({options(START)[0] + "/strike": (1.0, 10)}, Counter(updates=10))
        model.save(self.matches)
        self.flag.touch()
        output = Mock()
        car = Driver(path=self.matches, telemetry=output, book=self.book)
        for i in range(240):
            controls = car.step(replace(START, time=i / 120))
            self.assertGreater(controls.throttle, 0)
        self.assertEqual(car.action, "strike")
        self.assertEqual(car.policy.explore, 0)
        self.assertEqual(output.publish.call_count, 2)
        car.finish((1, 0))
        self.assertEqual(car.policy.model, model)
        self.assertEqual(Model.load(self.matches), model)

    def test_resume_excludes_rewards_skills_and_touches_from_pause(self):
        car = Driver(path=self.matches, book=self.book)
        car.policy.explore = 0
        for i in range(480):
            car.step(replace(START, time=i / 120))
        before = deepcopy(car.policy.model)
        self.assertTrue(before.skills and before.values and car.policy.history)
        self.flag.touch()
        for t in (4, 4.4, 4.8):
            car.step(replace(START, time=t, touched=True))
        self.assertFalse(car.policy.history)
        self.assertEqual(car.policy.model, before)
        self.assertEqual(Model.load(self.matches), before)
        self.flag.unlink()
        car.step(replace(START, time=5.2))
        self.assertEqual(car.policy.model.skills, before.skills)
        self.assertFalse(car.touched or car.policy.history)
        self.assertEqual(len(car.reader.recent), 1)
        car.finish((1, 0))
        after = Model.load(self.matches)
        self.assertEqual(after.counts["updates"], before.counts["updates"] + 1)
        self.assertEqual(after.counts["scored"], 1)

    def test_goal_rereads_flag_even_inside_poll_interval(self):
        car = Driver(path=self.matches)
        car.step(START)
        self.flag.touch()
        car.finish((1, 0))
        self.assertFalse(car.policy.model.values)
        car.step(replace(START, time=.2))
        self.flag.unlink()
        car.finish((0, 1))
        self.assertFalse(car.policy.model.values)
        self.assertEqual(car.policy.explore, .06)

    def test_fleet_shares_poll_and_inactive_seat_cannot_claim_old_goal(self):
        live = LiveLearning(self.matches, self.book)
        fleet = Fleet(live)
        a, b = Driver(fleet=fleet), Driver(fleet=fleet)
        live.pause_file = Mock(wraps=self.flag)
        for i in range(120):
            for car in (a, b):
                car.step(replace(START, time=i / 120))
        self.assertEqual(live.pause_file.stat.call_count, 1)
        self.assertTrue(b.policy.history)
        self.flag.touch()
        a.step(replace(START, time=1))
        self.flag.unlink()
        a.step(replace(START, time=2))
        b.finish((1, 0))
        self.assertFalse(live.model.values)
        self.assertFalse(live.model.counts["self_play_goals"])

    def test_unreadable_signal_pauses_and_failed_checkpoint_is_retryable(self):
        car = Driver(path=self.matches)
        car.step(START)
        car.live.pause_file = Mock()
        car.live.pause_file.stat.side_effect = PermissionError
        with patch.object(car.policy.model, "save", side_effect=OSError):
            car.step(replace(START, time=1))
        self.assertFalse(car.learning)
        self.assertTrue(car.live.dirty)
        car.save()
        self.assertFalse(car.live.dirty)
        self.assertEqual(Model.load(self.matches), car.policy.model)

    def test_marker_does_not_affect_simulator_or_frozen_policy(self):
        self.flag.touch()
        for learning in (True, False):
            car = Driver(Policy(Model()), path=self.matches, learning=learning)
            car.step(START)
            car.finish((1, 0))
            self.assertEqual(car.policy.model.counts["updates"], int(learning))
