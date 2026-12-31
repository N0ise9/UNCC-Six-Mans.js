import json
import os
from dataclasses import replace
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, current_thread
from unittest import TestCase
from unittest.mock import Mock, patch

from arena import Car, Frame
from driver import Driver
from policy import Model, Policy, save_snapshot
from replay_prior import ReplayBook
from telemetry import LiveCounters


START = Frame(0, Car(1, 0, (0, -1200, 17), (0, 800, 0), pi / 2, 40), (), (0, 0, 93), (0, 0, 0))


class TelemetryTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        home = Path(folder.name)
        self.matches = home / "matches.json"
        self.live = home / "live.json"
        book = ReplayBook(home / "replays.json")
        sandbox = patch.multiple("driver", MATCH=self.matches, PROMOTED=home / "validated.json",
                                 ReplayBook=lambda: book)
        sandbox.start()
        self.addCleanup(sandbox.stop)

    def test_default_driver_reports_only_during_play_once_per_second(self):
        with patch("driver.dashboard") as start:
            car = Driver()
        start.assert_called_once_with(self.live)
        publish = start.return_value.publish
        car.step(replace(START, me=replace(START.me, demolished=True)))
        publish.assert_not_called()
        for i in range(240):
            if i == 60:
                car.reset()
            car.step(replace(START, time=i / 120))
            self.assertEqual(publish.call_count, 1 + i // 120)
        car.step(START)  # new match with a new clock
        self.assertEqual(publish.call_count, 3)
        self.assertFalse(self.matches.exists())

    def test_simulations_and_frozen_policies_do_not_publish(self):
        output = Mock()
        with patch("driver.dashboard") as start:
            for car in (Driver(Policy(Model())), Driver(Policy(Model()), telemetry=output),
                        Driver(path=self.matches), Driver(learning=False, telemetry=output)):
                car.step(START)
            start.assert_not_called()
            output.publish.assert_not_called()

    def test_slow_disk_keeps_only_latest_counters_and_match_saves_remain_independent(self):
        busy, release = Event(), Event()
        writes = []

        def delayed(path, data):
            busy.set()
            release.wait(3)
            writes.append((current_thread(), data))
            save_snapshot(path, data)

        with patch("telemetry.save_snapshot", side_effect=delayed):
            output = LiveCounters(self.live)
            try:
                car = Driver(path=self.matches, telemetry=output)
                model = car.policy.model
                model.skills = {"touch/drive/1/0": [4, 0, 0, 1, 0, 0], "touch/soft/0/0": [3, 0, 0, 0, 0, 0],
                                "read/0/1/1": [1, 0, 0, 2, 0, 0]}
                model.values["1/space/16/strike"] = (0.8, 7)
                model.counts["updates"] = 7
                car.step(START)
                self.assertTrue(busy.wait(3))
                first = dict(model.counts)
                for i in range(1, 4):
                    model.counts["scored"] = i
                    car.step(replace(START, time=i))
                car.finish((1, 0))
                self.assertEqual(Model.load(self.matches).counts["scored"], 4)
                self.assertFalse(self.live.exists())
            finally:
                release.set()
                output.close()
        self.assertEqual(len(writes), 2)
        self.assertTrue(all(thread is output.worker and thread.daemon for thread, _ in writes))
        self.assertEqual(writes[0][1], {"version": 1, "pid": os.getpid(), "counts": first,
                                       "situations": 1, "samples": {"touch": 8, "read": 3}})
        self.assertEqual(json.loads(self.live.read_text())["counts"]["scored"], 3)
        self.assertEqual(Model.load(self.matches).counts["scored"], 4)

    def test_writer_retries_after_unavailable_output(self):
        attempted = Event()

        def unavailable(path, data):
            if not attempted.is_set():
                attempted.set()
                raise PermissionError
            save_snapshot(path, data)

        with patch("telemetry.save_snapshot", side_effect=unavailable):
            output = LiveCounters(self.live)
            try:
                output.publish(Model())
                self.assertTrue(attempted.wait(3))
                output.publish(Model())
            finally:
                output.close()
        self.assertEqual(json.loads(self.live.read_text())["counts"], {})
