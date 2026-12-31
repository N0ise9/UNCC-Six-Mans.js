import json
import os
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import time_ns
from unittest import TestCase
from unittest.mock import Mock, patch

import runtime_version
from arena import Car, Frame
from driver import Driver
from policy import Model, Policy, save_snapshot
from replay_prior import ReplayBook
from telemetry import LiveCounters


PLAY = Frame(0, Car(1, 0, (0, -1200, 17), (0, 800, 0), pi / 2, 40), (), (0, 0, 93), (0, 0, 0))


class RuntimeTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.live = self.home / "live.json"
        self.report = self.home / "runtime.json"
        self.matches = self.home / "matches.json"
        self.file = self.home / "replays.json"
        self.book = ReplayBook(self.file)
        self.data = {"version": 1, "library": 10, "local": 1, "models": {
            mode: {"tactics": {}, "motion": {}, "metrics": {}} for mode in ("1", "2", "3")}}
        sandbox = patch.multiple("driver", MATCH=self.matches, PROMOTED=self.home / "validated.json",
                                 ReplayBook=lambda: self.book)
        sandbox.start()
        self.addCleanup(sandbox.stop)

    def test_component_hash_preserves_bytes_and_manifest_order_only_at_import(self):
        (self.home / "components.json").write_text('{"part":["z.py","a.py"]}')
        (self.home / "z.py").write_bytes(b"z\r\n")
        self.assertIsNone(runtime_version.components(self.home))
        (self.home / "a.py").write_bytes(b"a\n")
        combined = "z.py:" + sha256(b"z\r\n").hexdigest() + "\na.py:" + sha256(b"a\n").hexdigest()
        self.assertEqual(runtime_version.components(self.home), {"part": sha256(combined.encode()).hexdigest()})
        with patch("runtime_version.components", side_effect=AssertionError("rehash")):
            report = runtime_version.receipt(None)
        self.assertGreater(report["started"], 0)
        self.assertLessEqual(report["started"], time_ns() // 1_000_000)
        self.assertEqual(set(report["components"]), set(json.loads((Path(__file__).resolve().parents[2] / "components.json").read_bytes())))
        for digest in report["components"].values():
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
        with patch("runtime_version.COMPONENTS", None):
            self.assertIsNone(runtime_version.receipt(None))

    def test_only_the_default_playing_driver_can_confirm_a_version(self):
        output = Mock()
        for car in (Driver(Policy(Model()), telemetry=output), Driver(path=self.matches, telemetry=output),
                    Driver(learning=False, telemetry=output)):
            car.step(PLAY)
        car = Driver(telemetry=output)
        car.step(replace(PLAY, me=replace(PLAY.me, demolished=True)))
        output.runtime.assert_not_called()
        car.step(PLAY)
        output.runtime.assert_called_once_with(None)

    def test_live_receipt_tracks_only_accepted_bytes_including_line_endings(self):
        sent = Event()
        reports = []

        def record(path, payload):
            save_snapshot(path, payload)
            if path == self.report:
                reports.append(payload)
                sent.set()

        raw = json.dumps(self.data, indent=2).replace("\n", "\r\n").encode()
        with patch("telemetry.save_snapshot", side_effect=record), closing(LiveCounters(self.live)) as output:
            car = Driver(telemetry=output)
            self.assertFalse(self.report.exists())
            car.step(PLAY)
            self.assertTrue(sent.wait(3))
            self.assertIsNone(reports[0]["replays"])
            sent.clear()
            self.file.write_bytes(raw)
            car.step(replace(PLAY, time=0.4))
            self.assertIsNone(self.book.digest)
            car.step(replace(PLAY, time=10))
            self.assertTrue(sent.wait(3))
            self.assertEqual(self.book.digest, sha256(raw).hexdigest())
            broken = self.data
            broken["models"]["3"]["motion"]["530"] = [401, 0]
            for t, content in enumerate((b"{", json.dumps(broken).encode(), None, raw), 2):
                if content is None:
                    self.file.unlink()
                else:
                    self.file.write_bytes(content)
                car.step(replace(PLAY, time=t * 10))
                self.assertEqual(self.book.digest, sha256(raw).hexdigest())
        self.assertEqual(len(reports), 2)
        self.assertEqual(reports[1], {**reports[0], "replays": sha256(raw).hexdigest()})
        self.assertEqual(json.loads(self.report.read_bytes()), reports[1])
        self.assertEqual(reports[1]["pid"], os.getpid())
        self.assertTrue(self.live.exists())

    def test_a_failed_receipt_is_retried_and_never_blocks_live_counters(self):
        failed, counted = Event(), Event()

        def unavailable(path, payload):
            if path == self.report and not failed.is_set():
                failed.set()
                raise PermissionError
            save_snapshot(path, payload)
            if path == self.live:
                counted.set()

        with patch("telemetry.save_snapshot", side_effect=unavailable), closing(LiveCounters(self.live)) as output:
            car = Driver(telemetry=output)
            car.step(PLAY)
            self.assertTrue(failed.wait(3) and counted.wait(3))
            self.assertFalse(self.report.exists())
            car.step(replace(PLAY, time=10))
        self.assertEqual(json.loads(self.report.read_bytes()), runtime_version.receipt(None))
