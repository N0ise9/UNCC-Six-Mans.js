"""Verify LAN diagnostics without a game, model files or a running dashboard."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from rlbot import config, flat

from arena import Car, Controls, Frame
from bot import AGENT_ID, MatchBot, Phase, output
from match_lan_diagnostics import Diagnostics, FILE, PREVIOUS, LIMIT
from match_live import Session
from tests.match.test_match_analog import actor_for
from tests.runtime.test_bot import packet


class LanDiagnostics(TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.home/"match"
        self.folder.mkdir()
        self.writer = self.enterContext(ThreadPoolExecutor(max_workers=1))
        self.enterContext(patch.object(Session, "_select"))
        s = self.session = Session(self.home, self.writer)
        s.actor, s.weights, s.control_mode = actor_for(Controls()), (), "champion"
        s.generation, s.updates, s.foundation = 17, 12, 5
        self.log = s.diagnostics
        self.driver = SimpleNamespace(seat_phase=0, session=s, trace_play=object(), decision=None)
        self.frame = Frame(0., Car(0, 0, (0, 100, 17), (500, 0, 0), 0., 80.),
                           (), (0, 0, 93), (0, 0, 0))

    def sample(self, tick, sent=Controls(), reported=Controls(), dodge=False, double=False):
        p = SimpleNamespace(last_input=reported, has_dodged=dodge, has_double_jumped=double)
        self.log.record(self.driver, replace(self.frame, time=tick/120), p, sent, tick*2,
                        9_000_000 if tick == 5 else 500_000)

    def read(self, file=FILE):
        self.log.receipt.result(5)
        return json.loads((self.folder/file).read_bytes())

    def test_live_packets_capture_reported_dodge_and_effect_even_with_brain_closed(self):
        client = MatchBot(AGENT_ID, self.session, seat_phase=3)
        client.match_config = config.load_match_config(Path(__file__).resolve().parents[2]/"rlbot.toml")
        client.index, client.team, client.player_id = 1, 0, 99
        client.initialize()
        # Request a forward dodge. The game reports a different input on
        # the actual dodge tick, then holds the engine flag for many ticks.
        forward = Controls(pitch=-1., jump=True)
        back = Controls(pitch=.45, yaw=.08, jump=True)
        requests = {1: Controls(jump=True), 5: forward}
        with patch.object(client.driver, "step") as drive:
            client.match_config.freeplay = True
            drive.return_value = Controls()
            client.get_output(packet(.5))
            self.assertFalse(self.log.seats)
            client.match_config.freeplay = False
            for i in range(67):
                drive.return_value = requests.get(i, Controls())
                applied = back if i == 6 else requests.get(i-1, Controls())
                body = flat.Physics(velocity=flat.Vector3(1000 if i < 6 else 450, 0, 0))
                p = packet(1+i/120, name="Never store", physics=body, has_dodged=i >= 6,
                           last_input=output(applied), latest_touch=flat.Touch(1.1) if i >= 12 else None)
                self.assertEqual(client.get_output(p).pack(), output(drive.return_value).pack())
            client.get_output(packet(2., Phase.Ended, ball=False))
        doc = self.read()
        self.assertTrue(doc["ended"])
        self.assertNotIn("Never store", str(doc))
        self.assertEqual((doc["controlMode"], doc["controlUpdates"]), ("champion", 12))
        seat, = doc["seats"]
        self.assertEqual((seat["slot"], seat["team"], seat["car"]), (3, 0, 1))
        self.assertEqual(seat["inputDifferences"], [0, 0, 1, 1, 0, 0, 0, 0])
        event, = seat["events"]
        self.assertEqual((event["kind"], event["direction"], event["forwardDelta"]), ("dodge", "backward", -550))
        self.assertEqual(event["requestedPress"]["controls"][2], -1.)
        self.assertEqual(event["reportedPress"]["releaseTicks"], 3)
        self.assertTrue(event["after"]["touched"])
        self.assertEqual(event["after"]["speed"], 450)
        self.assertFalse((self.folder/"brain-lan.json").exists())

    def test_interleaved_seats_gaps_releases_and_no_false_feedback_on_resets(self):
        drivers = [SimpleNamespace(seat_phase=i, session=self.session, trace_play=object()) for i in range(6)]
        for self.driver in drivers:
            self.driver.decision = "main"
            self.sample(0)
        for self.driver in reversed(drivers):
            self.driver.decision = "midpoint"
            press = Controls(pitch=-1., jump=True)
            self.sample(4, sent=press)
            self.sample(4, double=True)  # Duplicate packets cannot spend another jump.
            self.driver.decision = None
            self.sample(5, reported=press, dodge=True)
            self.sample(7)
            self.sample(8, reported=None, double=True)
            self.sample(9)
            self.driver.trace_play = object()
            self.sample(20, dodge=True)
        self.log.flush()
        seats = self.read()["seats"]
        self.assertEqual([s["slot"] for s in seats], list(range(6)))
        for s in seats:
            self.assertEqual([e["direction"] for e in s["events"]], ["forward", None])
            self.assertEqual(s["packetGaps"], [3, 1, 0, 1, 0, 0, 0, 0, 0])
            self.assertEqual(s["decisionGaps"][3], 1)
            self.assertEqual(s["physicsGaps"], [0, 3, 0, 1, 0, 0, 0, 1, 0])
            self.assertEqual(s["counts"]["overBudget"], 1)
            self.assertEqual(s["maxResponseMs"], 9.)
            self.assertEqual(s["counts"]["duplicates"], 1)
            self.assertEqual(s["meanSpeed"], 500)
            self.assertEqual(s["counts"]["compared"], 4)

    def test_pending_writer_coalesces_heartbeats_and_keeps_captured_state_immutable(self):
        waiting, release = Event(), Event()
        thread = get_ident()
        def delayed(payload):
            self.assertNotEqual(get_ident(), thread)
            waiting.set()
            self.assertTrue(release.wait(5))
            return payload
        with patch.object(self.log, "_save", side_effect=delayed) as write:
            self.sample(1)
            self.sample(2, dodge=True)
            self.log.flush()
            try:
                self.assertTrue(waiting.wait(5))
                for i in range(3, 65):
                    self.sample(i)
                    self.log.flush()
                self.assertEqual(write.call_count, 1)
            finally:
                release.set()
            seat = self.log.receipt.result(5)["seats"][0]
            self.assertEqual(seat["counts"]["packets"], 2)
            self.assertIsNone(seat["events"][0]["after"])

    def test_history_is_bounded_and_rotation_survives_a_new_process(self):
        for i in range(2*LIMIT+4):
            self.sample(i, dodge=bool(i%2))
        self.log.flush(end=True)
        old = self.read()
        self.assertEqual(len(old["seats"][0]["events"]), LIMIT)
        self.assertEqual(old["seats"][0]["counts"]["unknown"], LIMIT+2)
        self.sample(0)
        self.log.flush(end=True)
        second = self.read()
        self.assertEqual(self.read(PREVIOUS), old)
        self.log = Diagnostics(self.home, self.writer)
        self.sample(1)
        self.log.flush()
        self.assertNotEqual(self.read()["match"], second["match"])
        self.assertEqual(self.read(PREVIOUS), second)
        self.assertEqual({p.name for p in self.folder.iterdir()}, {FILE, PREVIOUS})
