"""Exercise the optional LAN trace without connecting to a game."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from math import pi
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from time import time
from unittest import TestCase
from unittest.mock import Mock, patch

from rlbot import config, flat

from arena import Controls
from bot import AGENT_ID, MatchBot
import match_brain
from match_live import Driver, Session
from simulation import Simulation
from tests.runtime.test_bot import packet
from tests.match.test_match_analog import actor_for


class LanBrainTests(TestCase):
    def setUp(self):
        home = Path(self.enterContext(TemporaryDirectory()))
        self.folder = home/"match"
        self.folder.mkdir()
        self.path = self.folder/"brain-lan.json"
        self.marker = self.folder/"brain-watch"
        self.writer = self.enterContext(ThreadPoolExecutor(max_workers=1))
        with patch.object(Session, "_select"):
            self.session = Session(home, self.writer)
        self.session.actor = actor_for(Controls(.4, boost=True))
        self.session.weights = ()
        self.session.control_mode = "learner"
        self.session.updates, self.session.foundation, self.session.generation = 7, 10, 17
        self.session.experience = None
        self.brain = self.session.brain
        self.driver = Driver(self.session)
        self.sim = Simulation(30, 1)
        self.sim.reset("midfield")

    def refresh(self):
        self.session.next_report = 0.
        self.session.observe(0.)
        self.session.receipt.result(5)

    def step(self, n, driver=None, seat=0, bots=True, frame=None):
        frame = frame or self.sim.neural_frame(seat)
        action = (driver or self.driver).step(replace(frame, time=n/15.), bots_only=bots)
        if self.brain.pending is not None:
            self.brain.pending.result(5)
        return action

    def test_marker_freshness_and_no_freeplay_or_invalid_roster_capture(self):
        self.refresh()
        self.step(0)
        self.marker.touch()
        os.utime(self.marker, (time()-15, time()-15))
        self.refresh()
        self.step(3)
        self.marker.touch()
        self.refresh()
        self.step(6, bots=False)
        f = self.sim.neural_frame(0)
        self.assertFalse(self.brain.wants(replace(f, others=())))
        self.assertFalse(self.brain.wants(replace(f, others=4*f.others)))
        self.session.control_mode = "standard"
        self.step(9)
        self.assertIsNone(self.brain.pending)
        self.assertFalse(self.path.exists())

    def test_human_opponent_allows_anonymous_live_preview_but_never_training(self):
        self.marker.touch()
        self.refresh()
        self.session.experience = Mock()
        client = MatchBot(AGENT_ID, self.session)
        client.match_config = config.load_match_config(Path(__file__).resolve().parents[2] / "rlbot.toml")
        client.index, client.team, client.player_id = 1, 0, 99
        client.initialize()
        for second, mode in enumerate(("learner", "champion"), start=1):
            self.session.control_mode = mode
            client.get_output(packet(float(second), name="Private bot name",
                                     physics=flat.Physics(rotation=flat.Rotator(.5*pi, 0., .5*pi)),
                                     hitbox=flat.BoxShape(121., 84., 38.),
                                     hitbox_offset=flat.Vector3(14., 0., 21.)))
            self.brain.pending.result(5)
            data = json.loads(self.path.read_bytes())
            self.assertEqual((data["source"], data["generation"], data["mode"]), ("lan", 17, 1))
            self.assertNotIn("teamSizes", data)
            row = data["frames"][-1]
            self.assertEqual(row["tick"], 15*second)
            self.assertIsNone(row["reward"])
            self.assertEqual([car[0] for car in row["cars"]], [0, 1])
            self.assertTrue(all(len(car) == 6 for car in row["cars"]))
            self.assertEqual(row["hitboxes"], [[121., 84., 38., 14., 0., 21.], None])
            self.assertEqual(row["attitude"], [[0., 0., 1., 0., 1., 0.], None])
            self.assertNotIn("Private bot name", self.path.read_text())
            self.session.experience.offer.assert_not_called()
        client.match_config.freeplay = True
        client.get_output(packet(3.))
        self.brain.pending.result(5)
        self.assertEqual(json.loads(self.path.read_bytes()), data)

    def test_uneven_lan_rosters_report_real_team_sizes(self):
        self.marker.touch()
        self.refresh()
        f = self.sim.neural_frame(0)
        for i, sizes in enumerate(((1, 2), (2, 1), (2, 3), (3, 1))):
            self.driver.reset()
            other = tuple(replace(f.others[0], id=j+10, team=side)
                          for j, side in enumerate([0]*(sizes[0]-1)+[1]*sizes[1]))
            self.driver.step(replace(f, time=i+1., others=other), lan=True)
            self.brain.pending.result(5)
            data = json.loads(self.path.read_bytes())
            self.assertEqual(data["teamSizes"], list(sizes))
            self.assertEqual(data["mode"], max(sizes))
            self.assertEqual(len(data["frames"]), 1)
            self.assertEqual(len(data["frames"][0]["cars"]), sum(sizes))

    def test_one_seat_fifteen_hz_history_resets_with_play_and_generation(self):
        self.marker.touch()
        self.refresh()
        other = Driver(self.session)
        with patch("match_brain.snapshot", wraps=match_brain.snapshot) as emit:
            for tick in range(25):
                self.step(tick)
                self.step(tick, other, 1)
            self.assertEqual(emit.call_count, 25)
            self.assertTrue(all(c.args[4] == 0 for c in emit.call_args_list))
            self.assertEqual(len(emit.call_args.args[-1]), 6)
            self.assertEqual([row["tick"] for row in emit.call_args.args[-1]], list(range(19, 25)))
            self.driver.reset(same_game=True)
            self.step(27)
            self.assertEqual(len(emit.call_args.args[-1]), 1)
            self.session.actor = actor_for(Controls(.6))
            self.session.generation += 1
            self.step(30)
            self.assertEqual(len(emit.call_args.args[-1]), 1)
            self.assertEqual(emit.call_args.args[2], 18)
            self.brain.last -= 2.
            self.step(33, other, 1)
            self.assertEqual(emit.call_args.args[4], 1)
            self.assertEqual(len(emit.call_args.args[-1]), 1)
        packet = json.loads(self.path.read_bytes())
        self.assertEqual((packet["source"], packet["side"], packet["mode"]), ("lan", 1, 1))
        self.assertEqual(packet["frames"][0]["tick"], 33)
        self.assertIsNone(packet["frames"][0]["reward"])

    def test_late_packets_use_real_driver_window_and_no_duplicate_ticks(self):
        self.marker.touch()
        self.refresh()
        f = self.sim.neural_frame(0)
        for n in (7, 8, 10, 14, 15, 16, 22, 31, 32):
            self.driver.step(replace(f, time=n/120.), bots_only=True)
            self.brain.pending.result(5)
        packet = json.loads(self.path.read_bytes())
        self.assertEqual([r["tick"] for r in packet["frames"]], [0, 1, 2, 3, 4])

    def test_timestamp_is_at_capture_and_a_busy_writer_drops_intervening_samples(self):
        self.marker.touch()
        self.refresh()
        f = self.sim.neural_frame(0)
        resume = Event()
        self.writer.submit(resume.wait, 5)
        try:
            with patch("match_brain_lan.time_ns", return_value=1700000000123456789):
                self.driver.step(replace(f, time=0.), bots_only=True)
            pending = self.brain.pending
            for i in (1, 2, 3):
                self.driver.step(replace(f, time=i/15.), bots_only=True)
                self.assertIs(self.brain.pending, pending)
            self.assertFalse(self.path.exists())
        finally:
            resume.set()
        pending.result(5)
        packet = json.loads(self.path.read_bytes())
        self.assertEqual(packet["updated"], 1700000000123)
        self.step(4)
        self.assertEqual([r["tick"] for r in json.loads(self.path.read_bytes())["frames"]], [0, 4])

    def test_sharing_violation_keeps_previous_frame_and_does_not_retry(self):
        self.marker.touch()
        self.refresh()
        self.step(1)
        old = self.path.read_bytes()
        files = set(self.folder.iterdir())
        with patch("match_brain_lan.replace", side_effect=PermissionError("busy")) as publish:
            self.step(2)
            publish.assert_called_once()
        self.assertEqual(self.path.read_bytes(), old)
        self.assertEqual(set(self.folder.iterdir()), files)
        self.step(3)
        self.assertEqual(json.loads(self.path.read_bytes())["frames"][-1]["tick"], 3)

    def test_worker_uses_actual_prepared_state_and_action_for_both_policies(self):
        threads = []
        real = match_brain.decision

        def capture(*args, **kwargs):
            threads.append(get_ident())
            return real(*args, **kwargs)

        self.marker.touch()
        self.refresh()
        for i, ref in enumerate((None, Controls(.6, steer=-.5))):
            with self.subTest(assisted=ref is not None), patch("match_rollout.Seat") as seat:
                seat.return_value.drive.return_value = ref
                seat.return_value.key = "pathing"
                self.session.actor = actor_for(Controls(.25, steer=.4), ref)
                driver = Driver(self.session)
                with patch("match_brain.decision", side_effect=capture) as record, \
                        patch.object(driver.direct, "prepare", wraps=driver.direct.prepare) as prepare, \
                        patch.object(driver.direct, "step", wraps=driver.direct.step) as policy:
                    action = self.step(i*3, driver)
                    prepare.assert_called_once()
                    record.assert_called_once()
                    self.assertIs(record.call_args.args[1], policy.call_args.kwargs["prepared"])
                    self.assertEqual(record.call_args.args[3], action)
                    self.assertEqual(record.call_args.args[4], i*3)
                    self.assertNotEqual(threads[-1], get_ident())
                    self.assertAlmostEqual(action.steer, .4, places=6)
                    packet = json.loads(self.path.read_bytes())
                    self.assertEqual(packet["driver"], "assisted" if ref else "autonomous")
                    self.assertEqual(packet["frames"][-1]["action"], [.25, .4, 0., 0., 0., 0, 0, 0])
                    self.assertEqual(len(packet["frames"]), 1)

    def test_busy_or_failed_writer_never_blocks_or_changes_the_action(self):
        self.marker.touch()
        self.refresh()
        self.brain.writer = Mock()
        self.brain.writer.submit.return_value.done.return_value = False
        frame = self.sim.neural_frame(0)
        first = self.driver.step(frame, bots_only=True)
        self.driver.step(replace(frame, time=.2), bots_only=True)
        self.brain.writer.submit.assert_called_once()
        self.brain.writer.submit.return_value.done.return_value = True
        self.brain.writer.submit.side_effect = RuntimeError("shutting down")
        self.assertEqual(first, self.driver.step(replace(frame, time=.4), bots_only=True))
        self.brain.writer = self.writer
        with patch("match_brain_lan._publish_trace", side_effect=OSError("busy")):
            self.assertEqual(first, self.step(9))
        self.assertFalse(self.path.exists())
