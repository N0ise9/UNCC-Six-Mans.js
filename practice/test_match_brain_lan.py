"""Exercise the optional LAN trace without connecting to a game."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from time import time
from unittest import TestCase
from unittest.mock import Mock, patch

from arena import Controls
import match_brain
from match_live import Driver, Session
from simulation import Simulation
from test_match_analog import actor_for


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

    def test_marker_freshness_and_no_human_or_unbalanced_capture(self):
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
        self.assertFalse(self.brain.wants(replace(f, others=f.others+(f.others[0],))))
        self.session.control_mode = "standard"
        self.step(9)
        self.assertIsNone(self.brain.pending)
        self.assertFalse(self.path.exists())

    def test_one_seat_five_hz_history_resets_with_play_and_generation(self):
        self.marker.touch()
        self.refresh()
        other = Driver(self.session)
        with patch("match_brain.snapshot", wraps=match_brain.snapshot) as emit:
            for tick in range(25):
                self.step(tick)
                self.step(tick, other, 1)
            self.assertEqual(emit.call_count, 9)
            self.assertTrue(all(c.args[4] == 0 for c in emit.call_args_list))
            self.assertEqual(len(emit.call_args.args[-1]), 6)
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

    def test_worker_uses_actual_prepared_state_and_action_for_both_policies(self):
        threads = []
        real = match_brain.decision

        def capture(*args):
            threads.append(get_ident())
            return real(*args)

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
        with patch("match_brain_lan.save_snapshot", side_effect=OSError("busy")):
            self.assertEqual(first, self.step(9))
        self.assertFalse(self.path.exists())
