"""Anonymous LAN practice and replay restoration without starting the game."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from math import dist, pi
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from rlbot import config, flat

from arena import Car, Controls, Frame
from bot import AGENT_ID, MatchBot, Phase
import match_lan_experience as experience
from simulation import Simulation
from tests.runtime.test_bot import packet


def challenge(size=1, side=0):
    sim = Simulation(29, size)
    sim.reset("midfield")
    pads = tuple((x, y, big, 6. if i == 3 else 1.5 if i == 8 else 0.)
                 for i, (x, y, big, _) in enumerate(sim.neural_frame(side).pads))
    me = Car(8612891, side, (-500., -1400., 17.), (240., 980., 0.), pi/2, 31.,
             angular=(.07, .04, .31))
    others = [Car(7485511, 1-side, (320., 1450., 17.), (0., -980., 0.), -pi/2, 19.)]
    for i in range(1, size):
        others.append(Car(720000+i, 1-side, (1100.*i, 3400., 17.), (-50., 90., 0.), .4, 51.))
        others.append(Car(550000+i, side, (-1700.*i, -3280., 17.), (740., 0., 0.), 0., 15.))
    return Frame(18., me, tuple(reversed(others)), (20., 115., 290.), (90., -850., 160.),
                 scores=(7, 5), remaining=232., prediction=((1., (1111., 1111., 1111.)),),
                 pads=pads[::-1], spin=(.4, -1.2, .3), flip_available=True)


class RestoreTests(unittest.TestCase):
    def test_mirror_and_worker_roundtrip_keep_cars_rotation_and_pad_timers(self):
        for size in (1, 2, 3):
            for side in (0, 1):
                f = challenge(size, side)
                scene = pickle.loads(pickle.dumps(experience.from_replay(f)))
                self.assertEqual(scene.side, side)
                for d, start in ((1, scene), (-1, scene.mirrored())):
                    with self.subTest(size=size, side=side, d=d):
                        sim = Simulation(19, size)
                        start.restore(sim)
                        self.assertEqual(start.side, side if d == 1 else 1-side)
                        first = sim.neural_frame(start.side)
                        self.assertEqual(first.me.team, start.side)
                        self.assertNotEqual(first.me.id, f.me.id)
                        self.assertEqual(first.me.pos, (-500*d, -1400*d, 17))
                        self.assertLess(dist(first.me.vel, (240*d, 980*d, 0)), .001)
                        self.assertAlmostEqual(first.me.angular[0], .07*d, places=5)
                        self.assertAlmostEqual(first.me.yaw, d*pi/2, places=5)
                        self.assertLess(dist(first.ball, (20*d, 115*d, 290)), .001)
                        self.assertLess(dist(first.velocity, (90*d, -850*d, 160)), .001)
                        self.assertAlmostEqual(first.spin[1], -1.2*d, places=5)
                        self.assertFalse(first.kickoff or first.touched)
                        self.assertEqual(first.scores, (0, 0))
                        for i in range(2*size):
                            car = sim.neural_frame(i).me
                            self.assertTrue(car.grounded)
                            self.assertEqual(car.team, i % 2)
                        self.assertCountEqual(first.pads, [(d*x, d*y, big, t) for x, y, big, t in f.pads])
                        self.assertFalse(sim.step_neural(*([Controls()]*(2*size))))
                        self.assertGreater(sim.frame(start.side).me.pos[1]*d, -1400)
                        self.assertLess(max(p[3] for p in sim.neural_frame(start.side).pads), 6.)

    def test_replays_need_no_future_or_unknown_inputs(self):
        f = replace(challenge(2, 1), pads=(), spin=None, flip_available=None)
        scene = experience.from_replay(f)
        self.assertEqual(scene, experience.from_replay(replace(f, prediction=(), scores=(0, 0),
                                                              remaining=None, touched=True)))
        sim = Simulation(90, 2)
        scene.restore(sim)
        self.assertEqual(sim.neural_frame(1).spin, (0., 0., 0.))
        self.assertTrue(all(p[3] == 0. for p in sim.neural_frame(1).pads))
        with self.assertRaises(ValueError):
            scene.restore(Simulation(91, 1))

    def test_unrestorable_or_impossible_states_are_rejected(self):
        f = challenge()
        for bad in (replace(f, kickoff=True), replace(f, flip_available=False),
                    replace(f, others=()), replace(f, ball=f.me.pos), replace(f, ball=(0, 5220, 93)),
                    replace(f, velocity=(float("nan"), 0., 0.)), replace(f, spin=(0, 0, 60)),
                    replace(f, pads=f.pads[:-1]), replace(f, pads=(f.pads[0],)*34),
                    replace(f, others=(replace(f.others[0], team=f.me.team),))):
            self.assertIsNone(experience.from_replay(bad))
        for car in (replace(f.me, demolished=True), replace(f.me, grounded=False),
                    replace(f.me, pos=(0., 0., 185.)), replace(f.me, roll=pi),
                    replace(f.me, boost=150), replace(f.me, vel=(3200., 0., 0.)),
                    replace(f.me, id=f.others[0].id)):
            self.assertIsNone(experience.from_replay(replace(f, me=car)))


class CaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.path = self.home/"match"/experience.FILE

    def test_writer_only_keeps_latest_24_anonymous_positions(self):
        f = challenge()
        with ThreadPoolExecutor(max_workers=1) as writer:
            recorder = experience.Recorder(self.home, writer)
            for i in range(27):
                recorder.offer(replace(f, time=i*6., ball=(20., 115.+i, 290.)))
                recorder.pending.result(timeout=5)
        raw = self.path.read_text()
        rows = json.loads(raw)["positions"]
        self.assertEqual(len(rows), 24)
        self.assertEqual([r["ball"][1] for r in rows], list(range(118, 142)))
        self.assertEqual(set(rows[-1]), {"side", "cars", "ball", "velocity", "spin", "pads"})
        for text in ("8612891", "7485511", "1111", "controls", "scores", "time", "remaining"):
            self.assertNotIn(text, raw)
        self.assertIsNone(experience.recent(self.home, 2, 123))
        self.assertIsInstance(experience.recent(self.home, 1, 123), experience.Situation)
        self.assertEqual(experience.recent(self.home, 1, 123), experience.recent(self.home, 1, 123))

    def test_bad_file_or_bad_row_cannot_reach_native_physics(self):
        self.path.parent.mkdir()
        self.assertIsNone(experience.recent(self.home, 1, 1))
        for raw in (b"broken", b"[]", b"null", b'{"version":1,"positions":[null]}',
                    b"x"*(experience._MAX_BYTES+1)):
            self.path.write_bytes(raw)
            self.assertIsNone(experience.recent(self.home, 1, 1))
        experience._append(self.home, experience.from_replay(challenge()))
        doc = json.loads(self.path.read_text())
        doc["positions"][0]["pads"][1] = 25.
        self.path.write_text(json.dumps(doc))
        self.assertIsNone(experience.recent(self.home, 1, 1))

    def test_pending_disk_work_never_backlogs_or_blocks_a_driver(self):
        f = challenge()
        experience.Recorder(self.home, None).offer(f)
        self.assertFalse(self.path.exists())
        writer = Mock()
        future = writer.submit.return_value
        future.done.return_value = False
        recorder = experience.Recorder(self.home, writer)
        for bad in (replace(f, kickoff=True), replace(f, touched=True), replace(f, pads=()),
                    replace(f, ball=(0., -1350., 93.)), replace(f, ball=(0., 3250., 93.))):
            recorder.offer(bad)
        writer.submit.assert_not_called()
        recorder.offer(f)
        recorder.offer(replace(f, time=f.time+10))
        self.assertEqual(writer.submit.call_count, 1)
        future.result.assert_not_called()
        self.assertIsInstance(writer.submit.call_args.args[2], experience.Situation)
        future.done.return_value = True
        recorder.offer(replace(f, time=f.time+.2))
        self.assertEqual(writer.submit.call_count, 1)
        writer.submit.side_effect = RuntimeError("shutting down")
        recorder.offer(replace(f, time=f.time+10))
        self.assertFalse(self.path.exists())

    def test_player_packets_require_bot_only_roster_and_active_local_learner(self):
        session = SimpleNamespace(home=self.home, actor=object(), weights=(), lock=Lock(),
                                  observe=Mock(), control_mode="learner", experience=Mock())
        client = MatchBot(AGENT_ID, session)
        client.match_config = config.load_match_config(Path(__file__).resolve().parents[2] / "rlbot.toml")
        client.index, client.team, client.player_id = 1, 0, 99
        with patch("match_rollout.Seat") as seat, patch("match_free_play.Adapter") as adapter:
            client.initialize()
            seat.return_value.weights = session.weights
            seat.return_value.drive.return_value = Controls()
            adapter.return_value.step.return_value = Controls(), None
            client.get_output(packet(1.))
            session.experience.offer.assert_not_called()
            for now, mode in ((2., "protected"), (3., "learner")):
                p = flat.GamePacket(match_info=flat.MatchInfo(seconds_elapsed=now, match_phase=Phase.Active),
                                    players=[flat.PlayerInfo(team=1, player_id=40, is_bot=True),
                                             flat.PlayerInfo(team=0, player_id=99, is_bot=True)],
                                    teams=[flat.TeamInfo(0, 0), flat.TeamInfo(1, 0)], balls=[flat.BallInfo()])
                session.control_mode = mode
                client.get_output(p)
            session.experience.offer.assert_called_once()
            self.assertEqual(session.experience.offer.call_args.args[0].time, 3.)


if __name__ == "__main__":
    unittest.main()
