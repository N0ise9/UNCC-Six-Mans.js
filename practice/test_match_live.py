"""Local RLBot packet and policy boundaries without starting Rocket League."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from rlbot import config, flat

from arena import Controls
from bot import AGENT_ID, MatchBot, Phase
from match_live import FILE, SHAPES, Session, available, load, publish
from test_bot import packet


class MatchPlayer(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        for folder in ("match", "academy"):
            (self.home/folder).mkdir()
            (self.home/folder/"enabled").touch()
        (self.home/"academy/status.json").write_text("{}")
        self.report = dict(generation=8123, academy=dict(run=135, generation=225, count=84))
        self.w = tuple(np.zeros(d, np.float32) for d in SHAPES)
        skills = patch("match_skills.Skills")
        self.motor = skills.start().return_value
        self.addCleanup(skills.stop)
        self.motor.rows = {"run": [135], "generation": [225]}
        self.publish()
        self.session = Session(self.home)

    def publish(self):
        publish(self.home/"match", self.report, self.w)

    def create(self):
        client = MatchBot(AGENT_ID, self.session)
        client.match_config = config.load_match_config(Path(__file__).with_name("rlbot.toml"))
        client.index, client.team, client.player_id = 1, 0, 99
        client.initialize()
        return client

    def test_atomic_latest_generation_and_mismatched_academy(self):
        self.assertEqual(available(self.home), 8123)
        self.assertFalse(load(self.home)[1][0].flags.writeable)
        self.w[2][0, 0] = math.inf
        with self.assertRaises(ValueError):
            self.publish()
        self.assertEqual(available(self.home), 8123)
        self.w[2][0, 0] = 0.
        self.report["academy"]["run"] += 1
        self.publish()
        self.assertIsNone(available(self.home))
        (self.home/"match"/FILE).write_bytes(b"incomplete")
        self.assertIsNone(available(self.home))

    def test_pin_latest_until_rematch_and_never_drive_other_slots(self):
        client = self.create()
        car = client.driver.seat
        with patch.object(car, "drive", return_value=Controls(1., .25)) as drive:
            self.assertEqual(client.get_output(packet(1.)).throttle, 1.)
            self.assertEqual(json.loads((self.home/"match/playing.json").read_bytes())["generation"], 8123)
            self.report["generation"] += 1
            self.publish()
            client.get_output(packet(2., Phase.Countdown))
            client.get_output(packet(3., Phase.Kickoff))
            self.assertEqual(self.session.generation, 8123)
            self.assertIs(self.session.weights, car.weights)
            for p in (packet(3.1, is_bot=False), packet(3.1, player_id=31), packet(3.1, team=1),
                      packet(3.1, Phase.Paused), packet(4., Phase.Ended, ball=False)):
                self.assertEqual(client.get_output(p).pack(), flat.ControllerState().pack())
            self.assertEqual(drive.call_count, 2)
            client.get_output(packet(5.))
            self.assertEqual(self.session.generation, 8124)
            self.assertIs(self.session.weights, car.weights)

    def test_15hz_selection_120hz_correction_receives_intermediate_contact_once(self):
        client = self.create()
        self.motor.refine.return_value = Controls(1.)
        with patch.object(client.driver.seat, "drive", return_value=Controls(1.)) as drive:
            for i in range(17):
                stamp = flat.Touch(1+2/120) if i >= 2 else None
                p = packet(1+i/120, latest_touch=stamp)
                client.get_output(p)
                client.get_output(p)
            self.assertEqual([call.args[0].touched for call in drive.call_args_list], [False, True, False])
            self.assertEqual(self.motor.refine.call_count, 14)

    def test_independent_fractional_braking(self):
        client = self.create()
        self.motor.refine.return_value = Controls(-.25)
        with patch.object(client.driver.seat, "drive", return_value=Controls(-.25)):
            physics = flat.Physics(velocity=flat.Vector3(600, 0, 0))
            pedals = [client.get_output(packet(1+i/120, physics=physics)).throttle for i in range(8)]
            self.assertEqual(pedals.count(-.25), 2)
            self.assertEqual(pedals.count(0.), 6)
