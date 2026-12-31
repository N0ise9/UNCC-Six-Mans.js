"""Autonomous LAN publication and packet handling without running the game."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from rlbot import config

from arena import Controls
from bot import AGENT_ID, MatchBot, Phase
from lan_teams import Teams
from match_controls import FILE, lineup, publish_controls
from match_freedom import Direct, SHAPES, sample
import match_live
from match_moves import Moves, SHAPES as MOVE_SHAPES, STATE, STEPS
from match_policy import BASE_WIDTH, N, WIDTH
from match_retention import LENGTH
from match_rotation import SIGNALS
from simulation import Simulation
from tests.runtime.test_bot import packet


def zeros(shapes):
    return tuple(np.zeros(s, np.float32) for s in shapes)


def library(count):
    launches, starts, actions = zeros(((5, STEPS, 8), (count, STATE), (count, LENGTH, 8)))
    launches[:, 0, 0] = .375
    launches[:, 0, 6] = 1.
    starts[:, 0] = np.arange(count)
    actions[:, :, 1] = -.25
    network = zeros(MOVE_SHAPES)
    network[-1][-1] = .5
    return Moves(launches, starts, actions, network)


class AutonomousLAN(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.home/"match"
        for folder in (self.folder, self.home/"academy"):
            folder.mkdir()
            (folder/"enabled").touch()
        (self.home/"academy/status.json").write_text("{}")
        skills = self.enterContext(patch("match_skills.Skills"))
        skills.return_value.rows = {"run": [4], "generation": [1945]}
        self.report = dict(generation=222, academy=dict(run=4, generation=1945, count=N),
                           freedom=dict(foundationGeneration=115, updates=97, autonomous=dict(updates=12)))
        self.reference = zeros(match_live.SHAPES)
        self.reference[0][0, 0] = 1.
        self.actor = zeros(SHAPES)
        self.actor[-1][:5] = (9., -9., -9., 9., 9.)
        self.actor[-1][10:13] = 20.
        match_live.publish(self.folder, self.report, zeros(match_live.SHAPES))
        publish_controls(self.folder, self.report, self.reference, Direct(self.actor))

    def load(self, mode):
        return lineup(self.home, *match_live.load(self.home), mode=mode)

    def client(self):
        session = match_live.Session(self.home)
        client = MatchBot(AGENT_ID, session)
        client.match_config = config.load_match_config(Path(__file__).resolve().parents[2] / "rlbot.toml")
        client.index, client.team, client.player_id = 1, 0, 99
        client.initialize()
        return client

    def test_distinguish_absolute_weights_from_same_shape_legacy_and_reference(self):
        gen, reference, actor, mode, updates, base = self.load("learner")
        self.assertEqual((gen, mode, updates, base), (222, "learner", 12, 115))
        self.assertIsInstance(actor, Direct)
        self.assertIsNone(actor.moves)
        self.assertFalse(any(w.flags.writeable for w in (*actor.weights, *reference)))
        self.assertEqual(reference[0][0, 0], 1.)
        for name, expected, marker in (("protected", 115, 1.), ("standard", 222, 0.)):
            gen, weights, actor, mode, updates, base = self.load(name)
            self.assertEqual((gen, actor, mode, updates, base), (expected, None, name, 0, expected))
            self.assertEqual(weights[0][0, 0], marker)
        publish_controls(self.folder, self.report, self.reference, self.actor)
        _, _, actor, _, updates, _ = self.load("learner")
        self.assertIsInstance(actor, tuple)
        self.assertEqual(updates, 97)
        self.assertFalse(any(w.flags.writeable for w in actor))

    def test_champion_identifies_its_real_generation_in_a_fresh_export_pair(self):
        r = self.report["freedom"]["autonomous"]
        for actor in (self.actor, Direct(self.actor), Direct(self.actor, library(3))):
            r.update(selected=isinstance(actor, Direct), promotion=dict(generation=197, updates=3))
            publish_controls(self.folder, self.report, self.reference, actor)
            gen, _, loaded, mode, updates, base = self.load("learner")
            self.assertEqual((gen, mode, updates, base), (197, "learner", 3, 115))
            self.assertEqual(isinstance(actor, Direct), isinstance(loaded, Direct))
            if isinstance(actor, Direct):
                self.assertEqual(loaded.moves is None, actor.moves is None)
            self.assertEqual(self.load("standard")[0], 222)
            self.assertEqual(self.load("protected")[0], 115)
            self.assertEqual(lineup(self.home, 223, self.reference, mode="learner")[3], "standard")
        r["promotion"]["generation"] = 224
        with self.assertRaises(ValueError):
            publish_controls(self.folder, self.report, self.reference, actor)

    def test_motion_selector_and_precise_controls_reach_the_live_driver_together(self):
        for count in (0, 3):
            original = library(count)
            publish_controls(self.folder, self.report, self.reference, Direct(self.actor, original))
            with np.load(self.folder/FILE, allow_pickle=False) as saved:
                self.assertEqual(saved["header"].tolist(), [3, 222, 115, 12, 4, 1945, 1, count])
                self.assertEqual(len(saved.files), 1+len(self.reference)+len(self.actor)+7)
            gen, reference, actor, mode, updates, base = self.load("learner")
            self.assertEqual((gen, mode, updates, base), (222, "learner", 12, 115))
            self.assertIsInstance(actor.moves, Moves)
            for src, dst in zip(original.arrays(), actor.moves.arrays(), strict=True):
                np.testing.assert_array_equal(src, dst)
                self.assertFalse(dst.flags.writeable)
            self.assertIsNone(self.load("protected")[2])
            self.assertIsNone(self.load("standard")[2])
            sim = Simulation(22, 1)
            sim.reset("kickoff")
            driver = match_live.Driver(match_live.Session(self.home))
            self.assertEqual(driver.step(sim.neural_frame(0)), Controls(.375, boost=True))
            self.assertTrue(driver.direct.move.taken)

    def test_invalid_moves_never_publish_or_silently_fall_back_to_raw_actor(self):
        moves = library(2)
        actor = Direct(self.actor, moves)
        publish_controls(self.folder, self.report, self.reference, actor)
        file = self.folder/FILE
        with np.load(file, allow_pickle=False) as saved:
            data = dict(saved)
        moves.actions.flags.writeable = True
        moves.actions[0, 0, 6] = .25
        with self.assertRaises(ValueError):
            publish_controls(self.folder, self.report, self.reference, actor)
        self.assertIsInstance(self.load("learner")[2].moves, Moves)
        offset = len(self.reference)+len(self.actor)
        for i in range(7):
            name = f"arr_{offset+i}"
            bad = data[name].copy()
            bad.flat[0] = np.nan
            np.savez(file, **{**data, name: bad})
            self.assertEqual(self.load("learner")[3], "standard")
        header = data["header"].copy()
        header[-1] += 1
        for invalid in ({"header": header}, {"header": np.array([2, 222, 115, 12, 4, 1945, 1])},
                        {f"arr_{offset+2}": moves.actions}, {f"arr_{offset+1}": moves.starts[:1]}):
            np.savez(file, **{**data, **invalid})
            self.assertEqual(self.load("learner")[3], "standard")
        data.pop(f"arr_{offset+6}")
        np.savez(file, **data)
        self.assertEqual(self.load("learner")[3], "standard")

    def test_invalid_or_stale_files_never_reinterpret_an_actor(self):
        file = self.folder/FILE
        with np.load(file, allow_pickle=False) as saved:
            data = dict(saved)
        header = data["header"]
        self.assertEqual(header.tolist(), [2, 222, 115, 12, 4, 1945, 1])
        self.actor[-1][0] = np.inf
        with self.assertRaises(ValueError):
            publish_controls(self.folder, self.report, self.reference, Direct(self.actor))
        self.assertIsInstance(self.load("learner")[2], Direct)
        for i, value in ((0, 1), (0, 3), (1, 221), (2, 225), (3, -1), (3, 108),
                         (4, 12), (5, 1946), (6, 0), (6, 2)):
            with self.subTest(field=i, value=value):
                bad = header.copy()
                bad[i] = value
                np.savez(file, **{**data, "header": bad})
                self.assertEqual(self.load("learner")[2:], (None, "standard", 0, 222))
        np.savez(file, **{**data, "header": header[:-1]})
        self.assertEqual(self.load("learner")[3], "standard")
        data[f"arr_{len(self.reference)}"][0, 0] = np.nan
        np.savez(file, **data)
        self.assertEqual(self.load("learner")[3], "standard")
        file.write_bytes(b"partial")
        self.assertEqual(self.load("learner")[3], "standard")

    def test_uses_absolute_controls_from_kickoff_and_forwards_receipt(self):
        with patch("match_rollout.Seat", side_effect=AssertionError("unexpected tactic")), \
                patch("match_free_play.spawn_role", return_value=1) as rank, \
                patch("match_freedom.sample", wraps=sample) as policy:
            client = self.client()
            with patch.object(client.driver.direct, "refine", wraps=client.driver.direct.refine) as refine:
                for tick in range(16):
                    p = packet(1.+tick/120, Phase.Kickoff if tick < 4 else Phase.Active)
                    c = client.get_output(p)
                    self.assertEqual((c.throttle, c.steer, c.pitch, c.yaw, c.roll), (1., -1., -1., 1., 1.))
                    self.assertTrue(c.jump and c.boost and c.handbrake)
                    self.assertEqual(client.get_output(p).pack(), c.pack())
                rank.assert_called_once()
                self.assertEqual(policy.call_args_list[0].args[1][26], .5)
                self.assertEqual(policy.call_count, 2)
                self.assertEqual(refine.call_count, 14)
                self.assertTrue(all(call.args[1] is None for call in refine.call_args_list))
        for call in policy.call_args_list:
            obs = call.args[1]
            self.assertFalse(obs[-8:].any())
            self.assertFalse(obs[BASE_WIDTH-N:BASE_WIDTH].any())
        Teams(self.home).heartbeat("playing")
        for file in ("playing.json", "play-status.json"):
            report = json.loads((self.folder/file).read_bytes())
            self.assertIs(report["autonomous"], True)
            self.assertEqual((report["controlMode"], report["generation"], report["controlUpdates"],
                              report["foundationGeneration"]), ("learner", 222, 12, 115))

    def test_uses_current_role_and_holds_analog_brake_between_actual_pulses(self):
        self.actor[-1].fill(0.)
        self.actor[-1][0] = np.arctanh(-.25/1.1)
        publish_controls(self.folder, self.report, self.reference, Direct(self.actor))
        session = match_live.Session(self.home)
        session.experience = Mock()
        driver = match_live.Driver(session)
        sim = Simulation(90, 2)
        sim.reset("midfield")
        f = sim.neural_frame(1)
        f = replace(f, me=replace(f.me, vel=(950., 0., 0.), yaw=0.))
        with patch("match_freedom.sample", wraps=sample) as policy:
            commands = [driver.step(replace(f, time=1.+i/120), bots_only=True) for i in range(16)]
        for first in (0, 8):
            pedals = [a.throttle for a in commands[first:first+8]]
            self.assertEqual(pedals.count(-1.), 2)
            self.assertEqual(pedals.count(0.), 6)
        self.assertEqual(policy.call_count, 2)
        self.assertEqual(session.experience.offer.call_count, 2)
        x = policy.call_args_list[-1].args[1]
        current = session.plans[1].roles[f.me.id]
        np.testing.assert_allclose(x[WIDTH:WIDTH+SIGNALS], current.features)
        self.assertEqual(x[-17], commands[7].throttle)
        self.assertAlmostEqual(driver.direct.held.throttle, -.25)

    def test_mode_can_change_in_both_directions_only_between_matches(self):
        client = self.client()
        selector = self.folder/"lan-teams.json"
        self.assertEqual(client.get_output(packet(1.)).throttle, 1.)
        selector.write_text('{"controlMode":"protected"}')
        client.get_output(packet(1.2, Phase.Countdown))
        self.assertEqual(client.get_output(packet(1.4)).throttle, 1.)
        client.get_output(packet(1.6, Phase.Ended, ball=False))
        with patch("match_rollout.Seat") as seat:
            seat.return_value.drive.return_value = Controls(-.5)
            self.assertEqual(client.get_output(packet(2.)).throttle, -.5)
            self.assertFalse(client.driver.autonomous)
            self.assertIsNone(client.driver.direct)
            self.assertNotIn("autonomous", json.loads((self.folder/"playing.json").read_bytes()))
            selector.write_text('{"controlMode":"learner"}')
            self.assertEqual(client.get_output(packet(2.2)).throttle, -.5)
            client.get_output(packet(2.5, Phase.Ended, ball=False))
            self.assertEqual(client.get_output(packet(3.)).throttle, 1.)
            self.assertTrue(client.driver.autonomous)
            self.assertIsNone(client.driver.seat)
            self.assertEqual(seat.return_value.drive.call_count, 2)


if __name__ == "__main__":
    unittest.main()
