"""Lightweight LAN tests. No Torch, game connection or live disk writes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from arena import Controls
import league_live
from match_controls import selection
from match_freedom import SHAPES
from match_live import Driver, Session, available, publish, SHAPES as STANDARD
from match_moves import SHAPES as SELECTOR, SPAWNS, STATE, STEPS, Sequence
from match_retention import LENGTH
from simulation import Simulation


class LeagueLive(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.folder = self.home/"competitive/league"
        self.folder.mkdir(parents=True)
        self.base = self.home/"match"
        for path in (self.base, self.home/"academy"):
            path.mkdir()
            (path/"enabled").touch()
        (self.home/"academy/status.json").write_text("{}")
        self.academy = dict(run=17, generation=987, count=84)
        patcher = patch("match_skills.Skills")
        patcher.start().return_value.rows = {"run": [17], "generation": [987]}
        self.addCleanup(patcher.stop)
        publish(self.base, dict(generation=55, academy=self.academy),
                tuple(np.zeros(s, np.float32) for s in STANDARD))
        self.model = {name: np.zeros(shape, np.float32)
                      for name, shape in zip(league_live.LAYERS, SHAPES, strict=True)}
        self.moves = [np.zeros(s, np.float32) for s in
                      ((len(SPAWNS), STEPS, 8), (0, STATE), (0, LENGTH, 8), *SELECTOR)]
        self.moves[0][:, 0, 0] = 1.

    def champion(self, update=0, academy=None, **options):
        (self.folder/"champion.pt").write_bytes(f"snapshot {update}".encode())
        self.model["4.bias"][0] = .5 if update == 0 else -.5
        league_live.publish(self.folder, dict(model=self.model, moves=self.moves, update=update, **options),
                            55, academy or self.academy)

    def test_no_direct_kickoffs_preserves_legacy_headers(self):
        for fast in (False, True):
            for options in ({}, {"directSpawns": 0}):
                self.champion(25, precision=fast, **options)
                with np.load(self.folder/league_live.FILE) as archive:
                    np.testing.assert_array_equal(archive["header"], [2 if fast else 1, 55, 25, 17, 987, 84])
                generation, updates, actor = league_live.load(self.home, 55)
                self.assertEqual((generation, updates, actor.precision, actor.moves.direct_spawns), (55, 25, fast, 0))

    def test_lan_uses_direct_kickoffs_only_for_selected_spawns(self):
        for mask in (1, 0b10110, 31):
            self.champion(25, precision=True, directSpawns=mask)
            actor = Session(self.home).actor
            self.assertTrue(actor.precision)
            self.assertEqual(actor.moves.direct_spawns, mask)
            self.assertFalse(actor.moves.launches.flags.writeable)
            for row, line in enumerate(SPAWNS):
                frame = Mock(kickoff=True, me=Mock(demolished=False, pos=(line, 0, 0), direction=1, vel=(0, 0, 0)))
                proposal = Sequence().propose(actor.moves, np.zeros(STATE, np.float32), frame, 0)
                self.assertEqual(proposal is None, bool(mask & (1 << row)))
        (self.folder/"champion.pt").write_bytes(b"changed")
        self.assertIsNone(league_live.available(self.home))

    def test_invalid_direct_spawns_never_replace_export_or_load(self):
        self.champion(precision=True, directSpawns=15)
        path = self.folder/league_live.FILE
        before = path.read_bytes()
        for mask in (True, False, -1, 32, 1.0, None):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                self.champion(precision=True, directSpawns=mask)
        with self.assertRaises(ValueError):
            self.champion(directSpawns=1)
        self.assertEqual(path.read_bytes(), before)
        with np.load(path) as archive:
            content = dict(archive)
        for version, tail in ((1, [15]), (2, [15]), (3, []), (3, [0]), (3, [-1]), (3, [32]), (4, [15])):
            content["header"] = np.array([version, 55, 0, 17, 987, 84, *tail], np.int64)
            np.savez(path, **content)
            with self.subTest(version=version, tail=tail), self.assertRaises(ValueError):
                league_live.load(self.home, 55)

    def test_default_league_champion_uses_only_exam_proposals_and_never_records_legacy_experience(self):
        self.assertEqual(selection(self.base), "learner")
        self.champion()
        self.assertEqual(selection(self.base), "champion")
        self.assertEqual(league_live.available(self.home), (55, 0))
        session = Session(self.home)
        session.experience, session.brain = Mock(), Mock()
        driver = Driver(session)
        self.assertIsNone(driver.direct.academy)
        self.assertIsNotNone(driver.direct.weights.moves)
        self.assertFalse(driver.actor.weights[0].flags.writeable)
        self.assertFalse(driver.actor.moves.launches.flags.writeable)
        sim = Simulation(17, 1)
        sim.reset("midfield")
        frame = sim.neural_frame(0)
        from match_free_play import Adapter
        reference = Adapter(session.actor, None, home=self.home, foundation=None)
        expected, _ = reference.step(frame, None, None)
        action = driver.step(frame, bots_only=True)
        self.assertEqual(action, expected)
        session.brain.offer.assert_called_once()
        session.experience.offer.assert_not_called()

    def test_promotion_refreshes_in_lobby_and_on_rematch_only(self):
        self.champion()
        session = Session(self.home)
        self.champion(17)
        session.observe(1.)
        self.assertEqual((session.generation, session.updates), (72, 17))
        message = json.loads((self.base/"playing.json").read_bytes())
        self.assertEqual((message["controlMode"], message["controlUpdates"], message["foundationGeneration"]),
                         ("champion", 17, 55))
        actor = session.actor
        self.champion(48)
        session.observe(50.)
        self.assertIs(session.actor, actor)
        session.observe(51., ended=True)
        session.observe(52.)
        self.assertEqual(session.updates, 48)
        self.assertIsNot(session.actor, actor)
        self.champion(84)
        session.observe(1.)
        self.assertEqual(session.updates, 84)
        self.assertEqual(available(self.home), 139)

    def test_invalid_or_stale_champion_never_substitutes_a_different_driver(self):
        self.champion()
        session = Session(self.home)
        session.observe(1.)
        driver = Driver(session)
        (self.folder/"champion.pt").write_bytes(b"changed")
        self.assertIsNone(available(self.home))
        with self.assertRaises(ValueError):
            Session(self.home)
        session.observe(5.)
        self.assertFalse(session.unavailable)
        session.observe(6., ended=True)
        session.observe(7.)
        self.assertTrue(session.unavailable)
        self.assertEqual(driver.step(None), Controls())
        self.champion(18)
        session.observe(8.)
        self.assertTrue(session.unavailable)
        session.observe(9., ended=True)
        session.observe(10.)
        self.assertFalse(session.unavailable)
        self.assertEqual(session.updates, 18)
        self.champion(19, {**self.academy, "run": 99})
        self.assertIsNone(league_live.available(self.home))
        (self.folder/"champion.npz").write_bytes(b"broken")
        self.assertIsNone(available(self.home))
        (self.base/"lan-teams.json").write_text('{"controlMode":"standard"}')
        self.assertEqual(Session(self.home).control_mode, "standard")
        for mode in ("learner", "protected"):
            (self.base/"lan-teams.json").write_text(json.dumps(dict(controlMode=mode)))
            self.assertEqual(selection(self.base), mode)

    def test_invalid_publish_preserves_previous_export(self):
        self.champion()
        self.model["4.bias"][1] = np.nan
        with self.assertRaises(ValueError):
            self.champion()
        self.assertEqual(league_live.available(self.home), (55, 0))
        self.model["4.bias"][1] = 0.
        self.moves[0][1, 0, 7] = 2.
        with self.assertRaises(ValueError):
            self.champion()
