"""Launch, motion, CPU export, Brain and assessment integration for designs."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

import league_exam
import league_live
import match_brain
from arena import Controls
from competitive_checks import driver
from league_design import Policy
from league_design_cpu import motion
from league_precision import midpoint
from match_free_play import Adapter
from match_freedom import PRESSES, SHAPES, _parameters
from match_live import Driver, Session, SHAPES as STANDARD, publish
from match_moves import SHAPES as SELECTOR, SPAWNS, STATE, STEPS
from match_retention import LENGTH
from simulation import Simulation


def template():
    legacy = {key: torch.zeros(shape) for key, shape in zip(league_live.LAYERS, SHAPES, strict=True)}
    legacy["4.bias"][:5] = -3.
    moves = [torch.zeros(s) for s in
             ((len(SPAWNS), STEPS, 8), (0, STATE), (0, LENGTH, 8), *SELECTOR)]
    moves[0][:, 0, 0] = 1.
    return dict(update=70, precision=True, model=legacy, moves=moves)


def packet(name="motion", **kw):
    export = Policy(name).export()
    export["weights"] = {k: torch.from_numpy(v) for k, v in export["weights"].items()}
    return dict(template(), design=export, **kw)


def command(design, x, history):
    raw = design(x, history)
    axes, _, shift = _parameters(raw, np.tanh)
    return Controls(*np.clip(axes, -1., 1.), *(shift+PRESSES >= 0))


class DesignLive(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.folder = self.home/"competitive/league"
        self.folder.mkdir(parents=True)
        for path in (self.home/"match", self.home/"academy"):
            path.mkdir()
            (path/"enabled").touch()
        (self.home/"academy/status.json").write_text("{}")
        self.academy = dict(run=17, generation=987, count=84)
        skills = patch("match_skills.Skills")
        skills.start().return_value.rows = {"run": [17], "generation": [987]}
        self.addCleanup(skills.stop)
        publish(self.home/"match", dict(generation=55, academy=self.academy),
                tuple(np.zeros(s, np.float32) for s in STANDARD))
        (self.folder/"champion.pt").write_bytes(b"protected")
        league_live.publish(self.folder, template(), 55, self.academy)
        self.enabled = self.folder/"design.enabled"
        self.design = self.folder/league_live.DESIGN_FILE

    def test_separate_champion_switch_only_when_enabled_and_at_match_boundary(self):
        before = (self.folder/league_live.FILE).read_bytes()
        session = Session(self.home)
        session.observe(0.)
        self.enabled.touch()
        self.assertIsNone(league_live.load(self.home, 55)[2].design)
        candidate = packet("gru", directSpawns=13)
        candidate["update"] = 188
        league_live.publish_design(self.folder, candidate, 55, self.academy)
        session.observe(1.)
        self.assertIsNone(session.actor.design)
        session.observe(2., ended=True)
        session.observe(3.)
        self.assertEqual(session.generation, 55+188)
        self.assertEqual(session.actor.design.name, "gru")
        self.assertEqual(session.actor.moves.direct_spawns, 13)
        self.assertEqual((self.folder/league_live.FILE).read_bytes(), before)
        self.assertEqual((self.folder/"champion.pt").read_bytes(), b"protected")
        # The design and legacy evaluations use exactly the frozen weights.
        expected = driver(candidate).design
        for k, a in session.actor.design.w.items():
            np.testing.assert_array_equal(a, expected.w[k])
        self.enabled.unlink()
        self.assertIsNone(league_live.load(self.home, 55)[2].design)

    def test_no_fallback_to_old_actions_on_bad_packets_or_stale_champion(self):
        self.enabled.touch()
        league_live.publish_design(self.folder, packet(), 55, self.academy)
        original = self.design.read_bytes()
        malformed = packet()
        malformed["design"]["weights"]["actor.bias"][0] = np.inf
        for bad in (template(), malformed, packet("joint", precision=False), packet("gru", directSpawns=32)):
            with self.assertRaises(ValueError):
                league_live.publish_design(self.folder, bad, 55, self.academy)
            self.assertEqual(self.design.read_bytes(), original)
        with self.assertRaises(ValueError):
            league_live.publish(self.folder, packet(), 55, self.academy)
        with self.assertRaises(ValueError):
            driver(malformed)
        with np.load(self.design) as z:
            data = dict(z)
        del data["design.actor.weight"]
        np.savez(self.design, **data)
        self.assertIsNone(league_live.available(self.home))
        self.design.write_bytes(original)
        (self.folder/"champion.pt").write_bytes(b"changed")
        self.assertIsNone(league_live.available(self.home))

    def test_distinct_seat_histories_and_midpoint_parity(self):
        actor = driver(packet("joint"))
        sim = Simulation(37, 1)
        sim.reset("midfield")
        first = sim.neural_frame(0)
        adapter = Adapter(actor, None)
        other = Adapter(actor, None)
        expected = np.zeros((6, 32), np.float32)
        for tick in range(10):
            frame = replace(first, time=tick/15, me=replace(first.me, boost=20+tick))
            x = adapter.prepare(frame, None, None)
            np.testing.assert_array_equal(adapter.weights.motion_history, expected)
            action, _ = adapter.step(frame, None, None, prepared=x)
            self.assertEqual(action, command(actor.design, x, expected))
            self.assertEqual(adapter.midpoint(frame), command(actor.design, midpoint(x, frame, action), expected))
            np.testing.assert_array_equal(adapter.weights.motion_history, expected)
            expected = np.vstack((expected[1:], motion(x)))
        self.assertIsNone(actor.motion_history)
        self.assertFalse(other.weights.motion_history.any())
        for boundary in (replace(frame, scores=(1, 0)), replace(frame, me=replace(frame.me, id=45)),
                         replace(frame, kickoff=True), replace(frame, time=0.),
                         replace(frame, me=replace(frame.me, demolished=True)), frame):
            adapter.step(boundary, None, None)
            self.assertFalse(adapter.weights.motion_history.any())

    def test_kickoff_proposal_releases_into_design_before_first_open_play_step(self):
        sim = Simulation(17, 1)
        sim.reset("kickoff")
        start = sim.neural_frame(0)
        for mask in (0, 31):
            actor = driver(packet("attention", directSpawns=mask))
            adapter = Adapter(actor, None)
            adapter.step(start, None, None)
            self.assertEqual(adapter.move is None, mask == 31)
            frame = replace(start, time=1/15, kickoff=False)
            x = adapter.prepare(frame, None, None)
            action, _ = adapter.step(frame, None, None, prepared=x)
            self.assertIsNone(adapter.sequence)
            self.assertIsNone(adapter.move)
            self.assertIsNotNone(adapter.fast_obs)
            self.assertEqual(action, command(actor.design, x, adapter.weights.motion_history))

    def test_lan_trace_freezes_actual_window_for_async_writer(self):
        self.enabled.touch()
        league_live.publish_design(self.folder, packet("motion"), 55, self.academy)
        session = Session(self.home)
        session.brain = Mock()
        seat = Driver(session)
        sim = Simulation(44, 1)
        sim.reset("midfield")
        frame = sim.neural_frame(0)
        for i in range(4):
            seat.step(replace(frame, time=i/15), bots_only=True)
        _, actor, generation, f, obs, ctrl, move = session.brain.offer.call_args.args
        window = actor.motion_history.copy()
        seat.step(replace(frame, time=4/15), bots_only=True)
        self.assertFalse(np.array_equal(seat.direct.weights.motion_history, window))
        self.assertEqual(ctrl, command(actor.design, obs, window))
        row = match_brain.decision(actor, obs, f, ctrl, 3, move=move)
        self.assertEqual(row["policy"][:5], match_brain._axes(ctrl))
        expected = actor.design.trace(obs, window)
        for name, v in zip(("h1", "h2"), expected[:2], strict=True):
            self.assertEqual(row[name], match_brain._activity(v[:96]))
        preview = match_brain.snapshot("lan", actor, generation, "LAN", 0, 1, [row])
        self.assertEqual((preview["hiddenWidth"], preview["architecture"]), (128, "motion"))

    def test_real_assessment_resumes_same_arena_across_intervals(self):
        candidate = driver(packet("gru"))
        old = driver(template())
        with patch.object(league_exam, "INTERVAL", 15):
            match = league_exam._game(self.home, candidate, old, (2, 535262, 1, "headToHead"), True)
            try:
                for _ in range(5):
                    self.assertIn("remaining", next(match))
            finally:
                match.close()
