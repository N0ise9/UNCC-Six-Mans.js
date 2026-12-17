import json
from math import dist, pi
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from arena import Controls
from policy import Model
from scenes import load_scenes
from simulation import Simulation
from train import ReplayPractice, run_drills


def scene(size=1):
    cars = [{"p": [1000 * (i // 2), 1500 if i % 2 else -1500, 450 if i % 2 else 17],
             "q": [0, -.707107, 0, .707107] if i % 2 else [0, 0, .707107, .707107],
             "v": [10, 600 + i, 0], "omega": [.25, -.5, i], "boost": i * 20}
            for i in range(2 * size)]
    return {"source": ("pro", "ssl", "elite")[size - 1], "ball": [25, 30, 400],
            "ballVelocity": [200, 300, 20], "ballSpin": [1, -2, 3], "cars": cars}


class SceneFileTests(unittest.TestCase):
    def test_training_repeats_starts_but_evaluation_never_sees_them(self):
        practice = ReplayPractice({1: [scene()], 2: [], 3: []})
        recorded = []
        original = Simulation.reset_scene

        def reset(sim, start):
            recorded.append(start)
            original(sim, start)

        with patch.object(Simulation, "reset_scene", reset):
            candidate = Model()
            run_drills(candidate, Model(), 8, 541, train=True, replay=practice)
            self.assertGreater(candidate.counts["updates"], 0)
            run_drills(candidate, Model(), 8, 541, train=False, replay=practice)
            run_drills(Model(), Model(), 8, 541, train=True, size=2, replay=practice)
        self.assertEqual(recorded, [scene()] * 4)
        self.assertEqual(practice.stats, {"replayScenes": 1, "replayDrills": 4, "proDrills": 4})

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "scenes.json"

    def read(self, **changes):
        data = {"version": 1, "modes": {str(i): [scene(i)] for i in (1, 2, 3)}}
        self.path.write_text(json.dumps(data | changes), encoding="utf-8")
        return load_scenes(self.path)

    def test_snapshot_contract(self):
        self.assertEqual(self.read(), {i: [scene(i)] for i in (1, 2, 3)})
        empty = {1: [], 2: [], 3: []}
        for changes in ({"version": True}, {"version": 2}, {"modes": None},
                        {"modes": {"1": [scene()], "2": []}},
                        {"modes": {"1": [scene()] * 513, "2": [], "3": []}}):
            self.assertEqual(self.read(**changes), empty)
        rows = [scene()] * 512
        self.assertEqual(self.read(modes={"1": rows, "2": [], "3": []})[1], rows)

    def test_unavailable_or_broken_snapshot(self):
        empty = {1: [], 2: [], 3: []}
        self.assertEqual(load_scenes(self.path), empty)
        for raw in (b"{", b"[]", b"\xff", b"[" * 1500, b" " * 4_000_001):
            self.path.write_bytes(raw)
            self.assertEqual(load_scenes(self.path), empty)

    def test_bad_rows_are_skipped_without_losing_valid_ones(self):
        bad = [None, {}, scene(2)]
        for change in ({"source": "unknown"}, {"id": "account"}, {"ballSpin": [7, 0, 0]},
                       {"ballVelocity": [5000, 4000, 0]}, {"ball": [1000, 5120, 90]},
                       {"ball": [0, 5200, 90]}, {"ball": [3900, 4600, 200]},
                       {"ball": [0, 0, 0]}, {"ball": [0, -1500, 80]}):
            bad.append(scene() | change)
        for change in ({"name": "player"}, {"boost": True}, {"boost": 101}, {"boost": -1},
                       {"omega": [0, 0, 600]}, {"q": [0, 0, 0, 0]}, {"q": [0, 0, 0]},
                       {"v": [0, 2700, 0]}, {"v": [0, "1", 0]}, {"v": [float("nan"), 0, 0]},
                       {"p": [10**400, 0, 0]}, {"p": [2000, 5600, 20]}, {"p": [0, 1500, 450]}):
            row = scene()
            row["cars"][0].update(change)
            bad.append(row)
        good = scene()
        good["cars"][0]["p"] = [0, -5400, 14]
        good["ball"] = [0, 0, 89]
        self.assertEqual(self.read(modes={"1": bad + [good], "2": [], "3": []})[1], [good])


class ReplayDrillTests(unittest.TestCase):
    def test_full_observations_and_physics_in_all_modes(self):
        for size in (1, 2, 3):
            sim = Simulation(123, size)
            row = scene(size)
            sim.reset_scene(row)
            self.assertEqual(sim._arena.ball.get_state().ang_vel.as_tuple(), (1, -2, 3))
            for i, car in enumerate(row["cars"]):
                frame = sim.frame(i)
                self.assertEqual(frame.time, 0)
                self.assertEqual(frame.scores, (0, 0))
                self.assertFalse(frame.touched or frame.kickoff)
                self.assertLess(dist(frame.ball, row["ball"]), .001)
                self.assertLess(dist(frame.velocity, row["ballVelocity"]), .001)
                self.assertEqual(frame.me.team, i % 2)
                self.assertLess(dist(frame.me.pos, car["p"]), .001)
                self.assertLess(dist(frame.me.vel, car["v"]), .001)
                self.assertEqual(frame.me.angular, tuple(car["omega"]))
                self.assertEqual(frame.me.boost, car["boost"])
                self.assertEqual(frame.me.grounded, i % 2 == 0)
                self.assertAlmostEqual(frame.me.pitch if i % 2 else frame.me.yaw, pi / 2)
                self.assertEqual(sim._cars[i].get_state().has_double_jumped, bool(i % 2))
            sim.step(*[Controls()] * (2 * size))
            self.assertAlmostEqual(sim.frame(0).time, 1 / 60)
            self.assertGreater(sim.frame(0).ball[0], row["ball"][0])
            self.assertLess(sim.frame(1).me.vel[2], 0)

    def test_wall_and_air_attitudes(self):
        sim = Simulation(4)
        row = scene()
        row["cars"][0].update(p=[0, 0, 18], v=[0, 0, 400])
        row["cars"][1].update(p=[0, 5103, 950], v=[0, 0, 30], q=[.707107, 0, 0, .707107])
        sim.reset_scene(row)
        self.assertFalse(sim.frame(0).me.grounded)
        self.assertTrue(sim.frame(1).me.grounded)
        self.assertAlmostEqual(sim.frame(1).me.roll, -pi / 2)

    def test_clean_resets_and_wrong_roster_rejection(self):
        sim = Simulation(42)
        sim.reset("kickoff")
        before = sim.frame(0)
        for invalid in (scene(2), scene() | {"ballSpin": [1, 2]}):
            with self.assertRaises(ValueError):
                sim.reset_scene(invalid)
            self.assertEqual(sim.frame(0), before)
        sim.reset_scene(scene() | {"ball": [0, 4850, 120], "ballVelocity": [0, 2000, 0]})
        self.assertTrue(any(sim.step(Controls(), Controls()) for _ in range(25)))
        self.assertEqual(sim.frame(0).scores, (1, 0))
        sim.reset_scene(scene())
        self.assertEqual(sim.frame(0).scores, (0, 0))
        self.assertEqual(sim.frame(0).time, 0)
        self.assertFalse(sim.frame(0).touched)
        sim.reset("kickoff")
        self.assertTrue(sim.frame(0).kickoff)
