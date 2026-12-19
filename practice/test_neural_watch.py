"""Spectator playback stays independent of RLBot and the training process."""
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

import neural_watch as watch
from arena import Controls
from neural_features import VERSION
from neural_live import SHAPES, driver_path


class WatchTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def export(self, name, generation, throttle=2, **extra):
        data = {k: np.zeros(shape, np.float32) for k, shape in SHAPES.items() if shape}
        for axis, choice in enumerate((throttle, 1, 1, 1, 1, 0, 0, 0)):
            data["actor.bias"][axis * 3 + choice] = 1
        np.savez(driver_path(self.folder / name), **data, version=np.int64(VERSION),
                 generation=np.int64(generation), **extra)

    def run_drill(self, skill, size):
        return watch.attempt(skill, size, folder=self.folder, seed=44, level=0.)

    def test_all_registered_starts_use_the_requested_roster(self):
        self.assertEqual(len(set(watch.SKILLS)), 83)
        for name in watch.SKILLS:
            for size in (1, 2, 3):
                if name == "joint_pass" and size == 1:
                    continue
                with self.subTest(name=name, size=size):
                    frame = watch.setup(name, size, seed=3687, folder=self.folder)
                    self.assertEqual(frame["t"], 0)
                    self.assertEqual(len(frame["cars"]), 2 * size)
                    for body in (frame["ball"], *frame["cars"]):
                        for key in ("p", "v", "w", "r"):
                            self.assertEqual(len(body[key]), 3)
                    json.dumps(frame, allow_nan=False)

    def test_watch_follows_the_selected_modes_training_level_and_stage(self):
        self.export("approved.npz", 5)
        status = {"drills": [
            {"name": "direction", "level": .12, "byMode": [{"size": 1, "level": .03}, {"size": 2, "level": .74}]},
            {"name": "shuffle", "byMode": [{"size": 2, "level": .8, "stage": 1}]},
        ], "skills": [{"name": "aerial", "attempts": 92, "successes": 79}],
            "quality": {"joint": [{"size": 2, "level": .49}],
                        "curriculum": [{"size": 2, "focus": [{"name": "aerial", "recent": .4}]}]}}
        path = self.folder / "status.json"
        path.write_text(json.dumps(status))
        clip = watch.attempt("direction", 2, seed=44, folder=self.folder)
        level = watch.neural_drills.draw_level("direction", {"direction_2": .74}, 2, Random("level:44"))
        self.assertEqual(clip["level"], round(level, 4))
        self.assertEqual(watch._training_level("shuffle", 2, self.folder, Random(44))[0], .04)
        self.assertEqual(watch._training_level("joint_pass", 2, self.folder, Random(44))[0],
                         watch.neural_joint.difficulty(2, {"joint_2": .49}, Random(44)))
        rng = Random(44)
        self.assertGreater(rng.random(), .25)
        self.assertEqual(watch._training_level("aerial", 2, self.folder, Random(44))[0],
                         round(.6 + rng.uniform(0., .25), 4))
        self.assertEqual(json.loads(path.read_text()), status)
        path.unlink()
        self.assertEqual(watch.setup("direction", 2, seed=44, level=clip["level"], folder=self.folder),
                         clip["frames"][0])

    def test_missing_or_invalid_status_keeps_an_easy_seeded_start(self):
        for raw in (None, "{", "[]", '{"drills":[{"name":"direction","byMode":[{"size":2,"level":NaN}]}]}'):
            if raw:
                (self.folder / "status.json").write_text(raw)
            for skill in ("direction", "joint_pass", "aerial"):
                self.assertEqual(watch._training_level(skill, 2, self.folder, Random(0)),
                                 (Random(0).uniform(0., .2), {}))

    def test_preview_adds_seeded_training_variation_without_changing_fixed_fixtures(self):
        for skill in ("ground", "wall_shot", "joint_pass"):
            with self.subTest(skill=skill):
                def fixture():
                    start = watch._prepare(skill, 3, 61, .4, {}, watch.Simulation(61, 3))
                    return watch._snapshot(start[0])

                original = fixture()
                preview = watch.setup(skill, 3, seed=61, level=.4, folder=self.folder)
                self.assertEqual(original["ball"], preview["ball"])
                self.assertNotEqual(original["cars"], preview["cars"])
                self.assertEqual(original, fixture())
                self.assertEqual(preview, watch.setup(skill, 3, seed=61, level=.4, folder=self.folder))

    def test_same_start_changes_motion_but_unsteered_ground_shots_do_not_pass(self):
        self.export("exhibition.npz", 17)
        self.export("approved-1.npz", 8, throttle=0, size=np.int64(1))
        preview = self.run_drill("ground", 1)
        (self.folder / "exhibition.disabled").touch()
        approved = self.run_drill("ground", 1)
        self.assertEqual(preview["frames"][0], approved["frames"][0])
        self.assertEqual(preview["frames"][0], watch.setup("ground", 1, seed=44, level=0.))
        self.assertEqual((preview["preview"], preview["generation"], preview["success"]), (True, 17, False))
        self.assertEqual((approved["preview"], approved["generation"], approved["success"]), (False, 8, False))
        for clip, throttle in ((preview, 1.), (approved, -1.)):
            self.assertEqual([a["t"] for a in clip["inputs"]], [f["t"] for f in clip["frames"][:-1:4]])
            self.assertTrue(all(a["throttle"] == throttle and not a["steer"] for a in clip["inputs"]))
        self.assertGreater(preview["frames"][4]["cars"][0]["v"][1], approved["frames"][4]["cars"][0]["v"][1])

    def test_advanced_and_joint_drills_end_at_training_decisions_without_writes(self):
        self.export("approved.npz", 15)
        (self.folder / "exhibition.npz").write_bytes(b"broken")
        files = {p: p.read_bytes() for p in self.folder.iterdir()}
        for skill, size in (("direction", 2), ("joint_pass", 3)):
            clip = self.run_drill(skill, size)
            self.assertFalse(clip["success"], "A constant throttle controller cannot demonstrate this mechanic")
            self.assertFalse(clip["preview"])
            self.assertEqual(clip["duration"], clip["frames"][-1]["t"])
            self.assertLessEqual(clip["duration"], 8. if skill == "joint_pass" else 6.)
            self.assertGreater(clip["duration"], 0.)
            for tick, frame in enumerate(clip["frames"]):
                self.assertEqual(frame["t"], tick / 60)
            self.assertEqual(json.loads(json.dumps(clip, allow_nan=False)), clip)
        self.assertEqual({p: p.read_bytes() for p in self.folder.iterdir()}, files)

    def test_recording_uses_the_same_physics_and_contact_intervals_as_training(self):
        watched, trained = (watch._start("ground", 1, 44, 0.)[0] for _ in range(2))
        frames = []
        for tick in range(15):
            actions = [Controls(throttle=1., steer=-1. if tick < 3 else 0.), Controls()]
            self.assertEqual(watch._advance(watched, actions, frames), trained.step_neural(*actions))
            for seat in (0, 1):
                self.assertEqual(watched.neural_frame(seat), trained.neural_frame(seat))
        self.assertEqual(sum(f["cars"][0]["touched"] for f in frames), 1)

    def test_invalid_request_or_missing_export_never_drives(self):
        for name, size in (("missing", 1), ("joint_pass", 1), ("ground", 0), ("wall", 4), ("ground", True)):
            with self.assertRaises(ValueError):
                self.run_drill(name, size)
        with self.assertRaises(RuntimeError):
            self.run_drill("wall", 2)
        self.assertFalse(list(self.folder.iterdir()))
        self.export("approved-2.npz", 1, size=np.int64(3))
        with self.assertRaises(RuntimeError):
            self.run_drill("wall", 2)
