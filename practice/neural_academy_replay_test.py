"""Practice-only Academy clips. Never access the live training folder."""
from dataclasses import astuple, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import academy_mechanics as training
from academy_audit import starts
from academy_episode import episode, episodes_batch
from academy_model import Driver
from academy_replay import Recording, failures, frames
from academy_suite import curriculum
from simulation import Simulation


class ReplayTests(unittest.TestCase):
    def test_pinch_replay_measures_ball_velocity_after_contact(self):
        for key in training.PINCHES:
            with self.subTest(key=key):
                group, args = next(iter(starts(key, 1, 906842, 9)))
                reference = training.Instruction(1, 30., 3).demonstrate(args)
                inputs = iter(reference["actions"])
                rec = Recording(args[1], pinch=key)
                velocities = []
                goals = []
                add = rec.add

                def sample(poses, command):
                    velocities.append(poses[0].velocity)
                    goals.append(bool(poses[0].scores[poses[0].me.team]))
                    add(poses, command)

                with patch.object(rec, "add", side_effect=sample):
                    row, = episodes_batch([args], lambda *_: [next(inputs)], recordings={0: rec})
                guide = training.Instruction(1, 30., 1, capture=(args[2] >> training.CASE_BITS, 0))
                training._clips([(group, args)], [row], {0: rec}, guide)
                clip = row["_replay"][1]
                poses = frames(clip["frames"])
                hit = next(i for i, pose in enumerate(poses) if pose[1][8])
                speeds = clip["pinch"]["speeds"]
                self.assertEqual(len(speeds), len(poses))
                if key == "kuxir":
                    self.assertTrue(clip["pinch"]["horizontal"])
                    self.assertTrue(any(v[2] for v in velocities))
                    self.assertTrue(goals[-1])
                    self.assertFalse(any(goals[:-1]))
                    self.assertEqual(clip["pinch"]["scored"], goals[-1])
                    velocities = [v[:2] for v in velocities]
                else:
                    self.assertNotIn("scored", clip["pinch"])
                np.testing.assert_allclose(speeds, np.linalg.norm(velocities, axis=1))
                self.assertGreater(speeds[hit], poses[hit][1][6])
                self.assertEqual(clip["pinch"]["seconds"], (len(poses)-1)/15 if key != "kuxir" else row["seconds"])

    def test_ground_rush_does_not_invent_carry_or_keeper_clearance(self):
        recording = Recording(2)
        args = ("air_bump", 2, 77913, .5)
        result, = episodes_batch([args], lambda *_: [[2., 1., 1., 1., 1., 0., 1., 0.]],
                                 recordings={0: recording})
        self.assertFalse(result["success"])
        self.assertEqual(recording.air_bump["touches"], [])
        self.assertNotIn("bump", recording.air_bump)
        self.assertEqual(recording.air_bump["seconds"], result["seconds"])
        self.assertEqual(len(recording.finished()), len(result["actions"])+1)

    def test_air_bump_replay_marks_verified_carry_and_keeper_only(self):
        group, args = next(iter(starts("air_bump", 1, 906841, 9)))
        inputs = iter(episode(*args)["actions"])
        rec = Recording(args[1])
        trial, = episodes_batch([args], lambda *_: [next(inputs)], recordings={0: rec})
        self.assertTrue(trial["success"])
        guide = training.Instruction(1, 50., 1, capture=(args[2] >> training.CASE_BITS, 0))
        training._clips([(group, args)], [trial], {0: rec}, guide)
        clip = trial["_replay"][1]
        events, poses = clip["airBump"], frames(clip["frames"])
        self.assertTrue(events["scored"])
        self.assertEqual(events["seconds"], trial["seconds"])
        self.assertGreaterEqual(len(events["touches"]), 2)
        self.assertTrue(all(poses[i][1][8] for i in events["touches"]))
        self.assertLess(events["touches"][-1], events["release"])
        self.assertLess(events["release"], events["bump"])
        self.assertLess(events["bump"], len(poses)-1)
        self.assertGreater(poses[-1][0][1], 5120)
        self.assertNotIn("shot", clip)

    def test_original_steps_include_terminal_contact_without_affecting_history(self):
        args = ("car_control", 2, 42, 0.)
        reference = episode(*args)
        inputs = iter(reference["actions"])
        recording = Recording(2)
        commands = []
        step = Simulation.step_neural

        def inspect(sim, *controls):
            commands.append(astuple(controls[0]))
            return step(sim, *controls)

        with patch.object(Simulation, "step_neural", inspect):
            actual, = episodes_batch([args], lambda *_: [next(inputs)], recordings={0: recording})
        for key in reference:
            np.testing.assert_array_equal(actual[key], reference[key])
        poses = frames(recording.finished())
        self.assertEqual(len(poses), len(reference["actions"]) + 1)
        self.assertTrue(all(len(pose) == 6 for pose in poses))
        self.assertEqual(poses[0][-1], [0]*8)
        self.assertEqual(poses[-1][1][8], 1)
        np.testing.assert_allclose([pose[-1] for pose in poses[1:]], commands, atol=.000051)

    def test_only_new_original_practice_is_recorded(self):
        actor = training.Player(Driver(precision=True)).eval()
        fresh = list(training.cases("car_control", 66, 3, 1, None))
        retired = list(training.cases("car_control", 77, 3, 1, 1))[:1]
        guide = training.Instruction(1, 50., 1)
        expected = training._simulate(actor, retired + fresh, guide)
        created = []

        def record(size, **kwargs):
            created.append(Recording(size, **kwargs))
            return created[-1]

        with patch("academy_replay.Recording", side_effect=record):
            rows = training._simulate(actor, retired + fresh, replace(guide, capture=(66, 1)))
            exam = training._simulate(actor, fresh, False)
        self.assertEqual(len(created), 3)
        self.assertEqual([c.count for c in created], [len(row[0]["actions"])+1 for row in rows[1:]])
        self.assertFalse(any("_replay" in row or "states" in row for row in exam))
        self.assertNotIn("_replay", rows[0][0])
        selected = []
        for attempts, originals in zip(rows, expected, strict=True):
            if "_replay" in attempts[0]:
                _, clip = attempts[0].pop("_replay")
                selected.append(clip["passed"])
            for actual, original in zip(attempts, originals, strict=True):
                self.assertEqual(actual.keys(), original.keys())
                for key in original:
                    np.testing.assert_array_equal(actual[key], original[key])
        self.assertTrue(selected)
        self.assertEqual(len(selected), len(set(selected)))

    def test_unrounded_grading_and_incomplete_or_nonfinite_recordings(self):
        skill = curriculum("ground")
        stage = dict(level=7, practiceRadius=2.000005)
        row = dict(success=True, error=2.000005, seconds=5., efficiency=.5, stability=.5, progress=1.)
        for trial, failed in ((row, []), (dict(row, error=2.000006), ["precision"]),
                              (dict(row, seconds=5.01, efficiency=.49, stability=.49),
                               ["speed", "efficiency", "stability"]),
                              (dict(row, success=False), ["completion"])):
            self.assertEqual(failures(skill, stage, trial), failed)
            self.assertEqual(training.measures(skill, stage, [trial])[0]["passed"], int(not failed))
        recording = Recording(3)
        recording.data.fill(0)
        for count in (0, 1, 137):
            recording.count = count
            self.assertIsNone(recording.finished())
        recording.count = 136
        self.assertEqual(len(frames(recording.finished())), 136)
        recording.data[-1, 2] = np.nan
        self.assertIsNone(recording.finished())

    def test_one_clip_per_outcome_status_only_for_same_skill_and_level(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        trainer = training.Mechanics(folder, 6, Driver(precision=True), 9, workers=1)
        trainer.begin("ground")
        trainer.report.update(current=dict(qualified=False), developmentGeneration=9)
        radius = trainer.stage["practiceRadius"]

        def simulate(actor, starts, *, practice):
            batch = list(starts)
            row = dict(success=False, progress=.1, error=1.12345678, seconds=1., efficiency=.7, stability=.8,
                       states=np.zeros((1, training.INPUTS)), actions=np.ones((1, 8)), proposals=1)
            first = [dict(row, success=i == 0 and trainer.generation == 9) for i in range(len(batch))]
            recordings = {i: Recording(args[1]) for i, (_, args) in enumerate(batch)}
            for recording in recordings.values():
                recording.data.fill(0)
                recording.count = 2
            training._clips(batch, first, recordings, practice)
            return [(trial, row, row) for trial in first]

        def status():
            return json.loads((folder / "status.json").read_bytes())["replays"]

        with patch.object(trainer, "simulate", side_effect=simulate), patch.object(training, "learn", return_value=0):
            trainer.update()
            samples = status()
            self.assertEqual(len(samples), 2)
            self.assertEqual({s["passed"] for s in samples}, {False, True})
            for clip in samples:
                self.assertEqual(set(clip), {"level", "skill", "size", "group", "generation", "passed", "success",
                                             "failed", "error", "radius", "frames"})
                self.assertEqual((clip["level"], clip["skill"], clip["generation"]), (1, "ground", 9))
                self.assertEqual((clip["error"], clip["radius"]), (1.12345678, radius))
                self.assertEqual(len(clip["frames"][0]), 2*clip["size"]+2)
                self.assertEqual(clip["passed"], not clip["failed"])
            trainer.update()
        self.assertEqual({c["passed"]: c["generation"] for c in status()}, {True: 9, False: 10})
        self.assertTrue(trainer.memory.recent)
        self.assertFalse(any("_replay" in row for row, _ in trainer.memory.recent))
        self.assertNotIn("replays", trainer.report)
        self.assertNotIn("replays", torch.load(trainer.path, weights_only=True)["report"])
        trainer.stage["level"] = 2
        trainer.publish("learning")
        self.assertEqual(status(), [])
        trainer.begin("speed")
        trainer.publish("learning")
        self.assertEqual(status(), [])
