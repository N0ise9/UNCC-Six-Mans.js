"""A practice objective belongs to the acting car and has its own success criteria."""
from collections import Counter
from dataclasses import replace
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Controls
from neural_examples import Examples
from neural_features import History, OBJECTIVES, V4_WIDTH, V5_WIDTH, WIDTH
from neural_play import Arena
from neural_train import mechanics_revision
from neural_watch import SKILLS, Driver
from simulation import Simulation


TEACHER = dict(live={}, prior={}, replays={}, timing={})


class ObjectiveTests(TestCase):
    def test_same_field_distinct_instruction_and_no_outcome_leak(self):
        sim = Simulation(31, 1)
        sim.reset("midfield")
        frame = sim.neural_frame(0)
        ordinary = History().observe(frame)
        np.testing.assert_array_equal(ordinary[V4_WIDTH:V5_WIDTH], 0.)
        goals = set()
        for name in (*SKILLS, "receive_pass", "support_pass"):
            row = History(name).observe(frame)
            np.testing.assert_array_equal(row[:V4_WIDTH], ordinary[:V4_WIDTH])
            np.testing.assert_array_equal(row[V5_WIDTH:], ordinary[V5_WIDTH:])
            self.assertEqual(tuple(np.flatnonzero(row[V4_WIDTH:V5_WIDTH]) + V4_WIDTH), OBJECTIVES[name])
            goals.add(row[V4_WIDTH:V5_WIDTH].tobytes())
        self.assertEqual(len(goals), len(SKILLS) + 2)

    def test_watch_and_trainer_receive_the_same_objective_across_decisions(self):
        arena = Arena(1, Random(891), "mechanics")
        with patch.object(arena.schedule, "next", return_value="air_dribble"):
            arena.reset(TEACHER, [], [], {})
        watcher = Driver({}, "air_dribble")
        with patch("neural_live.logits", return_value=np.zeros((8, 3))) as predict:
            for _ in range(2):
                action = watcher.step(arena.frame)
                actual = predict.call_args.args[1]
                np.testing.assert_array_equal(actual, arena.observation())
                self.assertEqual(np.count_nonzero(actual[V4_WIDTH:V5_WIDTH]), 2)
                arena.act(action)

    def test_joint_roles_and_ordinary_match(self):
        arena = Arena(3, Random(22), "situations")
        with patch.object(arena.rng, "random", return_value=.75):
            arena.reset(TEACHER, [], [], {})
        for learner in arena.learners:
            role = ("joint_pass" if learner.slot == arena.joint.slot else
                    "receive_pass" if learner.slot == arena.joint.outlet else "support_pass")
            self.assertEqual(learner.history.objective, OBJECTIVES[role])
        arena = Arena(2, Random(44), "matches")
        arena.reset(TEACHER, [], [], {})
        for learner in arena.learners:
            self.assertFalse(learner.history.objective)

    def test_instruction_transfers_to_unprompted_examples_in_both_slices(self):
        demos = Examples(2026)
        self.assertTrue(any(demos.specialist("wave_dash") for _ in range(20)))
        x, _ = demos.sample(60)
        for n in (0, WIDTH):
            section = x[:, n + V4_WIDTH:n + V5_WIDTH]
            np.testing.assert_array_equal(section[1::4], 0.)
            self.assertTrue((section[::4].sum(1) == 2).all())

    def test_unrelated_goal_cannot_outweigh_failed_technique(self):
        arena = Arena(1, Random(23), "fundamentals")
        with patch.object(arena.schedule, "next", return_value="boost"):
            arena.reset(TEACHER, [], [], {})
        goal = (1, 0) if arena.team == 0 else (0, 1)
        end = replace(arena.frame, scores=goal)
        with patch.object(arena.sim, "step_neural", return_value=True), \
                patch.object(arena.sim, "frame", return_value=end), \
                patch.object(arena.drill, "step", return_value=(0., False)):
            reward, done, teacher = arena.act(Controls())
        self.assertTrue(done)
        self.assertAlmostEqual(reward, -.12)  # Same failed attempt cost even if the team scored.
        self.assertFalse(arena.succeeded)
        self.assertEqual(teacher, [-1] * 8)

    def test_prior_drill_stats_survive_without_teaching_prior_shortcuts(self):
        counts = Counter(generation=300, steps=10001, replay_frames=792, ground=3, ground_won=2,
                         practice_1_ground_anchor=987, drill_boost_3_won=55, level_boost_3=8200,
                         joint_2_completed=210, verified_stall=12, verified=123)
        original = counts.copy()
        mechanics_revision(counts)
        self.assertEqual(counts["mechanics_start"], 301)
        for key in ("generation", "steps", "replay_frames", "verified"):
            self.assertEqual(counts[key], original[key])
        for key in ("ground", "ground_won", "practice_1_ground_anchor", "drill_boost_3_won",
                    "level_boost_3", "joint_2_completed", "verified_stall"):
            self.assertNotIn(key, counts)
            self.assertEqual(counts["legacy7_" + key], original[key])
        counts["ground"] += 12
        mechanics_revision(counts)
        self.assertEqual(counts["ground"], 12)
