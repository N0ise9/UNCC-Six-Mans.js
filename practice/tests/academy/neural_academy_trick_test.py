"""The two wall skills need a real controlled release or second contact."""
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import _start, episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction
from academy_suite import curriculum
from academy_trick import TRICKS, _turtle
from arena import Controls
from tests.academy.neural_academy_approach_test import untrained
from neural_freestyle import demonstration, reset
from simulation import Simulation


class TrickTests(TestCase):
    def test_continuous_roof_scrape_does_not_predict_a_second_touch(self):
        # This approach appeared aligned within 0.01 uu when two adjacent
        # samples from a single roof scrape were counted as two contacts.
        case = list(starts("turtle", 4, 2027010811, 54))[7][1]
        frame = _start(*case)[0].neural_frame(0)
        line = (3803.566235671925, .7361399629904339, .019063745505334295,
                .23838814493120475, -.5252998697881908, -.8859962104568911, 7, -1., 1.)
        self.assertIsNone(_turtle(frame, line)[0])

    def test_turtle_bank_transfers_crossing_passes_and_requires_pitch_release(self):
        key = "turtle"
        skill = curriculum(key)
        final = dict(level=7, practiceRadius=2.)
        guide = Instruction(7, 2., 3)
        learner = untrained()
        demos = [guide.demonstrate(case) for _, case in starts(key, 7, 2027010810, 36)]
        learner.trick_aim.fit(key, demos, skill, final)
        entries = ((1, 21), (1, 44), (4, 7), (4, 27), (7, 10), (7, 35))
        cases = [list(starts(key, level, 2027010811, 54))[i][1] for level, i in entries]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Teacher in assessment")), \
             patch("academy_trick.demonstrate", side_effect=AssertionError("Teacher in assessment")):
            trials = episodes_batch(cases, Decisions(learner, cases), diagnose=True)
        for case, row in zip(cases, trials, strict=True):
            with self.subTest(seed=case[2]):
                self.assertTrue(row["success"])
                self.assertLessEqual(row["error"], 2.)
                actions = row["actions"].copy()
                # Replay the whole maneuver with pitch held nose-down.
                actions[:, 2] = 0.
                stream = iter(actions)
                idle = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
                self.assertFalse(episode(*case, act=lambda _: next(stream, idle)[None])["success"])

    def test_stall_axes_are_consistent_for_the_same_bank_and_mirror_with_tilt(self):
        sim = Simulation(42, 1)
        directions = set()
        for seed in range(8):
            sim.fresh_cars()
            reset(sim, 1, 0, "stall", Random(seed), .95, academy=True)
            frame = sim.neural_frame(0)
            commands = [demonstration("stall", frame, Random(i))[0] for i in range(6)]
            first = commands[0]
            self.assertTrue(all(command == first for command in commands))
            self.assertTrue(first.jump)
            self.assertEqual(first.yaw * first.roll, -1)
            self.assertLess(first.roll * frame.me.roll, 0)
            directions.add(first.roll)
        self.assertEqual(directions, {-1, 1})

    def test_only_academy_wall_launch_warms_the_pitch_before_the_clock(self):
        for skill, academy in (("lix_jump", False), ("turtle", True)):
            sim = Simulation(7, 1)
            reset(sim, 1, 0, skill, Random(12), .6, academy=academy)
            self.assertEqual(sim._arena.tick_count, 0)
        sim = Simulation(7, 1)
        trajectories = []
        for i in range(2):
            if i:
                sim.fresh_cars()
            reset(sim, 1, 0, "lix_jump", Random(12), .6, academy=True)
            frame = sim.neural_frame(0)
            self.assertEqual(frame.time, 0.)
            self.assertFalse(any(frame.scores))
            self.assertFalse(frame.touched)
            sim.step_neural(Controls(jump=True, pitch=1.), Controls())
            after = sim.neural_frame(0)
            self.assertAlmostEqual(after.time, 1./15)
            trajectories.append((*after.me.pos, *after.me.vel))
        np.testing.assert_allclose(*trajectories, atol=.001)

    def test_no_passive_ramp_success(self):
        for key in TRICKS:
            for _, case in starts(key, 7, 21124, 9):
                held = lambda rows: np.tile([2, 1, 0, 1, 1, 0, 1, 0], (len(rows), 1))
                self.assertFalse(episode(*case, held)["success"])

    def test_verified_tricks_transfer_to_new_scenarios(self):
        for key in TRICKS:
            with self.subTest(skill=key):
                player = untrained()
                skill = curriculum(key)
                stage = dict(level=1, practiceRadius=skill.levels[0].radius)
                guide = Instruction(1, stage["practiceRadius"], 1)
                demos = [guide.demonstrate(a) for _, a in starts(key, 1, 22419, 36)]
                valid = next(r for r in demos if r["success"] and r["error"] < 2.)
                if key == "lix_jump":
                    self.assertEqual(valid["actions"][:, 5].sum(), 2)
                else:
                    self.assertEqual(valid["actions"][:, 5].sum(), 0)
                    self.assertGreater(valid["actions"][:, 6].sum(), 3)
                bank = player.trick_aim
                bank.fit(key, [dict(valid, success=False), dict(valid, proposals=2)]*15, skill, stage)
                self.assertEqual(int(bank.examples.sum()), 0)
                bank.fit(key, demos, skill, stage)
                self.assertGreaterEqual(int(bank.examples.sum()), 24)
                args = [a for _, a in starts(key, 1, 44458, 9)]
                with patch("academy_episode._Proposal", side_effect=AssertionError("Teacher in exam")), \
                        patch("academy_trick.demonstrate", side_effect=AssertionError("Used teacher")):
                    rows = episodes_batch(args, Decisions(player, args))
                self.assertGreaterEqual(measures(skill, stage, rows)[0]["passed"], 4)
