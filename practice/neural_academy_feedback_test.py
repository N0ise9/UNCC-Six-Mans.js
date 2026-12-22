"""Safety checks for demonstration selection, credit and sparse practice."""
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import probe, starts
from academy_episode import episode
from academy_feedback import PracticeMemory
from academy_mechanics import Instruction, Mechanics, _edit, controls, learn
from academy_model import Driver
from academy_suite import ORDER, curriculum
from neural_features import INPUTS


def trial(**overrides):
    row = dict(success=True, seconds=1., error=.5, progress=1., efficiency=.85, stability=.95,
               proposals=1, states=np.ones((3, INPUTS), np.float32), actions=np.ones((3, 8), np.int64))
    row.update(overrides)
    return row


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.skill = curriculum("speed")
        self.stage = dict(level=7, practiceRadius=2.)
        self.miss = trial(success=False, progress=.25)

    def test_each_instructor_is_checked_against_the_current_joint_standard(self):
        for key in ORDER[2:]:
            with self.subTest(key=key):
                skill = curriculum(key)
                for bad in (self.miss, trial(error=2.01), trial(seconds=skill.deadline+.01),
                            trial(stability=.49), trial(efficiency=.49)):
                    *_, examples, steps, stats = PracticeMemory().examples(
                        skill, self.stage, [self.miss], [self.miss], [bad])
                    self.assertEqual((examples, steps, stats["passed"]), ([], 0, 0))

    def test_search_reuses_the_exact_start_and_stops_at_first_pass(self):
        args = ("speed", 2, 794, .6)
        guide = Instruction(7, 2., 3)
        with patch("academy_mechanics.episode", side_effect=[trial(error=3.), trial()]) as simulate:
            demo = guide.demonstrate(args)
        self.assertEqual(demo["proposals"], 2)
        self.assertEqual([c.args for c in simulate.call_args_list], [args, args])
        self.assertEqual([c.kwargs["variant"] for c in simulate.call_args_list], [0, 1])
        result, _, _, examples, steps, stats = PracticeMemory().examples(
            self.skill, self.stage, [self.miss], [self.miss], [demo])
        self.assertEqual(result["passed"], 0)
        self.assertEqual((stats["rescued"], stats["verified"], steps, len(examples)), (1, 1, 2, 1))
        with self.assertRaises(ValueError):
            episode(*args, lambda x: None, variant=1)

    def test_correction_only_teaches_the_first_changed_decision(self):
        better = trial(success=False, progress=.5)
        better["actions"][1, 0] = 2
        memory = PracticeMemory()
        *_, examples, steps, stats = memory.examples(
            self.skill, self.stage, [self.miss], [better], [self.miss])
        self.assertEqual((len(examples), steps, stats["verified"]), (1, 1, 0))
        self.assertEqual(len(memory.recent), 0)
        np.testing.assert_array_equal(examples[0][0]["actions"], [[2]+[-100]*7])
        better["states"][1, 0] = 3.
        *_, examples, steps, stats = memory.examples(
            self.skill, self.stage, [self.miss], [better], [self.miss])
        self.assertFalse(examples)
        self.assertEqual(steps, 0)

    def test_sparse_refinement_teaches_only_a_proven_change_and_never_grants_credit(self):
        better = trial(success=False, progress=.5)
        better["actions"][1, 2] = 0
        guide = Instruction(7, 2., 3, True)
        with patch("academy_mechanics.episode", side_effect=[self.miss]*3+[better]*4):
            demo = guide.demonstrate(("speed", 1, 555, .9))
        self.assertEqual(demo["proposals"], 7)
        memory = PracticeMemory()
        result, _, _, examples, steps, stats = memory.examples(
            self.skill, self.stage, [self.miss], [self.miss], [demo])
        self.assertEqual((result["passed"], stats["verified"], len(memory.recent), steps), (0, 0, 0, 1))
        np.testing.assert_array_equal(examples[0][0]["actions"], [[-100, -100, 0]+[-100]*5])

        class Independent(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Linear(1, 24, bias=False)

            def forward(self, x):
                return self.net(x[:, :1]).view(-1, 8, 3)
        model = Independent()
        start = model.net.weight.detach().clone()
        learn(model, torch.optim.SGD(model.parameters(), lr=.1), examples, 5, steps=steps)
        trained = (model.net.weight != start).view(8, 3).any(dim=1)
        self.assertEqual(torch.where(trained)[0].tolist(), [2])

    def test_one_input_edit_respects_team_roles_and_only_full_passes_can_be_rehearsed(self):
        for roles in (1, 2, 3):
            for attempt in range(4):
                row = trial(states=np.zeros((8*roles, INPUTS), np.float32),
                            actions=np.ones((8*roles, 8), np.int64))
                replay = _edit(row, Random(4), roles, attempt)
                changes = np.concatenate([replay(None) for i in range(8)]) != row["actions"]
                self.assertEqual(changes.sum(), 1)
        guide = Instruction(7, 2., 3, True)
        with patch("academy_mechanics.episode", side_effect=[self.miss]*3+[trial()]):
            demo = guide.demonstrate(("speed", 1, 555, .9))
        self.assertEqual(demo["proposals"], 4)
        memory = PracticeMemory()
        result, _, _, _, _, stats = memory.examples(self.skill, self.stage, [self.miss], [self.miss], [demo])
        self.assertEqual((result["passed"], stats["verified"], len(memory.recent)), (0, 1, 1))

    def test_retain_only_an_input_whose_removal_cost_progress(self):
        prior = trial(success=False, progress=.5)
        lost = trial(success=False, progress=.2)
        lost["actions"][1, 5] = 0
        guide = Instruction(7, 2., 3, True)
        with patch("academy_mechanics.episode", side_effect=[prior]*3+[lost]*4):
            demo = guide.demonstrate(("speed", 1, 555, .9))
        self.assertTrue(demo["preserved"])
        self.assertEqual(demo["progress"], .5)
        np.testing.assert_array_equal(demo["hint"][0]["actions"], [[-100]*5+[1, -100, -100]])
        with patch("academy_mechanics.episode", side_effect=[trial(success=False, progress=.2)]*3+[lost]*4):
            self.assertNotIn("hint", guide.demonstrate(("speed", 1, 555, .9)))

    def test_one_practice_perturbation_and_no_changes_in_assessments(self):
        def model(x):
            return torch.zeros((len(x), 8, 3))
        observations = np.zeros((3, INPUTS), np.float32)
        observations[:, 35] = 1.
        policy = controls(model, Random(314), 30)
        frozen = controls(model)
        actions = np.stack([policy(observations) for _ in range(30)])
        self.assertEqual(np.sum(actions != frozen(observations)), 1)
        self.assertFalse(actions[:, :, 2:5].any())

    def test_rehearsal_is_bounded_and_discards_stale_tolerances(self):
        memory = PracticeMemory()
        for _ in range(32):
            *_, stats = memory.examples(self.skill, dict(self.stage, practiceRadius=4.),
                                        [self.miss]*3, [self.miss]*3, [trial(error=3.)]*3)
        self.assertEqual(len(memory.recent), 48)
        self.assertEqual((stats["window"], stats["verified"]), (30, 90))
        *_, examples, steps, stats = memory.examples(self.skill, self.stage, [self.miss], [self.miss], [trial()])
        self.assertEqual((len(memory.recent), len(examples)), (1, 1))
        self.assertEqual(examples[0][0]["error"], .5)
        self.assertEqual(memory.examples(self.skill, self.stage, [self.miss], [self.miss], [self.miss])[-2], 0)

    def test_a_stronger_learner_can_supply_the_example(self):
        student = trial(error=.1)
        result, _, _, examples, _, _ = PracticeMemory().examples(
            self.skill, self.stage, [self.miss], [student], [trial(error=1.9)])
        self.assertIs(examples[0][0], student)
        self.assertEqual(result["passed"], 0)

    def test_stalls_and_sparse_teaching_increase_the_search_budget(self):
        report = dict(bestGeneration=1, current=dict(qualified=False))
        self.assertEqual(Instruction.for_update(self.stage, 3, report)[0].candidates, 2)
        self.assertEqual(Instruction.for_update(self.stage, 32, report), (Instruction(7, 2., 3), True))
        report["guidance"] = dict(starts=24, passed=8)
        self.assertEqual(Instruction.for_update(self.stage, 3, report), (Instruction(7, 2., 3), False))
        report["guidance"].update(passed=1, verified=3)
        self.assertTrue(Instruction.for_update(self.stage, 3, report)[0].refine)
        report["guidance"]["verified"] = 4
        self.assertFalse(Instruction.for_update(self.stage, 3, report)[0].refine)

    def test_no_update_preserves_a_failed_exam_and_clears_no_level(self):
        with TemporaryDirectory() as folder:
            trainer = Mechanics(Path(folder), 79, Driver(precision=True), 213, workers=1)
            trainer.begin("speed")
            trainer.report.update(exams=[dict(qualified=False)], current=dict(qualified=False))
            with patch.object(trainer, "simulate", return_value=[(self.miss,)*3]*24), \
                    patch.object(trainer, "record"):
                trainer.update()
            self.assertEqual(trainer.report["steps"], 0)
            self.assertEqual(trainer.report["exams"], [dict(qualified=False)])
            self.assertEqual(trainer.stage["successes"], 0)

    def test_independent_audit_covers_legal_sizes_and_groups(self):
        ids = set()
        for key in ORDER[2:]:
            for level in range(1, 8):
                cases = list(starts(key, level, 73, 9))
                self.assertEqual({group for group, _ in cases}, {0, 1, 2})
                self.assertEqual({args[1] for _, args in cases}, {2, 3} if key == "joint_pass" else {1, 2, 3})
                for _, args in cases:
                    self.assertGreater(args[2], 1 << 224)
                    self.assertNotIn(args[2], ids)
                    ids.add(args[2])
        self.assertEqual(len(ids), 82*7*9)
        report = probe("speed", 1, 73, 9)
        self.assertGreater(report["passed"], 0)
        self.assertNotIn("states", report)
