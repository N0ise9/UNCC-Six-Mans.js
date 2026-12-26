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
from academy_feedback import PracticeMemory, improvement, measures, speed_dodges
from academy_mechanics import (LEARNING_RATE, Instruction, Mechanics, _aim_edits, _edit, _review_demo,
                               _review_starts, controls, learn, practice_rate)
from academy_model import Driver
from academy_rewards import CAPS, STOP_CAPS, Rewards, learning_values, training_focus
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
        for key in ORDER[1:]:
            with self.subTest(key=key):
                skill = curriculum(key)
                for bad in (self.miss, trial(error=2.01), trial(seconds=skill.deadline+.01),
                            trial(stability=.49), trial(efficiency=.49)):
                    *_, examples, steps, stats = PracticeMemory().examples(
                        skill, self.stage, [self.miss], [self.miss], [bad])
                    self.assertEqual((examples, steps, stats["passed"]), ([], 0, 0))

    def test_speed_rehearses_dodge_timing_only_on_verified_sequences(self):
        args = ("speed", 1, 22, .13)
        guide = Instruction(7, 2., 2)
        demo = guide.demonstrate(args)
        self.assertEqual(demo["proposals"], 1)
        self.assertEqual(demo["actions"][:, 5].sum(), 2)
        original = demo["actions"].copy()
        result, _, _, examples, _, stats = PracticeMemory().examples(
            self.skill, self.stage, [self.miss], [self.miss], [demo])
        self.assertEqual((result["passed"], stats["verified"]), (0, 1))
        [(example, weight)] = speed_dodges(examples)
        np.testing.assert_array_equal(example["actions"][:, 5], [0, 0, 1, 0, 1, 0, 0])
        np.testing.assert_array_equal(example["actions"][2:5, 2], [1, 1, 0])
        self.assertTrue(np.all(example["actions"][:, [0, 1, 3, 4, 6, 7]] == -100))
        self.assertAlmostEqual(weight, examples[0][1]*.35)
        np.testing.assert_array_equal(demo["actions"], original)
        self.assertEqual(list(speed_dodges([(self.miss, 1.), (trial(), 1.), (example, 1.)])), [])
        *_, rejected, _, _ = PracticeMemory().examples(
            self.skill, self.stage, [self.miss], [self.miss], [dict(demo, error=2.01)])
        self.assertFalse(list(speed_dodges(rejected)))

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

    def test_race_rehearsal_is_short_lived_and_teaches_only_the_verified_boost_input(self):
        memory = PracticeMemory()
        skill = curriculum("car_control")
        first = trial(success=False, progress=.4)
        first["actions"][1, 6] = 0
        repair = trial(earlierBoost=True)
        repair["actions"][2, 1] = 2  # later steering isn't a matched decision
        *_, examples, steps, stats = memory.examples(skill, self.stage, [first], [first], [repair])
        self.assertEqual((len(memory.races), len(examples), stats["verified"], steps), (1, 2, 1, 2))
        hint, weight = examples[-1]
        np.testing.assert_array_equal(hint["actions"], [[-100]*6+[1,-100]])
        self.assertTrue(0 < weight <= .0125)
        *_, examples, steps, _ = memory.examples(skill, self.stage, [first], [first], [first])
        self.assertEqual((examples, steps), ([], 0))
        for _ in range(15):
            memory.examples(skill, self.stage, [trial()], [trial()], [first])
        self.assertFalse(memory.races)

    def test_unverified_or_unmatched_boost_is_never_rehearsed(self):
        skill = curriculum("car_control")
        first = trial(success=False, progress=.4)
        first["actions"][1, 6] = 0
        for case in ("late", "different state", "two changes", "ordinary demo"):
            memory = PracticeMemory()
            demo = trial(earlierBoost=case != "ordinary demo")
            if case == "late":
                demo["seconds"] = skill.deadline+.01
            if case == "different state":
                demo["states"][1, 0] = 0
            if case == "two changes":
                demo["actions"][1, 1] = 2
            memory.examples(skill, self.stage, [first], [first], [demo])
            self.assertFalse(memory.races, case)

    def test_aim_search_uses_measured_misses_and_only_changes_one_sender_input(self):
        # A simulated optimum between discrete actions, with two other
        # players whose controls must stay fixed across the comparison.
        row = trial(states=np.zeros((36, INPUTS), np.float32), actions=np.ones((36, 8), np.float32),
                    error=12.)
        row["states"][:, 35] = 1.
        row["states"][27, 8] = 1.
        row["states"][-3, 10] = .3
        edits = _aim_edits(row, 3)
        act = next(edits)
        for attempt in range(3):
            inputs = np.concatenate([act(None) for _ in range(12)])
            np.testing.assert_array_equal(np.argwhere(inputs != row["actions"]), [[9, 1]])
            error = 100.*abs(inputs[9, 1]-1.12)
            if attempt < 2:
                act = edits.send(dict(success=True, error=error))
            else:
                self.assertLess(error, .001)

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

    def test_all_five_categories_have_a_floor_and_focus_tracks_only_original_attempts(self):
        for controlled, caps in ((False, CAPS), (True, STOP_CAPS)):
            for weak in caps:
                scores = Rewards(1., {k: np.full(3, cap * (.2 if k == weak else 1.))
                                      for k, cap in caps.items()})
                focus = training_focus(scores, controlled=controlled)
                self.assertEqual(max(focus, key=focus.get), weak)
                self.assertAlmostEqual(sum(focus.values()), 1.)
                self.assertGreaterEqual(min(focus.values()), .1)
                self.assertLessEqual(max(focus.values()), .6)
                perfect = Rewards(1., {k: np.full(3, v) for k, v in caps.items()})
                eased = training_focus(perfect, focus, controlled=controlled)
                self.assertLess(eased[weak], focus[weak])
                self.assertGreater(eased[weak], .2)
                self.assertTrue((learning_values(perfect, focus, controlled=controlled)
                                 > learning_values(scores, focus, controlled=controlled)).all())
        a, b = PracticeMemory(), PracticeMemory()
        a.examples(self.skill, self.stage, [trial()], [self.miss], [self.miss])
        b.examples(self.skill, self.stage, [trial()], [trial(error=.01)], [trial(error=0.)])
        self.assertEqual(a.focus, b.focus)

    def test_each_category_changes_the_selected_target_and_the_learned_control(self):
        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Linear(1, 24, bias=False)
                torch.nn.init.zeros_(self.net.weight)

            def forward(self, x):
                return self.net(x[:, :1]).view(-1, 8, 3)
        for key, weaker in dict(completion=dict(success=False, progress=.3), precision=dict(error=1.7),
                                speed=dict(seconds=5.), efficiency=dict(efficiency=.54),
                                stability=dict(stability=.57)).items():
            for reverse in (False, True):
                with self.subTest(key=key, reverse=reverse):
                    first, second = (trial(**weaker), trial()) if reverse else (trial(), trial(**weaker))
                    first["actions"][:, 1] = 0
                    second["actions"][:, 1] = 2
                    memory = PracticeMemory()
                    *_, examples, steps, stats = memory.examples(self.skill, self.stage, [first], [second], [self.miss])
                    self.assertEqual((len(memory.recent), stats["verified"], steps), (1, 1, 2))
                    self.assertEqual(len(examples), 2 if reverse else 1)
                    if reverse:
                        correction, weight = examples[1]
                        np.testing.assert_array_equal(correction["actions"], [[-100, 2]+[-100]*6])
                        self.assertGreater(weight, 0.)
                        self.assertLessEqual(weight, .0125)
                    policy = Policy()
                    learn(policy, torch.optim.SGD(policy.parameters(), lr=.1), examples, seed=32, steps=steps)
                    self.assertEqual(policy.net.weight.view(8, 3)[1].argmax().item(), 2 if reverse else 0)

    def test_practice_rate_preserves_learning_and_recovers_after_a_drop(self):
        stage = dict(successes=23, needed=24)
        result = dict(passed=24, total=24)
        confirmed = [(trial(), .95)]
        self.assertEqual(practice_rate(stage, result, confirmed), LEARNING_RATE)
        stage.update(successes=24)
        self.assertEqual(practice_rate(stage, result, confirmed), .25 * LEARNING_RATE)
        result.update(passed=21)
        self.assertAlmostEqual(practice_rate(stage, result, confirmed), .5 * LEARNING_RATE)
        result.update(passed=18)
        self.assertEqual(practice_rate(stage, result, confirmed), LEARNING_RATE)
        result.update(passed=0)
        hint = [(self.miss, .001)]
        self.assertAlmostEqual(practice_rate(stage, result, hint), LEARNING_RATE * .01)
        self.assertEqual(practice_rate(stage, result, hint + confirmed), LEARNING_RATE)

    def test_only_extra_pace_counts_towards_mechanics_speed_emphasis(self):
        slow = trial(seconds=self.skill.deadline, error=0., efficiency=.5, stability=1.)
        memory = PracticeMemory()
        _, scores, *_ = memory.examples(self.skill, self.stage, [slow], [self.miss], [self.miss])
        self.assertAlmostEqual(scores.summary()["speed"], .12)
        self.assertGreater(memory.focus["speed"], memory.focus["efficiency"])
        self.assertGreater(training_focus(scores)["efficiency"], training_focus(scores)["speed"])

    def test_every_mechanic_can_learn_an_improvement_even_when_both_attempts_miss(self):
        for key in ORDER[1:]:
            skill = curriculum(key)
            bad = trial(error=3., seconds=4., efficiency=.6, stability=.6)
            for change in (dict(seconds=3.), dict(efficiency=.9), dict(stability=.9), dict(error=2.5)):
                better = dict(bad, **change)
                better["actions"] = bad["actions"].copy()
                better["actions"][1, 0] = 2
                result, _, _, examples, steps, guidance = PracticeMemory().examples(
                    skill, self.stage, [bad], [better], [self.miss])
                self.assertEqual((result["passed"], guidance["verified"], steps), (0, 0, 1))
                np.testing.assert_array_equal(examples[0][0]["actions"], [[2]+[-100]*7])
        # Do not teach a faster miss that also loses a requirement or a
        # microscopic difference in a simultaneous collision.
        self.assertEqual(improvement(bad, dict(bad, seconds=2., efficiency=.49), skill, self.stage), 0.)
        self.assertEqual(improvement(bad, dict(bad, stability=.60005), skill, self.stage), 0.)

    def test_better_control_can_win_with_fewer_points_and_a_tied_original_can_win(self):
        original, rival = trial(error=.5, stability=.5), trial(error=.7, stability=1.)
        _, scores = measures(self.skill, self.stage, [original, rival])
        self.assertGreater(scores.total[0], scores.total[1])
        memory = PracticeMemory()
        *_, examples, _, _ = memory.examples(self.skill, self.stage, [original], [rival], [self.miss])
        self.assertIs(examples[0][0], rival)
        *_, examples, _, _ = PracticeMemory().examples(self.skill, self.stage, [rival], [rival], [original])
        self.assertIs(examples[0][0], rival)

    def test_resume_only_uses_priorities_from_the_current_checkpoint_and_level(self):
        with TemporaryDirectory() as folder:
            trainer = Mechanics(Path(folder), 79, Driver(precision=True), 213, workers=1)
            trainer.begin("speed")
            priority = dict.fromkeys(CAPS, .2)
            valid = dict(level=1, generation=213, focus=priority)
            for reward in (valid, dict(valid, level=2), dict(valid, generation=212),
                           dict(valid, focus={"precision": 1.}), dict(valid, focus=dict(priority, speed=.5))):
                trainer.report["reward"] = reward
                trainer.checkpoint()
                trainer.restore(trainer.path)
                guide, _ = Instruction.for_update(trainer.stage, 214, trainer.report)
                self.assertEqual(trainer.memory.focus, priority if reward == valid else None)
                self.assertEqual(guide.focus, trainer.memory.focus)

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
        self.assertTrue(Instruction.for_update(self.stage, 32, report)[0].refine)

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

    def test_review_only_uses_fresh_starts_and_the_current_gate(self):
        guide = Instruction(7, 2., 2)
        for key in ORDER[1:]:
            jobs = list(_review_starts(key, 999, 7))
            self.assertEqual([g for g, _ in jobs], [0, 1, 2]*3)
            self.assertEqual({a[1] for _, a in jobs}, {2, 3} if key == "joint_pass" else {1, 2, 3})
            self.assertEqual({int(a[3]*8.8) for _, a in jobs[::3]}, {0, 3, 5})
            self.assertFalse({a[2] for _, a in jobs} & {a[2] for _, a in _review_starts(key, 998, 7)})
        args = ("speed", 1, 32, .04)
        for bad in (self.miss, trial(error=2.01), trial(stability=.49), trial(efficiency=.49),
                    trial(seconds=6.01)):
            with patch.object(Instruction, "demonstrate", return_value=bad):
                self.assertIsNone(_review_demo(guide, args))

    def test_sparse_review_can_teach_but_never_add_credit_or_replace_regular_starts(self):
        with TemporaryDirectory() as folder:
            trainer = Mechanics(Path(folder), 79, Driver(precision=True), 215, workers=1)
            trainer.begin("speed")
            trainer.stage.update(level=7, practiceRadius=2.)
            trainer.report.update(current=dict(qualified=False), developmentGeneration=215)
            with patch.object(trainer, "simulate", return_value=[(self.miss,)*3]*24), \
                    patch.object(trainer, "check"), patch.object(trainer, "record"), \
                    patch.object(trainer.pool, "wave", return_value=[trial()]) as review:
                trainer.update()
                self.assertEqual(review.call_count, 9)
            self.assertEqual(trainer.stage["successes"], 0)
            self.assertEqual(trainer.report["attempts"], 24)
            self.assertEqual(trainer.report["steps"], 1)
            self.assertEqual(trainer.report["reward"]["passed"], 0)
            self.assertEqual(trainer.report["guidance"]["reviewPassed"], 9)
            self.assertEqual(trainer.report["guidance"]["verified"], 0)
            self.assertFalse(trainer.memory.recent)

    def test_aerial_rehearsal_refills_the_controller_without_practice_credit(self):
        with TemporaryDirectory() as folder:
            trainer = Mechanics(Path(folder), 79, Driver(precision=True), 215, workers=1)
            trainer.begin("aerial")
            trainer.stage.update(level=6, practiceRadius=2.)
            trainer.report.update(current=dict(qualified=False), developmentGeneration=215)
            self.assertEqual([trainer._review_level(i) for i in range(216, 219)], [1, 2, 3])
            with patch.object(trainer, "simulate", return_value=[(self.miss,)*3]*24), \
                    patch.object(trainer, "check"), patch.object(trainer, "record"), \
                    patch.object(trainer.model.entry_aim, "fit") as fit, \
                    patch.object(trainer.pool, "wave", return_value=[trial()]) as review:
                trainer.update()
            self.assertEqual(review.call_count, 9)
            self.assertEqual(len(fit.call_args.args[1]), 24 + 9)
            self.assertEqual(trainer.report["attempts"], 24)
            self.assertEqual(trainer.report["guidance"]["reviewLevel"], 1)
            self.assertEqual(trainer.report["guidance"]["reviewPassed"], 9)
            self.assertEqual(trainer.report["reward"]["passed"], 0)
            self.assertEqual(trainer.stage["successes"], 0)
            self.assertFalse(trainer.memory.recent)
            with patch.object(trainer.model.entry_aim, "needs_airborne", return_value=False):
                self.assertIsNone(trainer._review_level(217))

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
