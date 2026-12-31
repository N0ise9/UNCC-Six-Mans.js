"""Accuracy stalls get limited, independently graded practice corrections."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_feedback import PracticeMemory
from academy_mechanics import ASSESSMENT_INTERVAL, CASE_BITS, Instruction
from academy_suite import curriculum
from tests.academy.neural_academy_feedback_test import trial


class PracticeAimTests(TestCase):
    def setUp(self):
        self.skill = curriculum("trajectory")
        self.stage = dict(level=3, practiceRadius=14., overall=.95, needed=1800, successes=1800)
        self.args = ("trajectory", 1, 211 << CASE_BITS, .5)
        self.guide = Instruction(3, 14., 3, capture=(211, 0), aim_only=True)

    def test_practice_window_identifies_the_learner_or_instructor_and_recovers(self):
        for bad_learner, bad_teacher in ((False, True), (True, False), (True, True)):
            memory = PracticeMemory()
            report = dict(current=dict(qualified=False))
            for i in range(34):
                student = trial(error=19. if i < 4 and bad_learner else 1.)
                teacher = trial(error=19. if i < 4 and bad_teacher else 1.)
                *_, stats = memory.examples(self.skill, self.stage, [student, trial()], [student, trial()],
                                            [teacher, trial()])
                report["guidance"] = dict(stats, level=3)
                guide, _ = Instruction.for_update(self.stage, i+1, report)
                if i < 3 or i == 33:
                    self.assertFalse(guide.aim_only)
                if i == 3:
                    self.assertTrue(guide.aim_only)
                    self.assertFalse(guide.refine)
                    for stage in (dict(self.stage, level=4), dict(self.stage, successes=1799)):
                        self.assertFalse(Instruction.for_update(stage, i+1, report)[0].aim_only)

    def test_only_completed_practice_misses_get_extra_aim_edits(self):
        for args, row, active in (
                (self.args, trial(error=19.), True),
                (self.args, trial(seconds=10.), False),
                (self.args, trial(success=False, error=18.), False),
                (("trajectory", 1, 212 << CASE_BITS, .5), trial(error=19.), False)):
            with patch("academy_mechanics.episode", side_effect=lambda *a, **k: dict(row)) as run, \
                    patch("academy_mechanics._edit", side_effect=AssertionError("Random retry")):
                result = self.guide.demonstrate(args)
            self.assertEqual(result["proposals"], run.call_count)
            self.assertEqual(run.call_count > self.guide.candidates, active)
            self.assertLessEqual(run.call_count, self.guide.candidates + 4)

    def test_student_edits_need_full_pass_and_do_not_replace_or_credit_the_original(self):
        for late in (True, False):
            original = trial(error=19., actions=np.ones((3, 8), dtype=np.float32))

            def attempt(*args, **kwargs):
                if len(args) == 4:
                    return trial()
                actions = np.concatenate([args[-1](None) for _ in range(3)])
                return trial(seconds=10. if late else 1., actions=actions)

            with patch("academy_mechanics.episode", side_effect=attempt) as run:
                demo = self.guide.for_attempt(self.args, object(), original)
                self.assertEqual(demo["proposals"], 1)
                self.assertLessEqual(run.call_count, 5)
                skipped = replace(self.guide, capture=None).for_attempt(self.args, object(), original)
                self.assertNotIn("aimHint", skipped)
            memory = PracticeMemory()
            score, _, _, examples, _, stats = memory.examples(
                self.skill, self.stage, [original], [original], [demo])
            self.assertEqual((score["passed"], stats["verified"], len(memory.recent)), (0, 1, 1))
            self.assertNotIn("aimHint", memory.recent[0][0])
            self.assertEqual(len(examples), 1 if late else 2)
            if not late:
                hint, weight = examples[1]
                self.assertEqual(np.flatnonzero(hint["actions"][0] != -100).tolist(), [1])
                self.assertTrue(0 < weight <= .0125)
            self.assertTrue(np.all(original["actions"] == 1.))

    def test_stall_targets_fresh_pressure_without_changing_the_exam(self):
        stage = dict(self.stage, direction=.98, retention=[], graduation=[])
        groups = dict(standard=[100, 100], varied=[100, 100], pressure=[97, 100])
        report = dict(current=dict(groups=groups, qualified=False), bestGeneration=9, exams=[],
                      guidance=dict(starts=720, passed=718, verified=719, level=3, window=30,
                                    learnerCompleted=717, learnerPrecise=715))
        guide, stalled = Instruction.for_update(stage, 100, report)
        self.assertTrue(stalled)
        self.assertEqual(guide.weak_group, "pressure")
        guide = replace(guide, capture=(211, 0))

        def args(seed, i):
            return ("trajectory", 1, (seed << CASE_BITS) + i, .5)

        self.assertEqual([i for i in range(24) if guide.targets(args(211, i))], list(range(2, 24, 3)))
        self.assertFalse(any(guide.targets(args(212, i)) for i in range(24)))
        self.assertFalse(guide.aim_only)
        self.assertIsNone(Instruction.for_update(dict(stage, successes=1799), 100, report)[0].weak_group)
        self.assertIsNone(Instruction.for_update(dict(stage, correction={"level": 2}), 100, report)[0].weak_group)
        groups["pressure"][0] = 98
        self.assertIsNone(Instruction.for_update(stage, 100, report)[0].weak_group)

    def test_failed_mastery_group_guides_only_fresh_starts_until_the_next_check(self):
        stage = dict(self.stage, direction=.98, retention=[], graduation=[])
        passed = dict(qualified=True, groups=dict(standard=[200, 200], varied=[200, 200], pressure=[200, 200]))
        failed = dict(qualified=False, groups=dict(standard=[195, 200], varied=[195, 200], pressure=[194, 200]))
        report = dict(current=dict(qualified=True), developmentGeneration=100, bestGeneration=100,
                      exams=[passed, failed])
        for age in range(1, ASSESSMENT_INTERVAL + 1):
            guide, stalled = Instruction.for_update(stage, 100 + age, report)
            self.assertFalse(stalled)
            self.assertEqual(guide.weak_group, "pressure")
            guide = replace(guide, capture=(211, 0))
            self.assertEqual([i for i in range(9) if guide.targets(("flick_90", 1, (211 << CASE_BITS) + i, .9))],
                             [2, 5, 8])
            self.assertFalse(guide.targets(("flick_90", 1, (212 << CASE_BITS) + 2, .9)))
            self.assertFalse(replace(guide, capture=None).targets(("flick_90", 1, (211 << CASE_BITS) + 2, .9)))
            report.update(exams=[], guidance=dict(level=stage["level"], generation=100 + age,
                                                 starts=24, passed=24, weakGroup=guide.weak_group))
            early = dict(report, developmentGeneration=100 + age)
            self.assertIsNone(Instruction.for_update(stage, 101 + age, early)[0].weak_group)
        self.assertIsNone(Instruction.for_update(stage, 101 + ASSESSMENT_INTERVAL, report)[0].weak_group)

    def test_only_active_rate_misses_can_start_mastery_focus(self):
        stage = dict(self.stage, direction=.98, retention=[], graduation=[])
        failed = dict(qualified=False, groups=dict(standard=[196, 200], varied=[195, 200], pressure=[196, 200]))
        report = dict(current=dict(qualified=True), developmentGeneration=100, exams=[failed])
        self.assertEqual(Instruction.for_update(stage, 101, report)[0].weak_group, "varied")
        for changed in (dict(successes=1799), dict(correction={"level": 2}),
                        dict(retention=[failed]), dict(graduation=[failed])):
            self.assertIsNone(Instruction.for_update(dict(stage, **changed), 101, report)[0].weak_group)
        for stale in (dict(exams=[], lastExam=dict(exams=[failed])), dict(developmentGeneration=99),
                      dict(exams=[dict(qualified=False, groups=dict.fromkeys(failed["groups"], [196, 200]))])):
            self.assertIsNone(Instruction.for_update(stage, 101, dict(report, **stale))[0].weak_group)

    def test_rotating_sample_includes_both_launch_parities(self):
        for i in range(24):
            args = ("wave_dash", 2, (211 << CASE_BITS) + i, .6)
            selected = [replace(self.guide, capture=(211, j))._edit_student(args) for j in range(4)]
            self.assertEqual(sum(selected), 1)
            self.assertTrue(selected[i % 4])

    def test_targeted_rehearsal_requires_a_real_fix_and_never_earns_credit(self):
        memory = PracticeMemory()
        failed = trial(success=False)
        fixed = trial(error=1.)
        starts = [trial(), trial(), failed]

        def practice(demo, targets):
            return memory.examples(self.skill, self.stage, starts, starts, [trial(), trial(), demo],
                                   targeted=targets)

        *_, stats = practice(trial(error=16.), {2})
        self.assertEqual(stats["repairCount"], 0)
        result, _, _, examples, _, stats = practice(fixed, {2})
        self.assertEqual(result["passed"], 2)
        self.assertEqual(result["groups"]["pressure"], [0, 1])
        self.assertEqual(stats["repairCount"], 1)
        self.assertEqual(sum(row is fixed for row, _ in examples), 2)
        for _ in range(13):
            *_, stats = practice(failed, {2})
        self.assertEqual(stats["repairCount"], 0)
        practice(fixed, {2})
        practice(fixed, set())
        self.assertFalse(memory.repairs)
