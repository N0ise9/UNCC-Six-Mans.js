"""Accuracy stalls get limited, independently graded practice corrections."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_feedback import PracticeMemory
from academy_mechanics import CASE_BITS, Instruction
from academy_suite import curriculum
from neural_academy_feedback_test import trial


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
