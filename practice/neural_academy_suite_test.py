"""Exercise the real Academy pipeline without opening or modifying live checkpoints."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import academy_mechanics as training
from academy_curriculum import lesson, tighten
from academy_model import Driver
from academy_suite import ORDER, curriculum, roadmap
from neural_watch import SKILLS


def mark(count, budget, missed=0):
    size = count // 3
    return dict(passed=count-missed, total=count, timeBudget=budget,
                groups={key: [size - (missed if i == 0 else 0), size]
                        for i, key in enumerate(("standard", "varied", "pressure"))},
                miss=.6, p95=1., worst=1.5, seconds=1., qualified=not missed)


class SuiteTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        (self.folder / "enabled").touch()
        self.trainer = training.Mechanics(self.folder, 1234, Driver(precision=True), 98)

    def test_every_drill_has_a_metric_and_randomized_progression(self):
        self.assertEqual(set(ORDER[1:]), set(SKILLS))
        self.assertEqual(len(ORDER), len(set(ORDER)))
        self.assertEqual(roadmap(ORDER[-1], True)["completed"], list(ORDER))
        for i, key in enumerate(ORDER):
            spec = curriculum(key)
            self.assertEqual(roadmap(key)["completed"], list(ORDER[:i]))
            self.assertEqual(len(spec.levels), 7)
            self.assertEqual(spec.levels[-1].radius, 2)
            for level in range(1, 8):
                stage = lesson(level, standards=spec.levels)
                prior = stage["practiceRadius"]
                tighten(stage, 1, spec.levels)
                self.assertLess(stage["practiceRadius"], prior)
                reward = spec.rewards(stage, completed=[True], error=[1.],
                                      speed=[1.], efficiency=[1.], stability=[1.])
                self.assertGreater(reward.total[0], .4)
            if key != "driving":
                cases = list(training.cases(key, 123, 300, 7, None))
                self.assertEqual(len(set(cases)), 300)
                self.assertEqual({args[1] for _, args in cases},
                                 {2, 3} if key == "joint_pass" else {1, 2, 3})
                self.assertIn(1., [args[3] for _, args in cases])

    def test_a_close_failure_a_late_result_and_a_wide_hit_are_all_misses(self):
        skill = curriculum("ground")
        valid = dict(error=1., seconds=2., success=True, efficiency=.7, stability=.8, progress=1.)
        result, reward = training.measures(skill, dict(level=7, practiceRadius=2.),
                                          [valid, dict(valid, success=False), dict(valid, seconds=5.01),
                                           dict(valid, error=2.01), valid, valid])
        self.assertEqual(result["passed"], 3)
        self.assertTrue((reward.total[1:4] <= .1).all())
        self.assertGreater(reward.total[0], .4)
        _, inactive = training.measures(skill, dict(level=7, practiceRadius=2.),
                                        [dict(valid, success=False, progress=0., error=0.)])
        self.assertEqual(inactive.total[0], 0.)

    def test_only_failed_random_graduation_sets_can_be_replayed(self):
        stage = lesson(7, standards=curriculum("joint_pass").levels)
        stage["graduation"] = [dict(seed="55667788", qualified=True)]
        fresh = list(training.practice_cases("joint_pass", 42, stage))
        self.assertEqual(fresh, list(training.cases("joint_pass", 42, training.PRACTICE, 7, None)))
        stage["graduation"].append(dict(seed="996611", qualified=False))
        retry = list(training.practice_cases("joint_pass", 42, stage))
        self.assertEqual(len(retry), len(fresh))
        self.assertTrue(set(retry[:6]) <= set(training.cases("joint_pass", 996611, 600, 7, 1)))
        self.assertEqual(retry[6:], fresh[:-6])

    def test_real_training_update_and_interrupted_evaluation_restore(self):
        trainer = self.trainer
        trainer.begin("car_control")
        before = [v.detach().clone() for v in trainer.model.net.parameters()]
        with patch.object(training, "PRACTICE", 6), patch.object(training, "DEVELOPMENT", 6):
            trainer.prepare()
            trainer.update()
        self.assertTrue(any(not torch.equal(b, a) for b, a in zip(before, trainer.model.net.parameters())))
        self.assertEqual(trainer.report["reward"]["comparisons"], 6)
        self.assertEqual(trainer.report["attempts"], 6)
        self.assertEqual(trainer.generation, 99)
        self.assertFalse(trainer.qualify())
        trainer.generation += 1
        trainer.restore(trainer.path)
        self.assertEqual(trainer.generation, 99)
        self.assertEqual(trainer.stage["level"], 1)
        self.assertFalse(trainer.advance())
        (self.folder / "paused").touch()
        with self.assertRaises(training.Paused):
            trainer.check()

    def test_graduation_is_separate_and_cannot_skip_any_level_or_earlier_retest(self):
        trainer = self.trainer
        trainer.begin(ORDER[1])
        for level in range(1, 8):
            self.assertEqual(trainer.stage["level"], level)
            self.assertFalse(trainer.advance())
            budget = trainer.skill.deadline
            trainer.report.update(current=mark(300, budget), blind=dict(total=300, passed=0))
            self.assertFalse(trainer.qualify())
            tighten(trainer.stage, trainer.stage["needed"], trainer.skill.levels)
            calls = []
            def check(act, seed, count, **kwargs):
                calls.append(seed)
                return mark(count, budget)
            with patch.object(trainer, "evaluate", side_effect=check):
                self.assertTrue(trainer.qualify())
            self.assertEqual(len(set(calls)), 3 + level-1 + (3 if level == 7 else 0))
            self.assertNotIn(trainer.seed(1), calls)
            self.assertNotIn(trainer.seed(2, trainer.generation), calls)
            if level == 7:
                trainer.stage["graduation"][1]["worst"] = 2.01
                with self.assertRaises(ValueError):
                    trainer.advance()
                trainer.stage["graduation"][1]["worst"] = 2.
            self.assertEqual(trainer.advance(), level == 7)
            self.assertTrue(trainer.path.with_name(f"level-{level}.pt").exists())
        trainer.begin(ORDER[2])
        self.assertEqual(trainer.stage["level"], 1)
        self.assertEqual(trainer.report["suite"]["completed"], list(ORDER[:2]))

    def test_one_failed_exam_ends_a_frozen_attempt(self):
        trainer = self.trainer
        trainer.begin("speed")
        budget = trainer.skill.deadline
        trainer.report.update(current=mark(300, budget), blind=dict(total=300, passed=0))
        tighten(trainer.stage, trainer.stage["needed"], trainer.skill.levels)
        with patch.object(trainer, "evaluate", return_value=mark(600, budget, 80)) as evaluate:
            self.assertFalse(trainer.qualify())
            self.assertFalse(trainer.qualify())
            evaluate.assert_called_once()
        self.assertFalse(trainer.advance())
