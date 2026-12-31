from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from league_design_check import packet
from league_large import Policy
from league_large_lessons import LargeStudent
from league_large_train import LargeTraining
from league_learning import Learning
from tests.league.neural_league_contenders_test import result
from tests.league.neural_league_design_live_test import template
from tests.league.neural_league_retention_test import game
from tests.league.neural_league_stability_test import panel


class LearningTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.learning = Learning(self.root, self.root, "source")
        self.student = LargeStudent("cpu")
        self.pins = ["reserved"]*9

    def test_development_only_scale_and_same_rate_after_restore(self):
        student, learning = self.student, self.learning
        base = student.rate(120_000_000)
        ppo = student.ppo.param_groups[0]["lr"]
        with patch("league_learning.ReplayBenchmark") as benchmark:
            dev = benchmark.return_value
            dev.keys = ["other"]*9
            dev.measure.return_value = panel()
            for i in range(10, 411):
                learning.assess(student, None, i, self.pins)
            benchmark.assert_called_once_with(self.root, [], exclude=self.pins)
            self.assertEqual(dev.measure.call_count, 5)
        self.assertAlmostEqual(student.rate(120_000_000), base*1.05)
        self.assertEqual(student.ppo.param_groups[0]["lr"], ppo)
        b = BytesIO()
        torch.save(learning.state(), b)
        b.seek(0)
        restored = Learning(self.root, self.root, "source", torch.load(b, weights_only=True))
        student.replay_scale = 1.
        restored.assess(student, None, 470, self.pins)
        self.assertEqual(student.replay_scale, 1.05)
        with patch("league_learning.ReplayBenchmark", side_effect=FileNotFoundError), self.assertLogs():
            restored.assess(student, None, 510, self.pins)
        self.assertTrue(restored.unavailable)
        self.assertEqual(restored.stability.checks, 5)
        self.assertEqual(student.replay_scale, 1.)

    def test_teachers_are_mode_specific_frozen_and_rehearsal_steps_reach_the_actor(self):
        student, learning = self.student, self.learning
        frozen = packet(Policy(), 178343, template())
        learning.consider(frozen, result())
        self.assertIsNone(learning._guide(1, game(3)))
        for i in range(1, 10):
            learning.retention.observe(game(i), 2, "ssl", i)
        before = student.model.actor.weight.detach().clone()
        rng = torch.get_rng_state()
        learning.rehearse(student, 9, 50_000_000)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(learning.mentored, 1)
        self.assertEqual(learning.retention.rehearsals, 1)
        self.assertTrue(torch.isfinite(student.model.actor.weight).all())
        self.assertFalse(torch.equal(before, student.model.actor.weight))
        teacher = learning.teachers[178343]
        self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
        self.assertTrue(torch.equal(teacher.actor.weight, frozen["design"]["weights"]["actor.weight"]))
        self.assertFalse(student.ppo.state)
        self.assertEqual(len(student.validation.rows), 0)

    def test_skip_unobserved_disagreeing_and_inferior_teacher_labels(self):
        student = self.student
        data = game(1)
        with torch.no_grad():
            base = student.objective(data, None, 0.)
            poor = torch.full_like(data.actions, 1.5)
            self.assertEqual(base, student.objective(data, poor, .15, rehearsal=True))
            close = data.actions.nan_to_num()
            self.assertGreater(student.objective(data, close, .15, rehearsal=True), base)
            # When the learner already matches, a nearby teacher must not pull it away.
            for p in student.model.actor.parameters():
                p.zero_()
            for p in student.model.condition.parameters():
                p.zero_()
            data.actions[:, :2] = 0.
            poor[:, :2] = .15
            self.assertEqual(student.objective(data, None, 0.), student.objective(data, poor, .15, rehearsal=True))

    def test_frozen_candidate_not_inflight_learner_is_archived(self):
        trainer = LargeTraining(self.root, 1)
        trainer.learning = Mock()
        trainer.test = {"candidate":{"update":178343}}
        trainer.ledger = []
        trainer.update_learning = Mock()
        trainer.students = {"large":SimpleNamespace(model="unrelated")}
        trainer.remember(dict(candidate=178343))
        trainer.learning.consider.assert_not_called()
        report = result()
        trainer.remember(dict(confirmation=report))
        trainer.learning.consider.assert_called_once_with(trainer.test["candidate"], report)
        self.assertEqual(len(trainer.ledger), 2)
