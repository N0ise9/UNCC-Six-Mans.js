"""Four-second training, goal hazards, validation isolation and checkpoint continuity."""
from copy import deepcopy
from io import BytesIO
from unittest import TestCase

import torch

from league_large_lessons import LargeStudent
from league_tactics import TacticalModel, objective, probabilities
from league_world import World, _stage
from tests.league.neural_league_world_test import examples


def targets(n):
    y = torch.zeros(n, 4, 13)
    y[..., :6] = .13
    y[..., 6] = 1.
    y[:, 1:, 7] = 3.
    y[..., 8] = 2.
    y[0, 1:, 9] = 1.
    y[..., 10] = 2.
    y[..., 11:] = torch.nan
    return y


class TacticalTests(TestCase):
    def test_goals_are_cumulative_first_scores_and_second_requires_a_first(self):
        raw = torch.zeros(2, 4, 31)
        raw[0, :, 8] = 20.
        first, second, _, goals, _ = probabilities(raw)
        torch.testing.assert_close(goals.sum(-1), torch.ones(2, 4))
        self.assertTrue((goals[:, 1:, 1:] >= goals[:, :-1, 1:]).all())
        self.assertAlmostEqual(float(goals[0, 3, 0]), 1./81)
        self.assertTrue((second[..., 0] >= first[..., 0]).all())
        self.assertTrue((second[0, :, 1:] < .0001).all())

    def test_unknown_axes_and_unknown_events_are_never_negative_examples(self):
        b = examples()
        y = targets(16)
        y[..., 9] = torch.nan
        y[:, 3] = torch.nan
        y[:, 2, 6] = 0
        raw = torch.zeros(16, 4, 31, requires_grad=True)
        objective(raw, b.motion, y, grouped=True).backward()
        self.assertFalse(raw.grad[..., 19:22].any())
        self.assertFalse(raw.grad[:, 3].any())
        self.assertFalse(raw.grad[:, 2, 12:16].any())
        self.assertFalse(raw.grad[..., 25:].any())
        self.assertTrue(raw.grad[..., 22:25].any())
        raw.grad.zero_()
        objective(raw, b.motion, targets(16)).backward()
        self.assertTrue(raw.grad[0, 1, 19:22].any())
        self.assertFalse(raw.grad[0, 2:, 19:22].any())

    def test_staging_preserves_identical_indices_and_command_masks(self):
        b = examples(512)
        b.x[:, 0] = torch.arange(len(b.x))
        y = targets(512)
        y[:, 0, 0] = b.x[:, 0]
        first = _stage(None, b, None, False, False, None, 1, y)
        second = _stage(first, b, None, True, True, None, 2, y)
        torch.testing.assert_close(second.batch.x[:, 0], second.tactics[:, 0, 0])
        blank = _stage(first, b, None, True, True, None, 3)
        self.assertTrue(blank.tactics[128:].isnan().all())
        model = TacticalModel()
        hidden = torch.zeros(512, 512)
        commands = torch.zeros_like(b.actions)
        before = model(b.x, hidden, commands, b.motion, torch.zeros(512, 3, 4))[0]
        commands.fill_(torch.nan)
        after = model(b.x, hidden, commands, b.motion, torch.zeros(512, 3, 4))[0]
        self.assertTrue(after.isfinite().all() and not torch.equal(before, after))

    def test_control_rewards_begin_a_new_review_only_once(self):
        old = World("cpu").state()
        old["rewardVersion"] = 4
        old["reviewSince"] = 90
        old["beforeRewards"] = {"earlier": True}
        history = [("sample",)]
        w = World("cpu", old)
        w.start_reward_review(100, history)
        self.assertEqual(w.state()["rewardVersion"], 5)
        self.assertEqual(history, [])
        self.assertEqual(w.before_rewards["rewardHistory"], [("sample",)])
        self.assertTrue(w.before_rewards["previous"]["earlier"])
        resumed = World("cpu", w.state())
        history.append(("next",))
        resumed.start_reward_review(150, history)
        self.assertEqual(history, [("next",)])
        self.assertEqual(resumed.review_since, 100)

    def test_checkpoint_migration_training_and_validation(self):
        student, b = LargeStudent("cpu"), examples()
        w = World("cpu")
        state = w.state()
        state.pop("tactics")
        state.pop("reviewSince")
        state.pop("beforeRewards")
        state["shadow"].update(origins=10, changed=3, won=2, lost=1)
        w = World("cpu", state)
        w.start_reward_review(999)
        self.assertEqual(w.before_rewards["shadow"]["origins"], 10)
        self.assertEqual(w.shadow["origins"], 0)
        y = targets(16)
        initial = deepcopy(w.tactics.model.state_dict())
        w.learn(student, b, simulation=True, grouped=True, tactics=y)
        self.assertTrue(any(not torch.equal(p, initial[k]) for k,p in w.tactics.model.state_dict().items()))
        self.assertEqual(w.tactics.counts["goals"], 1)
        pending = w.pending
        snap = deepcopy(w.tactics.model.state_dict())
        w.validate(student, b, grouped=True, tactics=y)
        y = targets(16)
        y[..., 9] = torch.nan
        w.validate(student, b, tactics=y)
        for k, p in w.tactics.model.state_dict().items():
            torch.testing.assert_close(p, snap[k])
        self.assertIs(w.pending, pending)
        self.assertEqual(w.tactics.updates, 1)
        report = w.report()["tactics"]
        self.assertIsNone(report["validation"]["horizons"][0]["goal"])
        self.assertEqual(report["simulation"]["horizons"][3]["goals"], 1)
        saved = BytesIO()
        torch.save(w.state(), saved)
        saved.seek(0)
        loaded = World("cpu", torch.load(saved, weights_only=True))
        loaded.start_reward_review(1111)
        self.assertEqual(loaded.review_since, 999)
        self.assertEqual(loaded.report()["tactics"], report)
        self.assertTrue(loaded.tactics.optimizer.state)
        self.assertIsNone(loaded.pending)

    def test_frozen_transfer_updates_features_only_and_keeps_missing_labels_masked(self):
        student, b, w = LargeStudent("cpu"), examples(), World("cpu")
        w.counts["updates"] = w.tactics.counts["updates"] = 384
        w.learn(student, b, simulation=True, tactics=targets(16))
        w.tactics.optimizer.zero_grad(set_to_none=True)
        student.model.zero_grad(set_to_none=True)
        loss = w.supervision(student)
        self.assertTrue(loss.isfinite())
        loss.backward()
        self.assertTrue(student.model.input.weight.grad.abs().sum() > 0.)
        self.assertIsNone(student.model.actor.weight.grad)
        self.assertTrue(all(p.grad is None for p in w.tactics.model.parameters()))
        self.assertEqual(w.tactics.counts["transfers"], 1)
