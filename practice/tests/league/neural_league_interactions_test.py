"""Interaction training, conditional paths, held-out isolation and migration."""
from copy import deepcopy
from io import BytesIO
from unittest import TestCase

import numpy as np
import torch

from league_interactions import Interactions, objective
from league_interactions_cpu import SHAPES, forecast
from league_large_lessons import LargeStudent
from league_memory import SHAPE
from league_world import World
from league_world_data import replay
from match_policy import BASE_WIDTH
from tests.league.neural_league_interaction_targets_test import scene


def example():
    frames, _, batch = scene()
    batch.history = torch.zeros(len(batch.x), *SHAPE)
    labels = {}
    data = replay(batch, frames, 0, capture=labels, limit=96)
    return data, labels


class InteractionTests(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.batch, self.labels = example()
        self.module = Interactions("cpu")
        self.hidden = torch.zeros(len(self.batch.x), 512)
        self.prior = torch.zeros_like(self.batch.motion)

    def evaluate(self, **kwargs):
        b = self.batch
        return self.module.model(b.x, self.hidden, b.actions, self.prior, None, **kwargs)

    def test_team_permutation_masks_and_command_prefix(self):
        b = self.batch
        b.actions[:, 4:, :3] = torch.nan
        pose = b.x[:, BASE_WIDTH+19:BASE_WIDTH+133].reshape(len(b.x), 6, 19)
        pose[:, 3, 17] = 1.
        pose[:, 4:, 18] = 1.
        pose[:, 4:, 17] = 0.
        with torch.no_grad():
            _, before = self.evaluate()
            self.assertTrue(before.probabilities[:, 4].eq(0.).all())
            torch.testing.assert_close(before.probabilities.sum(1), torch.ones(len(b.x), 3))
            pose[:, 3, :17] += 30.
            pose[:, 4:] = pose[:, [5, 4]]
            _, after = self.evaluate()
            torch.testing.assert_close(before.probabilities, after.probabilities[:, [0, 1, 2, 3, 4, 6, 5]])
            torch.testing.assert_close(before.events[:, :3], after.events[:, :3])
            b.actions[:, 0, 0] = 1.
            _, throttle = self.evaluate()
            self.assertFalse(torch.equal(after.events, throttle.events))

    def test_forecast_depends_on_contact_geometry_and_splits_by_first_touch(self):
        labels = self.labels["interactions"]
        # Isolate a deterministic made contact. The driver is the only
        # observed hitter at one second, including the control prefix.
        flags = labels.clone().fill_(torch.nan)
        flags[:, 0, :, :6] = 0.
        flags[:, 0, :, 5:] = .1
        flags[:, 0, :, 5] = 1.
        b = self.batch
        b.motion.zero_()
        b.motion[..., 7] = .07
        _, before = self.evaluate()
        loss0 = objective(before, flags, b, self.prior).item()
        for step in range(160):
            if step == 40:
                self.assertTrue(torch.equal(self.evaluate()[0], self.prior))
            self.module.learn(b, self.hidden, self.prior, None, flags)
        out, after = self.evaluate()
        self.assertLess(objective(after, flags, b, self.prior).item(), loss0*.65)
        self.assertGreater(after.probabilities[:, 1, 1].mean().item(), .7)
        self.assertFalse(torch.equal(after.paths[:, 0], after.paths[:, 1]))
        self.assertFalse(torch.equal(out, self.prior))
        self.assertTrue(self.module.model.collision.weight.grad.norm() > 0)
        y = torch.zeros(1, 15, requires_grad=True)
        out = self.module.model.redirect(torch.nn.functional.silu(self.module.model.collision(y)))
        grad, = torch.autograd.grad(out.sum(), y)
        for group in grad.reshape(5, 3):
            self.assertGreater(group.abs().sum().item(), 0.)

    def test_ambiguous_or_missing_labels_do_not_advance_training(self):
        unknown = self.labels["interactions"].clone().fill_(torch.nan)
        self.module.learn(self.batch, self.hidden, self.prior, None, unknown)
        self.assertEqual(self.module.updates, 0)
        self.assertFalse(self.module.optimizer.state)
        self.assertFalse(self.module.regret.any())

    def test_forecast_precision_and_numpy_match_with_learned_nonzero_trust(self):
        b, model = self.batch, self.module.model
        with torch.no_grad():
            model.paths.weight.normal_(0., .013)
            model.trust.copy_(torch.tensor([.15, .5, .97]))
            trace = {}
            out, result = self.evaluate(trace=trace, updates=31)
            weights = {k:v.numpy() for k,v in model.state_dict().items()}
            self.assertEqual({k:v.shape for k,v in weights.items()}, SHAPES)
            live = {}
            actual, _ = forecast(weights, 31, b.x.numpy(), self.hidden.numpy(), b.actions.numpy(),
                                 self.prior.numpy(), None, trace=live)
            np.testing.assert_allclose(out.numpy(), actual, atol=2.e-6)
            for k in trace:
                np.testing.assert_allclose(trace[k], live[k], atol=.005)
            self.assertTrue(((result.paths[..., 2] >= 93.) & (result.paths[..., 2] <= 1955.)).all())
            self.assertTrue(result.paths[..., 0].abs().max() <= 4003.)
            self.assertTrue(result.paths[..., 1].abs().max() <= 5213.)

    def test_calibration_uses_training_error_at_each_horizon(self):
        _, result = self.evaluate()
        self.module.updates = 1024
        diff = torch.full_like(result.reference, 300.)
        result = result._replace(expected=result.reference+diff)
        target = diff.clone()
        target[:, 1] *= -1.
        target[:, 2] = torch.nan
        self.module._calibrate(result, target)
        trust = self.module.model.trust
        self.assertGreater(trust[0].item(), 0.)
        self.assertTrue(trust[1:].eq(0.).all())
        self.assertTrue(torch.isfinite(self.module.regret).all())

    def test_old_checkpoint_rehearsal_and_held_out_isolation(self):
        b, labels = self.batch, self.labels
        student = LargeStudent("cpu")
        old = World("cpu").state()
        old.pop("interactions")
        rng = torch.get_rng_state()
        w = World("cpu", old)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(w.interactions.updates, 0)
        w.learn(student, b, **labels)
        state = deepcopy(w.interactions.state())
        pending = w.pending_interactions
        w.validate(student, b, **labels)
        self.assertIs(pending, w.pending_interactions)
        report = w.report()["interactions"]
        self.assertEqual(report["batches"], 1)
        r = report["horizons"][1]
        self.assertTrue(0 < r["hits"] < r["samples"])
        self.assertEqual(r["ball"], r["ballBase"])
        self.assertEqual(r["behaviors"][1]["positive"], r["hits"])
        self.assertEqual(state["updates"], w.interactions.updates)
        torch.testing.assert_close(state["regret"], w.interactions.regret)
        torch.testing.assert_close(state["model"], w.interactions.model.state_dict())
        checkpoint = BytesIO()
        torch.save(w.state(), checkpoint)
        checkpoint.seek(0)
        restored = World("cpu", torch.load(checkpoint, weights_only=True))
        self.assertEqual(w.report(), restored.report())
        self.assertIsNone(restored.pending_interactions)
        for m in (w, restored):
            m.learn(student, b, **labels)
        torch.testing.assert_close(w.interactions.model.state_dict(), restored.interactions.model.state_dict())
        w.interactions.optimizer.zero_grad(set_to_none=True)
        w.counts["updates"] = w.interactions.updates = 1024
        h = w.embedding(student, b)
        extra = w.interactions.supervision(b, h, self.prior, None, labels["interactions"])
        extra.backward()
        self.assertGreater(student.model.input.weight.grad.norm().item(), 0.)
        self.assertTrue(all(p.grad is None for p in w.interactions.model.parameters()))
        self.assertTrue(torch.isfinite(w.supervision(student)))
