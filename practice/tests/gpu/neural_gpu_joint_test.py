"""Joint GPU selector, correction, and direct policy learning."""
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from competitive_gpu import Practice, TICKS
from gpu_actor import Actor
from gpu_fields import LIBRARY, _load
from gpu_moves import Choices, Library
from match_exchange import values
from arena import Controls
from match_freedom import DirectLearner, INPUTS, MAX_KL, _controls, _lesson_batch
from match_moves import Batch, Decision, STATE, Strategy, _correct
from match_retention import Retention
from tests.gpu.neural_gpu_moves_test import fixture, scene
from neural_sparring import available
from policy import HOME


def draw():
    actor = Actor(0, "cpu", None)
    actor.driver.strategy = Strategy("cpu")
    tensors = fixture()
    tensors[-1][13] = -5.5
    with torch.no_grad():
        for param, source in zip(actor.driver.strategy.model.parameters(), tensors[3:], strict=True):
            param.copy_(source)
    f = scene(2)
    x = torch.zeros(f.n, f.c, INPUTS)
    x[..., 13] = 1.
    x[:, -1, 26] = .5  # no proposal on these seats
    x[-1, :, :STATE] = tensors[1]  # available open play movements
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(771)
        sample = actor.sample(x)
        cmd, chosen, records = Library(tensors, f).select(x, sample.controls,
                                                          f.cars[..., 18], training=True)
    return actor, x, sample, cmd, chosen, records


class Joint(TestCase):
    def test_device_rehearsal_weights_match_direct_learner(self):
        actor = Actor(0, "cpu", None)
        generator = torch.Generator().manual_seed(173)
        x = torch.rand(48, INPUTS, generator=generator)
        x[:, -8:] = 0.
        x[::2, 10] = 0.
        y = 2*torch.rand(48, 8, generator=generator)-1.
        y[:, 5:] = y[:, 5:] > 0.
        expected = _lesson_batch([(a.numpy(), Controls(*b.tolist()), 1.) for a, b in zip(x, y)], direct=True)
        actor.rehearse(dict(states=x, actions=y))
        for row, ref in zip(actor._lessons, expected, strict=True):
            torch.testing.assert_close(row, torch.from_numpy(ref), atol=1e-8, rtol=1e-6)

    def test_device_likelihood_control_entropy_and_kl_match_cpu(self):
        actor, x, sample, cmd, chosen, records = draw()
        strategy = actor.driver.strategy
        n = chosen.numel()
        rows = slice(None)
        flat = x.reshape(n, INPUTS)
        gpu = Choices(strategy, flat, ~chosen.flatten(), records.reshape(n, -1))
        self.assertTrue(0 < chosen.sum() < gpu.offered < n)
        items = []
        for i in range(n):
            if not gpu.available[i]:
                continue
            move = Decision(gpu.features[i].numpy(), gpu.output[i].numpy(),
                            bool(gpu.taken[i]), gpu.adjustment[i].numpy())
            items.append((i, move))
            if move.taken:
                correction = _correct(move.features, move.adjustment)
                expected = torch.tensor(values(_controls(move.features[STATE:STATE+8], correction)))
                torch.testing.assert_close(cmd.reshape(n, 8)[i], expected)
        torch.testing.assert_close(cmd[~chosen], sample.controls[~chosen])
        cpu = Batch(strategy, items, n, "cpu")
        raw = sample.log_prob.flatten()
        torch.testing.assert_close(gpu.likelihood(rows, gpu.dist(rows, old=True), raw),
                                   cpu.likelihood(raw, old=True))
        with torch.no_grad():
            strategy.model[-1].bias.add_(.02)
        dist = gpu.dist(rows)
        torch.testing.assert_close(gpu.likelihood(rows, dist, raw), cpu.likelihood(raw))
        torch.testing.assert_close(gpu.entropy(rows, dist, raw).mean(), cpu.entropy(raw))
        torch.testing.assert_close(gpu.divergence(raw.abs()), cpu.divergence(raw.abs()))

    def test_joint_update_trains_selector_and_controls_and_rejects_stale_choices(self):
        actor, x, sample, _, chosen, records = draw()
        actor.chunk = 7
        params = actor.driver.strategy.model[-1].bias
        before = params.clone()
        def update():
            return actor.update(x, sample.action, sample.log_prob, sample.value, chosen.float(),
                                torch.ones_like(chosen), x[-1], movements=records,
                                policy_mask=~chosen, epochs=1)
        with patch("gpu_actor.MAX_KL", -1.):
            self.assertEqual(update()["moveUpdates"], 0)
            torch.testing.assert_close(params, before, rtol=0, atol=0)
            self.assertFalse(actor.driver.strategy.optimizer.state)
            self.assertFalse(actor.optimizer.state)
        metrics = update()
        self.assertEqual(metrics["moveUpdates"], 1)
        self.assertEqual(metrics["moveChosen"], int(chosen.sum()))
        self.assertEqual(metrics["moveOffered"], int(records[..., 0].sum()))
        self.assertLessEqual(metrics["moveKl"], metrics["kl"])
        self.assertLessEqual(metrics["kl"], MAX_KL)
        self.assertGreater(params[13], before[13])
        self.assertFalse(torch.equal(params[:5], before[:5]))
        with torch.no_grad():
            params[13].add_(.02)
        with self.assertRaisesRegex(ValueError, "Stale.*movement"):
            update()

    def test_missing_proposals_skip_selector_and_post_goal_controls_are_discarded(self):
        actor, x, sample, _, chosen, records = draw()
        # A one-step match on every field, followed by stale records.
        records[0, :, 0] = 0.
        chosen[0] = False
        records[1:] = float("nan")
        result = actor.update(x, sample.action, sample.log_prob, sample.value, chosen.float(),
                              torch.ones_like(chosen), x[-1], movements=records,
                              policy_mask=~chosen, first_play_only=True, epochs=1)
        self.assertEqual(result["decisions"], x.shape[1])
        self.assertEqual(result["moveUpdates"], 0)
        self.assertFalse(actor.driver.strategy.optimizer.state)
        self.assertTrue(actor.optimizer.state)

    @skipUnless(LIBRARY.is_file() and torch.cuda.is_available() and available(HOME / "sparring/nexto"),
                "Requires CUDA physics and verified opponent")
    def test_graph_refreshes_trained_selector_and_excludes_nexto_rows(self):
        if not hasattr(_load(), "norm_load"):
            self.skipTest("Rebuild the optional GPU bridge")
        model = DirectLearner("cuda")
        model.strategy = Strategy("cuda")
        model.launches = fixture()[0].numpy()
        model.memory = Retention()
        p = Practice(model, fields=4)
        before = [v.detach().clone() for v in model.strategy.model.parameters()]
        try:
            for i in (2, 5):
                result = p.train(model, dict(area="kickoff", tier=7), 19, i)
                self.assertEqual(result["moveUpdates"], 1)
                self.assertGreater(result["launchChosen"], 0)
                self.assertEqual(result["moveChosen"]+result["rawDecisions"], result["decisions"])
                self.assertEqual(p.last_batch.x.shape, (TICKS, 12, INPUTS))
                self.assertEqual(p.last_batch.executed.shape, (TICKS, 12, 8))
                self.assertTrue(all(v.shape == (TICKS, 12) for v in p.last_batch[-4:]))
                self.assertEqual(p.last_batch.movements[0, :, 0].sum(), 4)
            self.assertTrue(all(int(v["step"]) == 2 for v in model.strategy.optimizer.state.values()))
            self.assertTrue(any(not torch.equal(a, b) for a, b in
                                zip(model.strategy.model.parameters(), before, strict=True)))
            self.assertEqual(model.steps, 0)
            restored = Strategy("cuda", model.strategy.state())
            self.assertTrue(all(int(v["step"]) == 2 for v in restored.optimizer.state.values()))
        finally:
            p.close()
        self.assertIsNone(p.last_batch)
