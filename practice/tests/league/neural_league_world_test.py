"""Check the control comparison, gradient boundary, and saved training state."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import torch

from league_large_lessons import LargeStudent
from league_large_play import Handover, LeaguePractice
from league_learning import Learning
from league_memory import SHAPE
from league_world import World, Samples, FULL, Validation, objective, pair_score
from match_freedom import INPUTS
from tests.league.neural_league_branches_test import source, populate
from tests.league.neural_league_retention_test import game


def examples(n=16):
    rng = torch.Generator().manual_seed(347)
    x = torch.randn(n//4, INPUTS, generator=rng).repeat_interleave(4, 0)*.2
    h = torch.zeros(n, *SHAPE)
    u = torch.rand(n, 6, 8, generator=rng)
    u[..., 5:] = (u[..., 5:] > .4).float()
    motion = torch.randn(n, 3, 13, generator=rng)*.15
    touch = torch.randint(0, 4, (n, 3), generator=rng)
    return Samples(x, h, u, motion, touch)


class TrajectoryTests(TestCase):
    def setUp(self):
        self.student = LargeStudent("cpu")
        self.batch = examples()
        self.world = World("cpu")

    def test_counterfactual_scores_only_distinguishable_pairs_of_the_same_group(self):
        batch = examples(8)
        batch.motion.fill_(0.)
        batch.motion[:4, 1, 7] = torch.tensor([0., .1, .2, .3])
        batch.motion[4:, 1, 7] = .6
        batch.motion[5, 1, 7] = .61  # Only 60 game units.
        batch.motion[7, 1, 7] = torch.nan
        for answer, expected in ((batch.motion, 6), (-batch.motion, 0),
                                 (torch.zeros_like(batch.motion), 3)):
            self.assertEqual(pair_score(answer, batch), (6, expected))
        batch.actions[0] = batch.actions[1]
        self.assertEqual(pair_score(batch.motion, batch), (5, 5))

    def test_hidden_labels_and_unknown_controls_are_masked(self):
        batch = self.batch
        batch.actions[:, :, 3] = torch.nan
        batch.motion[:, 2] = torch.nan
        batch.touch[:, 2] = -1
        batch.touch[:, 1] = 2
        outputs = self.world.predict(self.world.embedding(self.student, batch), batch)
        self.assertTrue(torch.equal(outputs[1][0][0], outputs[1][0][1]))
        self.assertFalse(torch.equal(outputs[0][0][0], outputs[0][0][1]))
        motion, contact = outputs[0]
        grad, logit = torch.autograd.grad(objective((motion, contact), batch, grouped=True),
                                          (motion, contact))
        self.assertEqual(int(grad[:, 2].count_nonzero()+logit[:, 2].count_nonzero()), 0)
        self.assertTrue(grad[:, 0].abs().sum() > 0)
        check = Validation()
        check.observe([(batch.motion.nan_to_num(), contact), outputs[1]], batch, False)
        a, b, c = check.result()["horizons"]
        self.assertEqual(a["ball"], 0.)
        self.assertEqual(b["touches"], len(batch.x))
        self.assertIsNone(c["car"])
        self.assertIsNone(c["touch"])

    def test_held_out_groups_only_measure_and_cannot_change_either_model(self):
        rng = torch.get_rng_state()
        before = deepcopy(self.world.models.state_dict())
        self.world.validate(self.student, self.batch)
        self.world.validate(self.student, self.batch, grouped=True)
        after = self.world.report()
        self.assertEqual(after["updates"], 0)
        self.assertEqual(after["replay"]["batches"], 1)
        self.assertGreater(after["alternatives"]["pairs"], 0)
        self.assertIsNone(self.world.pending)
        self.assertFalse(self.world.optimizer.state)
        for key, layer in self.world.models.state_dict().items():
            self.assertTrue(torch.equal(layer, before[key]))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_driver_receives_verified_outcome_gradients_only_after_warmup(self):
        s, w = self.student, self.world
        before = deepcopy(s.model.state_dict())
        w.learn(s, self.batch, simulation=True, grouped=True)
        self.assertIsNone(w.supervision(s))
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in s.model.state_dict().items()))
        w.counts["updates"] = FULL
        w.optimizer.zero_grad(set_to_none=True)
        supervision = w.supervision(s)
        supervision.backward()
        self.assertTrue(s.model.input.weight.grad.norm() > 0)
        self.assertIsNone(s.model.actor.weight.grad)
        self.assertIsNone(s.model.critic[0].weight.grad)
        self.assertTrue(all(p.grad is None for p in w.models.parameters()))
        home = Path(self.enterContext(TemporaryDirectory()))
        learning = Learning(home, home, "source")
        for i in range(1, 10):
            learning.retention.observe(game(i), 2, "ssl", i)
        learning.rehearse(s, 9, 50_000_000, world=w)
        self.assertEqual(w.report()["transfers"], 1)
        self.assertFalse(torch.equal(s.model.input.weight, before["input.weight"]))
        self.assertEqual(set(s.model.export()["weights"]), set(before))

    def test_checkpoint_preserves_both_optimizers_and_metrics_without_examples(self):
        s, w = self.student, self.world
        w.learn(s, self.batch)
        w.validate(s, self.batch)
        saved = BytesIO()
        torch.save(w.state(), saved)
        saved.seek(0)
        rng = torch.get_rng_state()
        restored = World("cpu", torch.load(saved, map_location="cpu", weights_only=True))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(w.report(), restored.report())
        self.assertIsNone(restored.pending)
        for model in (w, restored):
            model.learn(s, self.batch, simulation=True, grouped=True)
        for a, b in zip(w.models.parameters(), restored.models.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(restored.report()["trainingGroups"], 4)
        self.assertEqual(restored.report()["simulationSamples"], 16)
        with self.assertRaises(ValueError):
            World("cpu", dict(w.state(), version=77))

    def test_pre_impact_checkpoint_moves_both_adam_histories_without_changing_any_forecast(self):
        w = self.world
        legacy = [(name, param) for name, param in w.models.named_parameters() if ".impact." not in name]
        opt = torch.optim.AdamW([p for _, p in legacy], lr=.0005)
        for i, (_, p) in enumerate(legacy, 1):
            p.grad = torch.full_like(p, i*.003)
        opt.step()
        state = w.state()
        state.pop("impact")
        state.update(optimizer=opt.state_dict(), models={k:v for k,v in state["models"].items()
                                                       if ".impact." not in k})
        loaded = World("cpu", state)
        for key, p in legacy:
            new = loaded.models.get_parameter(key)
            self.assertTrue(torch.equal(new, p))
            for name, value in opt.state[p].items():
                self.assertTrue(torch.equal(value, loaded.optimizer.state[new][name]))
        h = w.embedding(self.student, self.batch)
        for original, upgraded in zip(w.predict(h, self.batch), loaded.predict(h, self.batch), strict=True):
            for a, b in zip(original, upgraded, strict=True):
                self.assertTrue(torch.equal(a, b))
        loaded.learn(self.student, self.batch)
        self.assertEqual(len(loaded.optimizer.state), len(list(loaded.models.parameters())))
        state["models"].pop("0.time")
        with self.assertRaises(ValueError):
            World("cpu", state)

    @skipUnless(torch.cuda.is_available(), "Requires GPU simulator")
    def test_actual_held_out_handover_leaves_training_rng_and_weights_untouched(self):
        student, world = LargeStudent("cuda"), World("cuda")
        game_sim = LeaguePractice()
        self.addCleanup(game_sim.close)
        frames, cars = source(2)
        populate(cars, "air")
        handover = Handover(frames, 465, student.bias.device, "alternatives", None)
        self.assertIsNotNone(handover.prepared)
        handover.collect(torch.zeros(4*len(frames), *SHAPE, device="cuda"),
                         torch.zeros(4*len(frames), INPUTS, device="cuda"), 0)
        saved = student.model.input.weight.detach().clone()
        rng = torch.cuda.get_rng_state()
        game_sim.validate_world(student, handover, world, 17821)
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertTrue(torch.equal(saved, student.model.input.weight))
        self.assertEqual(world.report()["alternatives"]["batches"], 1)
        self.assertEqual(world.counts["updates"], 0)
        self.assertFalse(student.ppo.state)
