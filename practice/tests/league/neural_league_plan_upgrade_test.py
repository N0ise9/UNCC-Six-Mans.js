"""Exercise migration, causal training, deployment and held-out timing together."""
from unittest import TestCase

import numpy as np
import torch

import league_intent as intent
from league_design_lessons import batches
from league_large import Policy
from league_large_accuracy import LargeAccuracy, Validation
from league_large_cpu import HISTORY, Policy as Reader
from league_large_lessons import LargeStudent
from match_freedom import INPUTS
from tests.league.neural_league_intent_test import timeline


ADDED = ("plan.weight", "plan.bias", "feedback.weight")


def added(name):
    return name in ADDED or name.startswith("memory")


def observations():
    x = torch.randn(5, INPUTS)*.25
    x[:, -8:] = 0.
    x[:, 193] = torch.arange(len(x))%2
    h = torch.randn(5, *HISTORY)*.25
    h[..., -1] = 1.
    h[0] = 0.
    return x, h


def legacy(x, h):
    """Produce a real AdamW and PPO step in the exact pre-planner layout."""
    old = LargeStudent("cpu")
    model = {k: v for k, v in old.model.named_parameters() if not added(k)}
    optimizers = {
        "optimizer": torch.optim.AdamW([*model.values(), *old.aux.parameters()], lr=.00008),
        "ppo": torch.optim.Adam(model.values(), lr=.000003),
    }
    for index, optimizer in enumerate(optimizers.values()):
        # Unique gradients distinguish otherwise same-shaped moments.
        for i, p in enumerate(optimizer.param_groups[0]["params"]):
            p.grad = torch.full_like(p, (.001+index*.01)*(i+1))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        old.model.feedback.weight.zero_()
        expected = old.model(x, h)
    state = old.state()
    state["model"] = {k: v for k, v in state["model"].items() if not added(k)}
    state["metrics"] = [[1.]*21, [1.]*LargeAccuracy.legacy]
    state.update({key: opt.state_dict() for key, opt in optimizers.items()})
    return state, expected


class PlanUpgrade(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(23)

    def test_legacy_moments_preserve_each_parameter_and_resume_both_optimizers(self):
        x, h = observations()
        state, expected = legacy(x, h)
        student = LargeStudent("cpu", state)
        with torch.no_grad():
            torch.testing.assert_close(student.model(x, h), expected, atol=0., rtol=0.)
        self.assertFalse(student.model.feedback.weight.any())
        self.assertTrue(set(ADDED).isdisjoint(state["model"]))
        self.assertEqual(list(student.validation.rows), state["metrics"])
        for name, p in student.aux.named_parameters():
            self.assertTrue(torch.equal(p, state["aux"][name]))
        for key in ("optimizer", "ppo"):
            optimizer = getattr(student, key)
            original = state[key]
            self.assertEqual(optimizer.param_groups[0]["lr"], original["param_groups"][0]["lr"])
            params = list(student.model.named_parameters())
            if key == "optimizer":
                params += list(student.aux.named_parameters())
            index = 0
            for name, p in params:
                if added(name):
                    self.assertNotIn(p, optimizer.state)
                    continue
                for value, tensor in original["state"][index].items():
                    self.assertTrue(torch.equal(optimizer.state[p][value], tensor), (key, name, value))
                index += 1
            self.assertEqual(index, len(original["state"]))

        data = next(batches(timeline(1, 16)[0].numpy(), "cpu", large=True))
        student.update(student.objective(data, None, 0.), .00008)
        self.assertTrue(student.model.feedback.weight.any())
        student.reinforce(student.model(x, h)[0].square().mean())
        restored = LargeStudent("cpu", student.state())
        for key in ("optimizer", "ppo"):
            opt = getattr(restored, key)
            self.assertEqual(opt.state[restored.model.actor.weight]["step"], 2.)
            for name in ADDED:
                self.assertEqual(opt.state[restored.model.get_parameter(name)]["step"], 1.)
        for p in restored.aux.parameters():
            self.assertEqual(restored.optimizer.state[p]["step"], 2.)
        with torch.no_grad():
            torch.testing.assert_close(restored.model(x, h, planning=True),
                                       student.model(x, h, planning=True), rtol=0., atol=0.)

    def test_versioned_export_keeps_both_controller_formats_strict(self):
        model, (x, h) = Policy(memory=False), observations()
        packet = model.export()
        self.assertEqual(packet["version"], 2)
        original = dict(packet, version=1, weights={k: v for k, v in packet["weights"].items()
                                                    if k not in ADDED})
        reader = Reader(packet)
        with torch.no_grad():
            raw, combined, plans = model(x, h, planning=True)
            model.feedback.weight.zero_()
            old = model(x, h)[0]
        self.assertFalse(torch.equal(raw, old))
        legacy_reader = Reader(original)
        for i, (v, history) in enumerate(zip(x.numpy(), h.numpy(), strict=True)):
            trace = {}
            _, hidden, actual = reader.trace(v, history, activity=trace)
            np.testing.assert_allclose(actual, raw[i].numpy(), atol=1e-5)
            np.testing.assert_allclose(trace["plan"], plans[i].sigmoid().numpy(), atol=1e-5)
            np.testing.assert_allclose(hidden, combined[i].numpy(), atol=1e-5)
            np.testing.assert_allclose(legacy_reader(v, history), old[i].numpy(), atol=1e-5)
        for invalid in (dict(original, version=2), dict(packet, version=1), dict(packet, version=3),
                        dict(original, version=True)):
            with self.assertRaises(ValueError):
                Reader(invalid)
        for key in ADDED:
            for broken in (np.array([0.], np.float32), np.full_like(packet["weights"][key], np.nan)):
                with self.assertRaises(ValueError):
                    Reader(dict(packet, weights={**packet["weights"], key: broken}))

    def test_replay_gradients_and_future_labels_stay_out_of_the_driver(self):
        rows, _, cars = timeline(1, 116)
        first = next(batches(rows.numpy(), "cpu", large=True))
        cars[10:18, 0, 16] = 1.
        cars[14:, 0, 17] = 1.
        rows[15:, 8] = 1100.
        changed = next(batches(rows.numpy(), "cpu", large=True))
        held = next(batches(rows.numpy(), "cpu", large=True, validation=True))
        target = changed.play[:, -intent.WIDTH-3:-3]
        torch.testing.assert_close(target, held.plans, equal_nan=True)
        torch.testing.assert_close(changed.play[:, -3:], held.previous[:, 5:], equal_nan=True)
        self.assertEqual(first.play[0, -intent.WIDTH-3+12], 0.)
        self.assertEqual(target[0, 12], 1.)
        student = LargeStudent("cpu")
        model = student.model
        with torch.no_grad():
            def decision(data):
                return model(data.x[:16], data.history[:16], planning=True)
            torch.testing.assert_close(first.x[:16], changed.x[:16], rtol=0., atol=0.)
            torch.testing.assert_close(first.history[:16], changed.history[:16], rtol=0., atol=0.)
            torch.testing.assert_close(decision(first), decision(changed), rtol=0., atol=0.)

        # Isolate the planning loss from the independent button-change weight.
        plain = changed._replace(play=changed.play[:, :-intent.WIDTH-3])
        no_prior = changed._replace(play=changed.play.clone())
        no_prior.play[:, -3:] = torch.nan
        with torch.no_grad():
            predicted = model(changed.x, changed.history, planning=True)[2]
            diff = student.objective(no_prior, None, 0.) - student.objective(plain, None, 0.)
            torch.testing.assert_close(diff, .55*intent.objective(predicted, target).mean())
            self.assertGreater(student.objective(changed, None, 0.), student.objective(no_prior, None, 0.))
        student.objective(changed, None, 0.).backward()
        for p in (model.plan.weight, model.feedback.weight, model.actor.weight,
                  model.input.weight, student.aux.weight):
            self.assertTrue(p.grad.isfinite().all() and p.grad.abs().sum() > 0.)
        # Decisions must also backpropagate into the planner without labels.
        grad, = torch.autograd.grad(model(changed.x[:8], changed.history[:8])[0][:, 1].sum(),
                                    model.plan.weight)
        self.assertGreater(grad.norm(), 0.)

    def test_only_aligned_press_and_release_labels_get_extra_weight(self):
        student = LargeStudent("cpu")
        x = torch.zeros(8, INPUTS)
        previous = torch.tensor([[i, i, i] for i in (0., 1., 0., 1., 0., 1., 0., 1.)])
        y = 1.-previous
        x[:, -12:-9] = previous
        x[2:4, -12:-9] = y[2:4]  # A contradictory substituted prior.
        y[4:6] = previous[4:6]   # A release held, then a press held.
        previous[6] = torch.nan
        y[7] = torch.nan
        x[1, 193] = 1.  # Midpoint sees the new command.
        result = student.button_weights(x, previous, y)
        torch.testing.assert_close(result[:2], torch.tensor([[2., 4., 3.], [2., 3., 2.]]))
        self.assertTrue(result[2:].eq(1.).all())
        x[0, -11] = 1.
        torch.testing.assert_close(student.button_weights(x, previous, y)[0], torch.tensor([2., 1., 3.]))

    def test_timing_and_calibration_respect_player_slot_cut_and_batch_boundary(self):
        class Predictions:
            plan = True

            def __call__(self, x, history, planning=False):
                raw = x.new_zeros(len(x), 14)
                raw[:, 10:13] = x[:, :3]-0.5
                return raw, None, x.new_zeros(len(x), intent.WIDTH)

        n, seats = 2060, 4
        x = torch.zeros(n, INPUTS)
        y = torch.zeros(n, 8)
        prior = torch.zeros_like(y)
        plans = torch.full((n, intent.WIDTH), torch.nan)
        plans[0, 0], plans[2050, 1] = 0., 1.
        # A delayed jump spans the 2048-row validation batch boundary.
        y[[2045, 2049], 5] = 1.
        prior[2049, 5] = x[2049, 0] = 1.
        x[2046, 0] = 1.  # A different player's false positive.
        y[6, 6] = x[6, 1] = 1.
        prior[10, 6] = 1.
        y[[14, 18], 7] = x[18, 2] = 1.
        prior[18, 7] = torch.nan  # Cut between packets prevents pairing.
        data = Validation(x, torch.zeros(n, 1), y, prior, plans, seats)
        accuracy = LargeAccuracy([[1.]*LargeAccuracy.legacy])
        row = accuracy.measure(Predictions(), data, torch.zeros(3))
        accuracy.rows.append(row.tolist())
        result = accuracy.result()["planning"]
        self.assertEqual(result["games"], 1)
        self.assertEqual(result["horizons"][0], dict(ms=100, count=2, brier=.25, base=.25))
        self.assertIsNone(result["horizons"][1]["brier"])
        self.assertEqual(result["timing"]["jump"], dict(presses=1, matched=0, predicted=1, late=1))
        self.assertEqual(result["timing"]["boost"], dict(presses=1, matched=1, predicted=1, late=0))
        self.assertEqual(result["timing"]["handbrake"], dict(presses=1, matched=0, predicted=0, late=0))
