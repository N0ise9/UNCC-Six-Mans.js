"""Controlled rival response labels, supervision and CPU observer parity."""
from copy import deepcopy
from unittest import TestCase

import numpy as np
import torch
import torch.nn.functional as F

from league_planner import Planner
import league_planner_cpu as cpu
from league_world_cars import response_loss, response_metrics
from league_world_data import Samples
from league_memory import SHAPE
from tests.league.neural_league_world_cars_test import timeline


def matched(copies=4):
    _, _, source = timeline(3)
    x = source.x[:1].repeat(copies, 1)
    actions = torch.zeros(copies, 6, 8)
    actions[:, :, 1] = torch.linspace(-1., 1., copies)[:, None]
    batch = Samples(x, torch.zeros(copies, *SHAPE), actions,
                    torch.zeros(copies, 3, 13), torch.zeros(copies, 3, dtype=torch.long))
    cars = torch.zeros(copies, 5, 3, 3)
    cars[:, 2, 1, 0] = 100.*torch.arange(copies)
    return batch, cars


class RivalResponses(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.random.default_generator.manual_seed(8419)

    def test_only_same_origin_rivals_with_distinct_commands_and_valid_endpoints(self):
        batch, cars = matched()
        cars[:, :2, :, 0] = 300.*torch.arange(4)[:, None, None]  # allies
        cars[:, 2, 0, 0] = 30.*torch.arange(4)  # small separations
        cars[:, 2, 2] = torch.nan  # late cut
        expected = torch.tensor([[0.]*4, [6., 6., 0., 1000.], [0.]*4])
        torch.testing.assert_close(response_metrics(cars, cars, batch, 4), expected)
        swapped = response_metrics(-cars, cars, batch, 4)
        self.assertEqual(swapped[1].tolist(), [6., 0., 2000., 1000.])
        tied = response_metrics(torch.zeros_like(cars), cars, batch, 4)
        self.assertEqual(tied[1].tolist(), [6., 3., 1000., 1000.])
        cars[2, 2, 1, 2] = torch.nan
        batch.actions[0] = batch.actions[1]
        self.assertEqual(response_metrics(cars, cars, batch, 4)[1, 0], 2)
        batch.actions[3, 0, 2] = torch.nan
        self.assertFalse(response_metrics(cars, cars, batch, 4).any())

    def test_group_boundaries_and_changed_states_or_memory_are_never_compared(self):
        batch, cars = matched(8)
        self.assertEqual(response_metrics(cars, cars, batch, 4)[1, 0], 12)
        batch.x[0, 0] += 1.
        self.assertEqual(response_metrics(cars, cars, batch, 4)[1, 0], 6)
        batch.past[-1, 0, 0] += 1.
        self.assertEqual(response_loss(cars, cars, batch, 4), 0.)
        self.assertFalse(response_metrics(cars, cars, batch, 4).any())
        with self.assertRaises(ValueError):
            response_metrics(cars, cars, batch, 3)

    def test_gradient_teaches_only_changes_even_when_rivals_ignore_a_move(self):
        batch, cars = matched()
        guess = torch.zeros_like(cars)
        guess[0, 4, 0, 1] = 80.  # spurious response
        guess.requires_grad_()
        cars[2, 2, 1] = torch.nan
        cars[:, :2, 2, 1] = torch.arange(4.)[:, None]
        loss = response_loss(guess, cars, batch, 4)
        loss.backward()
        self.assertTrue(guess.grad.isfinite().all())
        self.assertFalse(guess.grad[:, :2].any())
        self.assertGreater(guess.grad[0, 4, 0, 1], 0.)
        self.assertLess(guess.grad[-1, 2, 1, 0], 0.)
        self.assertFalse(guess.grad[2, 2, 1].any())
        # A common tracking error is supervised separately and cancels here.
        torch.testing.assert_close(guess.grad.sum(0), torch.zeros_like(guess[0]))
        self.assertEqual(response_loss(guess+100., cars, batch, 4), loss)

    def test_measured_alternatives_fit_and_validation_does_not_change_weights(self):
        p = Planner("cpu")
        batch, cars = matched()
        hidden = torch.zeros(4, 512)
        output = batch.motion, torch.zeros(4, 3, 4)
        cars[:] = p.model.cars(batch.x, hidden, batch.actions)[2]
        cars[:, 2, 1, 0] += 300.*batch.actions[:, 0, 1]
        for _ in range(50):
            p.learn(batch, hidden, output, cars, grouped=True, paired=True, imitate=False)
        before = deepcopy(p.model.state_dict())
        test, targets = matched(8)
        p.validate_responses(test, torch.zeros(8, 512), targets, copies=8)
        row = p.report()["responses"][1]
        # The reactive reference's six commands are unknown at decision time.
        self.assertEqual(row["pairs"], 21)
        self.assertEqual(row["correct"], 21)
        self.assertLess(row["error"], row["base"])
        for key, value in p.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))
        state = p.state()
        self.assertEqual(Planner("cpu", state).report(), p.report())
        state.pop("responses")
        self.assertIsNone(Planner("cpu", state).report()["responses"][1]["error"])

    def test_lan_trace_matches_each_hidden_layer_for_each_play(self):
        p = Planner("cpu")
        x, _, actions, motion, _ = matched(8)[0]
        model, hidden = p.model, torch.zeros(8, 512)
        driver, logits = actions[:, 0], torch.zeros(8, 3, 4)
        layers = {}
        for key in ("generate", "quality", "errors", "cars.scene", "cars.player", "cars.mix"):
            module = model.get_submodule(key if key.startswith("cars.") else key+".0")
            def hook(_, _inputs, y, key=key):
                layers[key] = F.silu(y).detach().numpy()
            self.addCleanup(module.register_forward_hook(hook).remove)
        model.commands(x, hidden)
        model.forecast(x, hidden, driver, actions, (motion, logits))
        trace = {}
        weights = {k: v.numpy() for k, v in model.state_dict().items()}
        cpu.generate(weights, x.numpy(), hidden.numpy(), trace=trace)
        cpu.forecast(weights, *(t.numpy() for t in (x, hidden, driver, actions, motion, logits)), trace=trace)
        self.assertEqual(set(trace), set(layers))
        for key in layers:
            np.testing.assert_allclose(trace[key], layers[key], atol=2e-6)
