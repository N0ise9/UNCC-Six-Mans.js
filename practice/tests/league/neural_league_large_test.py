"""End-to-end shape, sensor, actuator and export checks for the large policy."""
import unittest

import numpy as np
import torch

from gpu_observations import PADS
import league_large as large
import league_large_cpu as cpu
from league_replay_features import encode
from match_freedom import INPUTS, PRESSES, _parameters
from neural_field import _pads
from tests.league.neural_league_replay_features_test import game


class LargeDriverTest(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(137)
            self.model = large.Policy()
            self.x = encode(game(3)[0], "cpu")[0]
            self.past = torch.randn(len(self.x), *cpu.HISTORY)
        self.past[..., 31] = 1.

    def test_real_roster_masks_pad_layout_and_sensor_gradients(self):
        for size in (1, 2, 3):
            x = encode(game(size)[0], "cpu")[0].requires_grad_()
            present = [True, size >= 2, size == 3, True, size >= 2, size == 3]
            self.assertEqual(self.model._entities(x)[1].tolist(), [present]*len(x))
            self.assertTrue(self.model._pads(x)[1].all())
            pads = tuple((px, py, i >= 28, 0.) for i, (px, py) in enumerate(PADS))
            for i, seat in enumerate(x.detach().numpy()):
                token, valid = cpu._pad_tokens(seat)
                expected = _pads(pads, 1 if i < size else -1)
                np.testing.assert_allclose(token[:, :4].ravel(), expected)
                self.assertTrue(valid.all())
                # The synthetic kickoff's ball is at midfield.
                np.testing.assert_allclose(token[:, 7:9], token[:, :2], atol=1e-6)
            raw, _ = self.model(x, self.past[:len(x)])
            # Drive a real motor, checking every valid car, ball and pad timer.
            grad, = torch.autograd.grad(raw[:, 1].sum(), x)
            actual = grad[:, cpu.ENTITIES].abs().sum(2) > 0.
            self.assertEqual(actual.tolist(), [present]*len(x))
            self.assertTrue(grad[:, cpu.PAD_START+3:cpu.PAD_STOP:4].ne(0).all())

    def test_masked_rows_are_inert_and_role_equivalent_cars_can_swap(self):
        x, past = self.x, self.past
        x[:, cpu.ENTITIES[3, cpu.DEMO]] = 1.
        x[:, cpu.PAD_START+2] = 0.
        past[:, :12, 31] = 0.
        reference = self.model(x, past)[0]
        changed = x.clone()
        changed[:, cpu.ENTITIES[3, :10]] = 5.
        changed[:, cpu.ENTITIES[[1, 2]]] = x[:, cpu.ENTITIES[[2, 1]]]
        changed[:, cpu.PAD_START] = 3.
        past[:, :12, :31] = -4.
        torch.testing.assert_close(self.model(changed, past)[0], reference)
        reader = cpu.Policy(self.model.export())
        actual = reader(changed[0].numpy(), past[0].numpy())
        np.testing.assert_allclose(actual, reference[0].detach().numpy(), atol=2e-6)

    def test_motion_order_every_tick_and_driving_gradients(self):
        # Exercise all legacy paths in isolation. A fresh memory branch has
        # a deliberately zero output until its first optimization step.
        self.model = large.Policy(memory=False)
        past = self.past.requires_grad_()
        raw, hidden = self.model(self.x, past)
        self.assertEqual(tuple(hidden.shape), (6, 512))
        self.assertFalse(torch.allclose(raw, self.model(self.x, past.flip(1))[0]))
        torch.testing.assert_close(raw[0], self.model(self.x[:1], past[:1])[0][0])
        actor = [(k, v) for k, v in self.model.named_parameters() if not k.startswith("critic.")]
        self.assertGreater(sum(v.numel() for _, v in actor), 4_000_000)
        raw[:, :13].square().mean().backward()
        for name, parameter in actor:
            self.assertTrue(parameter.grad.isfinite().all() and parameter.grad.any(), name)
        self.assertTrue(past.grad[..., :31].abs().sum(-1).gt(0.).all())
        self.model.zero_grad(set_to_none=True)
        self.model(self.x, self.past)[0][:, 13].sum().backward()
        for name, parameter in actor:
            self.assertTrue(parameter.grad is None or not parameter.grad.any(), name)

    @torch.no_grad()
    def test_all_button_combinations_and_five_fine_or_full_axes(self):
        model = self.model
        model.actor.weight.zero_()
        model.condition.weight.zero_()
        targets = torch.tensor([[-1., 1., -.3, .125, -.0625],
                                [1., -1., 1., -1., 1.],
                                [.01, -.02, -1., 1., -1.]])
        desired = targets[torch.arange(8) % len(targets)]
        model.condition.bias.copy_(torch.atanh(desired/1.1).flatten())
        for i in range(8):
            pressed = (cpu.BITS & i) != 0
            model.actor.bias[10:13] = torch.tensor(np.where(pressed, 8., -8.))
            raw, hidden = model(self.x, self.past)
            buttons = torch.tensor(pressed).expand(len(raw), -1)
            torch.testing.assert_close(model.actions(hidden, buttons), raw[:, :5])
            reader = cpu.Policy(model.export())
            out = reader(self.x[0].numpy(), self.past[0].numpy())
            mean, _, logits = _parameters(out, np.tanh)
            np.testing.assert_array_equal(logits+PRESSES >= 0., pressed)
            np.testing.assert_allclose(mean, desired[i].numpy(), atol=2e-7)

    def _parity(self, device):
        self.past[0] = 0.
        self.x[0] = 0.
        model = self.model.to(device)
        x, history = self.x.to(device), self.past.to(device)
        opt = torch.optim.AdamW(model.parameters())
        for step in range(2):
            raw, hidden, first = model(x, history, inspect=True)
            reader = cpu.Policy(model.export())
            for i in range(len(x)):
                actual = reader.trace(self.x[i].numpy(), self.past[i].numpy())
                for a, b in zip(actual, (first, hidden, raw)):
                    np.testing.assert_allclose(a, b[i].detach().cpu().numpy(), atol=8e-6, rtol=1e-5)
            if not step:
                raw.square().mean().backward()
                opt.step()

    def test_numpy_inference_before_and_after_learning(self):
        self._parity("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_inference_before_and_after_learning(self):
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        torch.set_float32_matmul_precision("highest")
        self._parity("cuda")

    def test_hard_failures_on_corrupt_packets_and_bad_shapes(self):
        packet = self.model.export()
        reader = cpu.Policy(packet)
        packet["weights"]["actor.bias"][0] = np.nan
        self.assertTrue(np.isfinite(reader.w["actor.bias"]).all())
        self.assertFalse(reader.w["actor.bias"].flags.writeable)
        for bad in (packet, dict(packet, name="joint"), dict(packet, weights={})):
            with self.assertRaises(ValueError):
                cpu.Policy(bad)
        with self.assertRaises(ValueError):
            self.model(self.x, self.past[:, :6])
        with self.assertRaises(ValueError):
            reader(np.zeros(INPUTS, np.float32), np.zeros((6, 32), np.float32))
        with self.assertRaises(ValueError):
            reader(np.full(INPUTS, np.nan, np.float32), self.past[0].numpy())


if __name__ == "__main__":
    unittest.main()
