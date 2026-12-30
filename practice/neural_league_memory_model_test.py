"""Regression checks for causal memory, checkpoint upgrades and LAN inference."""
from unittest import TestCase, skipUnless

import numpy as np
import torch

from league_large import Policy
from league_large_cpu import EXTENDED_HISTORY, HISTORY, Policy as Reader
from league_large_lessons import LargeStudent
from match_freedom import INPUTS


def samples():
    x = torch.randn(6, INPUTS)*.2
    h = torch.randn(len(x), *EXTENDED_HISTORY)*.25
    h[..., -1] = 1.
    h[0, :, -1] = 0.
    h[1, -2:, -1] = 0.
    h[2, -1, -1] = .003
    return x, h


class ExtendedPolicy(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(871)

    def test_v2_upgrade_preserves_actions_critic_and_optimizer_moments(self):
        # A v2 checkpoint includes the planner and the auxiliary imitation
        # head, whose optimizer IDs must move when the new layers are added.
        old = Policy(memory=False)
        saved = LargeStudent("cpu").state()
        aux = torch.nn.Linear(old.width, len(saved["aux"]["bias"]))
        for key, kind in (("optimizer", torch.optim.AdamW), ("ppo", torch.optim.Adam)):
            params = list(old.parameters())
            if key == "optimizer":
                params += list(aux.parameters())
            opt = kind(params, lr=.000012)
            for i, p in enumerate(params):
                p.grad = torch.full_like(p, .003*(i+1))
            opt.step()
            saved[key] = opt.state_dict()
        x, h = samples()
        saved.update(model=old.state_dict(), aux=aux.state_dict())
        learner = LargeStudent("cpu", saved)
        with torch.no_grad():
            expected = old(x, h[:, :32], planning=True)
            torch.testing.assert_close(old(x, h, planning=True), expected, atol=0., rtol=0.)
            torch.testing.assert_close(learner.model(x, h, planning=True), expected, atol=0., rtol=0.)
        self.assertFalse(learner.model.memory_pool.weight.any())
        self.assertTrue(all(not k.startswith("memory") for k in saved["model"]))
        for key in ("optimizer", "ppo"):
            opt = getattr(learner, key)
            params = list(learner.model.named_parameters())
            if key == "optimizer":
                params += list(learner.aux.named_parameters())
            self.assertEqual(opt.param_groups[0]["lr"], .000012)
            index = 0
            for name, parameter in params:
                if name.startswith("memory"):
                    self.assertNotIn(parameter, opt.state)
                    continue
                torch.testing.assert_close(opt.state[parameter], saved[key]["state"][index], atol=0., rtol=0.)
                index += 1
            self.assertEqual(index, len(saved[key]["state"]))
        learner.update(learner.model(x, h)[0].square().mean(), .000012)
        learner.reinforce(learner.model(x, h)[0].square().mean())
        resumed = LargeStudent("cpu", learner.state())
        torch.testing.assert_close(resumed.model(x, h), learner.model(x, h), atol=0., rtol=0.)
        for key in ("optimizer", "ppo"):
            opt = getattr(resumed, key)
            self.assertEqual(opt.state[resumed.model.actor.weight]["step"], 2.)
            self.assertEqual(opt.state[resumed.model.memory_pool.weight]["step"], 1.)

    def test_neutral_first_step_followed_by_learnable_attention_and_masks(self):
        model = Policy()
        x, h = samples()
        h.requires_grad_()
        raw, _ = model(x, h)
        raw[:, 1].sum().backward()
        self.assertTrue(model.memory_pool.weight.grad.any())
        self.assertFalse(model.memory.weight.grad.any())
        self.assertFalse(h.grad[:, 32:].any())
        with torch.no_grad():
            model.memory_pool.weight.add_(model.memory_pool.weight.grad, alpha=-.1)
        model.zero_grad(set_to_none=True)
        h.grad = None
        output = model(x, h)[0]
        self.assertFalse(torch.equal(output, raw))
        output[:, 1].sum().backward()
        for name, p in model.named_parameters():
            if name.startswith("memory"):
                self.assertTrue(p.grad.isfinite().all() and p.grad.any(), name)
        valid = h[:, 32:, -1] > 0.
        self.assertTrue(torch.equal(h.grad[:, 32:, :-1].abs().sum(-1) > 0., valid))
        alternate = h.detach().clone()
        alternate[:, 32:, :-1][~valid] = 9.
        torch.testing.assert_close(model(x, alternate)[0], output, atol=0., rtol=0.)
        alternate[:, 32:, -1] = 0.
        torch.testing.assert_close(model(x, alternate), model(x, h[:, :32]), atol=0., rtol=0.)
        # A temporal summary for a whole match and one for a short play
        # have separate learned identifiers, even for the same feature set.
        alternate[:, 32:] = h[:, 32:].detach().flip(1)
        self.assertFalse(torch.equal(model(x, alternate)[0][3:], output[3:]))

    @torch.no_grad()
    def parity(self, device):
        model = Policy().to(device)
        model.memory_pool.weight.normal_(std=.04)
        x, h = samples()
        trace = {}
        raw, hidden, first = model(x.to(device), h.to(device), inspect=True, activity=trace)
        packet = model.export()
        self.assertEqual(packet["version"], 3)
        reader = Reader(packet)
        self.assertEqual(reader.history_shape, EXTENDED_HISTORY)
        self.assertEqual(trace["history"].shape[1:], HISTORY)
        self.assertEqual(len(trace["pools"]), 4)
        self.assertFalse(trace["memoryDelta"][0].any())
        self.assertFalse(trace["pools"][-1][0][0].any())
        for i, (v, past) in enumerate(zip(x.numpy(), h.numpy(), strict=True)):
            info = {}
            result = reader.trace(v, past, activity=info)
            for cpu, target in zip(result, (first, hidden, raw), strict=True):
                np.testing.assert_allclose(cpu, target[i].cpu().numpy(), atol=1e-5, rtol=1e-5)
            for k in ("memory", "memoryQuery", "memoryContext", "memoryDelta"):
                np.testing.assert_allclose(info[k], trace[k][i].cpu().numpy(), atol=1e-5, rtol=1e-5)
            for cpu, tensor in zip(info["pools"][-1], trace["pools"][-1], strict=True):
                np.testing.assert_allclose(cpu, tensor[i].cpu().numpy(), atol=1e-5, rtol=1e-5)

    def test_numpy_parity_and_activity(self):
        self.parity("cpu")

    @skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_parity_and_activity(self):
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        torch.set_float32_matmul_precision("highest")
        self.parity("cuda")

    def test_incomplete_packets_and_damaged_training_state_are_rejected(self):
        student = LargeStudent("cpu")
        packet = student.model.export()
        weights = packet["weights"]
        with self.assertRaises(ValueError):
            Reader(dict(packet, version=2))
        for bad in (np.zeros((4, 32), np.float32), np.full_like(weights["memory.weight"], np.nan)):
            with self.assertRaises(ValueError):
                Reader(dict(packet, weights={**weights, "memory.weight": bad}))
        for missing in ("memory_pool.weight", "memory.bias", "plan.weight"):
            state = student.state()
            state["model"].pop(missing)
            with self.assertRaises(ValueError):
                LargeStudent("cpu", state)
