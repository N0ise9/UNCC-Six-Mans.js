"""Frozen evaluator parity, including padding, close actions and graph reuse."""
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from neural_eval_cuda import EvalCuda
from neural_features import DEMOLISHED, INPUTS, PRESENT
from neural_model import Agent


class AvailabilityTests(TestCase):
    def test_unavailable_before_stream_creation(self):
        with patch("torch.cuda.is_available", return_value=False), patch("torch.cuda.Stream") as stream:
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                EvalCuda()
            stream.assert_not_called()


class _Drift(Agent):
    """Change a close decision on CUDA only, or simulate a broken graph."""
    def __init__(self, drift):
        super().__init__()
        self.drift = drift

    def action_logits(self, x):
        logits = x.new_zeros((len(x), 8, 3))
        logits[..., 0] = 1.
        logits[:, 1, 1] = x[:, 0] + (self.drift if x.is_cuda else 0.)
        return logits


@skipUnless(torch.cuda.is_available(), "CUDA required")
class EvalCudaTests(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[torch.cuda.current_device()]))
        torch.random.default_generator.manual_seed(942)
        self.helper = EvalCuda()

    def test_replay_matches_cpu_across_sizes_and_policies_without_changing_state(self):
        models = [Agent().eval(), Agent().eval()]
        with torch.no_grad():
            for agent in models:
                agent.context.merge.weight.normal_(0, .1)
                agent.actor.weight.mul_(150)
        rows = torch.randn((24, INPUTS))
        rows[:, PRESENT] = 1
        rows[:, DEMOLISHED] = 0
        before = {key: value.clone() for key, value in models[0].state_dict().items()}
        cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
        sizes = [3, 24, 1, 4, 2, 19, 3, 24]
        saved = []
        for i, n in enumerate(sizes):
            x = rows.roll(i, 0)[:n]
            for agent in models:
                with torch.no_grad():
                    expected = agent.action_logits(x).argmax(-1)
                actual = self.helper.actions(agent, x)
                self.assertEqual((actual.device.type, actual.dtype), ("cpu", torch.long))
                saved.append((expected, actual))
        # Old results must still be valid after the pinned buffers are reused.
        for expected, actual in saved:
            self.assertTrue(torch.equal(expected, actual))
        self.assertFalse(torch.equal(saved[0][0], saved[1][0]))
        self.assertEqual(len(self.helper._graphs), 4)
        self.assertEqual(self.helper.calls, len(sizes) * 2)
        self.assertEqual(self.helper.rows, sum(sizes) * 2)
        self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
        self.assertTrue(torch.equal(cuda, torch.cuda.get_rng_state()))
        self.assertFalse(models[0].training)
        for key, value in models[0].state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))

    def test_rechecks_only_uncertain_rows_after_first_batch(self):
        agent = _Drift(.0005).eval()
        x = torch.zeros((5, INPUTS))
        x[:, 0] = torch.tensor([0., 1., .9999, 1.1, .9])
        for count in (5, 7):
            actual = self.helper.actions(agent, x)
            self.assertEqual(actual[:, 1].tolist(), [0, 0, 0, 1, 0])
            self.assertEqual(self.helper.rechecks, count)

    def test_rejects_bad_capture_before_caching_even_if_argmax_matches(self):
        with self.assertRaisesRegex(RuntimeError, "disagree"):
            self.helper.actions(_Drift(.4).eval(), torch.zeros(2, INPUTS))
        self.assertFalse(self.helper._graphs)
        self.assertEqual(self.helper.calls, 0)

    def test_rejects_nonfinite_replay(self):
        agent = _Drift(0.).eval()
        x = torch.zeros(2, INPUTS)
        self.helper.actions(agent, x)
        x[0, 0] = torch.nan
        with self.assertRaisesRegex(RuntimeError, "Non-finite"):
            self.helper.actions(agent, x)
        self.assertEqual(self.helper.calls, 1)

    def test_evicts_least_recently_used_graph(self):
        models = [_Drift(0.).eval() for _ in range(9)]
        x = torch.zeros(1, INPUTS)
        for agent in models[:8]:
            self.helper.actions(agent, x)
        self.helper.actions(models[0], x)
        self.helper.actions(models[8], x)
        self.assertEqual(len(self.helper._graphs), 8)
        self.assertIn((models[0], 3), self.helper._graphs)
        self.assertNotIn((models[1], 3), self.helper._graphs)

    def test_rejects_invalid_inputs_before_capture(self):
        agent = Agent()
        for x in (torch.zeros(0, INPUTS), torch.zeros(25, INPUTS), torch.zeros(3, INPUTS-1),
                  torch.zeros(3, INPUTS).double(), torch.zeros(INPUTS)):
            with self.assertRaises(ValueError):
                self.helper.actions(agent, x)
        with self.assertRaises(RuntimeError):
            self.helper.actions(agent, torch.zeros(2, INPUTS))
        with patch("torch.get_float32_matmul_precision", return_value="high"):
            with self.assertRaises(RuntimeError):
                self.helper.actions(agent.eval(), torch.zeros(2, INPUTS))
        self.assertFalse(self.helper._graphs)
