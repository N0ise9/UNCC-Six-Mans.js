"""No policy or exploration changes when replay handovers use captured actions."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import MagicMock, Mock, patch

import torch

from gpu_fields import LIBRARY
import league_design_sim as sim
from league_large_lessons import LargeStudent
from tests.league.neural_league_design_sim_fast_test import scenes


class SamplerTest(TestCase):
    def test_no_capture_for_extra_arenas_cpu_or_multi_policy_batches(self):
        batch = sim._Rollout.__new__(sim._Rollout)
        batch.f = SimpleNamespace(n=64, c=2)
        batch.graphs = True
        batch.action_graph = None
        history = torch.zeros(128, 32, 32)
        with patch.object(sim, "_ActionGraph") as capture:
            self.assertIsNone(batch.sampler({"large": None}, history[:126]))
            self.assertIsNone(batch.sampler({"large": None}, history))
            self.assertIsNone(batch.sampler({"large": None, "joint": None}, history))
            capture.assert_not_called()

    def test_sample_outputs_survive_the_next_invocation(self):
        graph = sim._ActionGraph.__new__(sim._ActionGraph)
        graph.x = torch.zeros(8, 7)
        graph.history = torch.zeros(8, 2, 5)
        graph.output = graph.x, graph.history[:, 0, 1], graph.x[:, 6]
        graph.graph = Mock()
        a = graph.sample(graph.x+1, graph.history+2)
        b = graph.sample(torch.full_like(graph.x, 3.), torch.full_like(graph.history, 4.))
        self.assertTrue(a[0].eq(1.).all() and a[1].eq(2.).all() and a[2].eq(1.).all())
        self.assertTrue(b[0].eq(3.).all() and b[1].eq(4.).all() and b[2].eq(3.).all())

    def test_partial_seat_graphs_are_bounded_and_require_free_memory(self):
        batch = sim._Rollout.__new__(sim._Rollout)
        batch.f = SimpleNamespace(n=64, c=2)
        batch.graphs, batch.action_graph = True, None
        batch.x = torch.zeros(64, 2, 7)
        students = {"large": SimpleNamespace(model=SimpleNamespace(name="large"), capture=True)}
        history = MagicMock(is_cuda=True, device="cuda")
        tails = {}
        def graph(n):
            history.__len__.return_value = n
            return batch.sampler(students, history, tails)
        with patch.object(torch.cuda, "mem_get_info", return_value=(6*2**30, 16*2**30)) as memory, \
                patch.object(sim, "_ActionGraph", side_effect=lambda *args: Mock()) as capture:
            first = graph(8)
            self.assertEqual(capture.call_args.args[1].shape, (8, 7))
            graph(16)
            graph(24)
            self.assertIs(graph(8), first)
            graph(32)
            self.assertEqual(list(tails), [24, 8, 32])
            memory.return_value = (2*2**30, 16*2**30)
            self.assertIsNone(graph(64))
            self.assertIsNone(graph(130))
            self.assertEqual(capture.call_count, 4)
            self.assertIsNone(batch.action_graph)

    def test_low_memory_and_capture_failure_leave_eager_path(self):
        batch = sim._Rollout.__new__(sim._Rollout)
        batch.f = SimpleNamespace(n=64, c=2)
        batch.graphs = True
        batch.action_graph = None
        batch.x = torch.zeros(64, 2, 7)
        students = {"large": SimpleNamespace(model=SimpleNamespace(name="large"), capture=True)}
        history = MagicMock(is_cuda=True, device="cuda")
        history.__len__.return_value = 128
        with patch.object(torch.cuda, "mem_get_info", return_value=(1000, 2000)) as memory, \
                patch.object(sim, "_ActionGraph", side_effect=RuntimeError("no graph")) as capture:
            self.assertIsNone(batch.sampler(students, history))
            capture.assert_not_called()
            memory.return_value = (5*2**30, 16*2**30)
            with self.assertWarnsRegex(UserWarning, "eager handover"):
                self.assertIsNone(batch.sampler(students, history))
            self.assertIsNone(batch.sampler(students, history))
            capture.assert_called_once()


@skipUnless(torch.cuda.is_available() and LIBRARY.is_file(), "Native CUDA physics required")
class HandoverTest(TestCase):
    @torch.no_grad()
    def test_main_midpoint_reuse_tail_and_weight_updates(self):
        torch.manual_seed(814)
        fast, slow = sim.Practice(), sim.Practice(graphs=False)
        self.addCleanup(fast.close)
        self.addCleanup(slow.close)
        student = LargeStudent("cuda")
        students = {"large": student}

        def compare(size, count):
            initial = scenes(size, count, 46)
            self.assertEqual(len(initial[0]), count)
            rng = torch.cuda.get_rng_state()
            reference, ends = slow.play(students, size, initial, 216, 5)
            after = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(rng)
            # The first field starts with an uncontested goal for blue.
            # The other fields must continue after its seats become inactive.
            ledger = []
            trace = SimpleNamespace(before=lambda *_: None,
                                    after=lambda _, score, final: ledger.append(score.credits[:count].clone()))
            rows, actual = fast.play(students, size, initial, 216, 5, trace)
            credits = torch.stack(ledger)
            torch.testing.assert_close(credits.sum(-1).flatten(1), torch.stack([row.earned for row in rows]))
            # The replay starts at 1-2. Blue equalizes, Orange loses the lead.
            torch.testing.assert_close(initial[1][0, 1:], credits.new_tensor([1., 2.]))
            expected = credits.new_tensor([5., -6.]).repeat_interleave(size)
            torch.testing.assert_close(credits[:, 0, :, 0].sum(0), expected)
            self.assertFalse(rows[-1].active[:2*size].any())
            self.assertTrue(rows[-1].active[2*size:].all())
            self.assertTrue(torch.equal(after, torch.cuda.get_rng_state()))
            for a, b in zip(reference, rows, strict=True):
                torch.testing.assert_close(a, b, atol=0., rtol=0.)
            torch.testing.assert_close(ends["large"][1], actual["large"][1], atol=0., rtol=0.)
            return fast.pool[size].action_graph

        first = compare(1, 64)
        self.assertTrue(first)
        self.assertIs(compare(1, 11), first)
        partial = fast.tails[22]
        self.assertEqual(partial.x.shape[0], 22)
        student.model.actor.bias.add_(.05)
        compare(1, 11)
        self.assertIs(fast.tails[22], partial)
        self.assertIs(compare(1, 64), first)
        student.model.actor.bias = torch.nn.Parameter(student.model.actor.bias.clone()+.02)
        compare(1, 11)
        self.assertIsNot(fast.tails[22], partial)
        self.assertIsNot(compare(1, 64), first)
        for size in (2, 3):
            self.assertTrue(compare(size, 64))
            compare(size, 48)
        fast.close()
        self.assertFalse(fast.tails)
