"""Proposal labels must compare the driver to the same reset in all four copies."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from gpu_fields import LIBRARY
from league_design_sim import Practice, Step
from league_large_lessons import LargeStudent
from league_large_play import Handover
from league_memory import SHAPE
from league_shadow_check import train_pairs
from match_freedom import INPUTS
from tests.league.neural_league_branches_test import populate, source
from tests.league.neural_league_shadow_check_test import CPUPractice, Driver


class TrainingPairs(TestCase):
    def test_prefixes_labels_and_training_stream(self):
        for mode in (1, 2, 3):
            with self.subTest(mode=mode):
                self._exercise(mode)

    def _exercise(self, mode):
        cars = mode*2
        sim = CPUPractice()
        student = SimpleNamespace(model=Driver(), bias=torch.tensor([.25, 0., -.5]))
        actors = (0, cars-1)
        info = SimpleNamespace(actors=actors, mode=mode)
        # Deliberately disagree in unused copies. All must start from copy zero.
        state = torch.arange(8.)[:, None]
        seats = state*cars+torch.arange(cars)
        prior = seats.reshape(-1, 1, 1).expand(-1, *SHAPE)
        previous = seats[..., None].expand(-1, -1, 8)
        handover = SimpleNamespace(prepared=((state, state+1.), info), seats=lambda: (prior, previous))
        origins = torch.arange(2).repeat_interleave(4)*4
        ids = torch.arange(8).view(2, 4)*cars+torch.tensor(actors)[:, None]
        controls, calls = [], []

        def load(reset, clock, seed, commands, history):
            torch.testing.assert_close(reset, state[origins])
            torch.testing.assert_close(clock, state[origins]+1.)
            torch.testing.assert_close(commands, previous[origins])
            torch.testing.assert_close(history, prior.reshape(8, cars, *SHAPE)[origins].flatten(0, 1))

        def advance(act, history, n, tick, trace):
            self.assertEqual(n, 8)
            x = torch.zeros(n, cars, INPUTS)
            x[..., 0] = seats[origins]
            factor = torch.arange(8*cars).reshape(n, cars)/100.
            x[..., 1] = 2*tick*factor
            a, p, v = act(x)
            mid = x.clone()
            mid[..., 1] += factor
            b, _, _ = act(mid)
            controls.extend((a.flatten(0, 1), b.flatten(0, 1)))
            active = torch.ones(8*cars, dtype=torch.bool)
            terminal = ~active
            earned = torch.full((8*cars,), 200.)
            earned[ids] = torch.tensor([[1., -1., 2., 3.], [0., 1., -4., 0.]])
            terminal[ids[0, 1]] = tick == 0
            terminal[ids[0, 2]] = tick == 3
            active[ids[0, 3]] = tick != 1
            earned[ids[1, 3]] = .25 if tick == 29 else 0.
            return Step(x.flatten(0, 1), mid, history, a, b, p, v, earned, active, active, terminal)

        def propose(x, hidden, action):
            self.assertFalse(torch.is_grad_enabled())
            calls.append(1)
            commands = torch.rand(2, 3, 6, 8)
            commands[..., 5:] = (commands[..., 5:] > .5).float()
            return commands.requires_grad_(True)

        sim.pool[mode] = SimpleNamespace(f=SimpleNamespace(n=64), load=load, advance=advance,
                                         live=torch.ones(64, dtype=torch.bool))
        before = torch.get_rng_state()
        result = train_pairs(sim, student, handover, 5512, propose)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertFalse(any(v.requires_grad for v in result))
        x, hidden, action, commands, returns = result
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(controls), 60)
        start = ids[:, 0].float()
        torch.testing.assert_close(x[:, 0], start)
        torch.testing.assert_close(hidden, start[:, None].expand(2, 512))
        ordinary = torch.tensor([1., -1., 0., 0., 0., 1., 1., 0.])
        torch.testing.assert_close(action, ordinary.repeat(2, 1))
        torch.testing.assert_close(returns, torch.tensor([[30., -1., 8., 3.], [0., 30., -120., .25]]))
        for slot, value in enumerate(controls):
            expected = ordinary.repeat(8*cars, 1)
            expected[:, 2] = (1.1*torch.tanh(slot*torch.arange(8*cars)/100.)).clamp(-1., 1.)
            if slot < 6:
                expected[ids[:, 1:]] = commands[:, :, slot]
            torch.testing.assert_close(value, expected)
        torch.testing.assert_close(state[:, 0], torch.arange(8.))

        def invalid(x, hidden, action):
            return torch.rand(2, 3, 6, 8)

        with self.assertRaisesRegex(ValueError, "Invalid proposed controls"):
            train_pairs(sim, student, handover, 178, invalid)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_empty_handover_has_no_label(self):
        self.assertIsNone(train_pairs(None, None, SimpleNamespace(prepared=None), 77, None))

    @skipUnless(torch.cuda.is_available() and LIBRARY.is_file(), "Requires GPU simulator")
    def test_gpu_training_pairs_keep_driver_and_random_stream_intact(self):
        student, sim = LargeStudent("cuda"), Practice()
        self.addCleanup(sim.close)
        frames, cars = source(2)
        populate(cars, "air")
        handover = Handover(frames, 465, student.bias.device, "alternatives", None)
        handover.collect(torch.zeros(4*len(frames), *SHAPE, device="cuda"),
                         torch.zeros(4*len(frames), INPUTS, device="cuda"), 0)

        def propose(x, hidden, action):
            commands = action[:, None, None].repeat(1, 3, 6, 1)
            commands[:, 0, :, 1] = torch.rand(len(x), 6, device=x.device)
            commands[:, 1:, :, 5] = 1.-commands[:, 1:, :, 5]
            return commands

        before = student.model.input.weight.detach().clone()
        rng = torch.cuda.get_rng_state()
        result = train_pairs(sim, student, handover, 17821, propose)
        self.assertTrue(all(v.is_cuda and not v.requires_grad for v in result))
        self.assertEqual([tuple(v.shape) for v in result], [
            (16, INPUTS), (16, 512), (16, 8), (16, 3, 6, 8), (16, 4)])
        # Identical candidate commands must have identical outcomes.
        torch.testing.assert_close(result[-1][:, 2], result[-1][:, 3])
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertTrue(torch.equal(before, student.model.input.weight))
        self.assertIsNone(sim.pool[2].action_graph)
        self.assertFalse(student.ppo.state)
