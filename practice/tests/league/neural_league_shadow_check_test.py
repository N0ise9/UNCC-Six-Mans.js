"""Verify isolated, paired comparisons on CPU and the real GPU simulator."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from gpu_fields import LIBRARY
from league_design_sim import Practice, Step
from league_large_lessons import LargeStudent
from league_large_play import Handover
from league_memory import SHAPE
from league_shadow_check import evaluate
from match_freedom import INPUTS
from tests.league.neural_league_branches_test import populate, source


class CPUPractice(Practice):
    """Use the ordinary rollout loop with a scripted physics step."""
    def play(self, students, size, initial, seed, ticks, **kwargs):
        return self._play(students, size, initial, seed, ticks, None, **kwargs)


class Driver:
    history_shape = SHAPE

    def __call__(self, x, history):
        raw = x.new_zeros(len(x), 14)
        raw[:, 0], raw[:, 1], raw[:, 2] = 4., -4., x[:, 1]
        hidden = history[:, -1, :1].expand(-1, 512)
        return raw, hidden


class PairedReview(TestCase):
    def test_only_selected_seats_receive_six_controls_and_credit_stops_at_first_terminal(self):
        sim = CPUPractice()
        student = SimpleNamespace(model=Driver(), bias=torch.tensor([.25, 0., -.5]))
        info = SimpleNamespace(actors=(0, 2, 1, 3), mode=2)
        state = torch.arange(4.).repeat_interleave(4)[:, None]
        seats = state*4+torch.arange(4.)
        previous = seats[..., None].expand(-1, -1, 8)
        prior = seats.reshape(-1, 1, 1).expand(-1, *SHAPE)
        probe = SimpleNamespace(prepared=((state, state+1.), info), seats=lambda: (prior, previous))
        base = torch.arange(4)*8+torch.tensor(info.actors)
        other = base+4
        choices = torch.tensor([0, 3, 2, 1])
        prefix = torch.zeros(4, 6, 8)
        prefix[..., 0] = torch.arange(6)/10.
        prefix[..., 7] = 1.
        controls, calls = [], []

        def select(x, hidden, action):
            self.assertFalse(torch.is_grad_enabled())
            calls.append(True)
            expected = torch.tensor([0., 6., 9., 15.])
            torch.testing.assert_close(x[:, 0], expected)
            torch.testing.assert_close(hidden, expected[:, None].expand(-1, 512))
            torch.testing.assert_close(action, torch.tensor([1., -1., 0., 0., 0., 1., 1., 0.]).expand(4, -1))
            return choices, prefix

        def load(reset, clock, seed, commands, history):
            self.assertEqual(len(reset), 8)
            torch.testing.assert_close(reset, state[::2])
            torch.testing.assert_close(clock, state[::2]+1.)
            torch.testing.assert_close(commands, previous[::2])
            torch.testing.assert_close(history, prior.reshape(16, 4, *SHAPE)[::2].flatten(0, 1))

        def advance(act, history, n, tick, trace):
            self.assertEqual(n, 8)
            x = torch.zeros(n, 4, INPUTS)
            x[..., 0] = seats[::2]
            # Every subsequent call gets distinct observations for every seat.
            factor = torch.arange(32.).reshape(n, 4)/100.
            x[..., 1] = 2*tick*factor
            a, p, v = act(x)
            mid = x.clone()
            mid[..., 1] += factor
            b, _, _ = act(mid)
            controls.extend((a.flatten(0, 1), b.flatten(0, 1)))
            active = torch.ones(32, dtype=torch.bool)
            terminal = ~active
            earned = torch.zeros(32)
            earned[other[0]] = 50.  # Must not count an unchanged choice.
            earned[other[1]] = -2. if tick == 0 else 0.
            earned[base[1]] = -3. if tick == 1 else 20. if tick > 1 else 0.
            terminal[base[1]] = tick == 1
            earned[other[2]] = -.2 if tick == 0 else 10.
            terminal[other[2]] = tick == 0
            earned[other[3]] = .001 if tick == 29 else 0.
            return Step(x.flatten(0, 1), mid, history, a, b, p, v, earned, active, active, terminal)

        # A smaller review must use the existing arena without touching the
        # stochastic policy graph or changing the cached training sampler.
        sim.pool[2] = SimpleNamespace(f=SimpleNamespace(n=64), load=load, advance=advance,
                                      live=torch.ones(64, dtype=torch.bool))
        rng = torch.get_rng_state()
        result = evaluate(sim, student, probe, 123, select)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(result, dict(origins=4, changed=3, won=1, lost=1, tied=1))
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(controls), 60)
        for slot, actual in enumerate(controls):
            expected = torch.tensor([1., -1., 0., 0., 0., 1., 1., 0.]).repeat(32, 1)
            expected[:, 2] = (1.1*torch.tanh(slot*torch.arange(32.)/100.)).clamp(-1., 1.)
            if slot < 6:
                expected[other[1:]] = prefix[1:, slot]
            torch.testing.assert_close(actual, expected)

    @skipUnless(torch.cuda.is_available() and LIBRARY.is_file(), "Requires GPU simulator")
    def test_actual_driver_keeps_training_state_and_rng_untouched(self):
        sim = Practice()
        self.addCleanup(sim.close)
        student = LargeStudent("cuda")
        frames, cars = source(2)
        populate(cars, "air")
        probe = Handover(frames, 465, student.bias.device, "alternatives", None)
        probe.collect(torch.zeros(4*len(frames), *SHAPE, device="cuda"),
                      torch.zeros(4*len(frames), INPUTS, device="cuda"), 0)

        def select(x, hidden, action):
            self.assertTrue(x.is_cuda and hidden.is_cuda and action.is_cuda)
            self.assertEqual(x.shape, (16, INPUTS))
            self.assertEqual(hidden.shape, (16, 512))
            command = action[:, None].repeat(1, 6, 1)
            command[..., 5] = 1.-command[..., 5]
            return torch.arange(16, device=x.device)%2, command

        before = student.model.input.weight.detach().clone()
        rng = torch.cuda.get_rng_state()
        result = evaluate(sim, student, probe, 17821, select)
        self.assertEqual(result["origins"], 16)
        self.assertEqual(result["changed"], 8)
        self.assertEqual(sum(result[k] for k in ("won", "lost", "tied")), 8)
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertTrue(torch.equal(before, student.model.input.weight))
        self.assertIsNone(sim.pool[2].action_graph)
        self.assertFalse(student.ppo.state)
