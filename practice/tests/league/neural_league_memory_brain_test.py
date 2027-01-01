"""Compressed memory activations agree between replay, GPU-style and LAN traces."""
from base64 import b64decode
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from league_brain import DesignTrace, Trace
from league_brain_activity import ATTENTION, WIDTH, MEMORY_ATTENTION, MEMORY_WIDTH, capture
from league_large import Policy
from league_large_cpu import EXTENDED_HISTORY, Policy as Frozen
from match_freedom import INPUTS, PRESSES


class MemoryBrain(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.random.default_generator.manual_seed(43)

    @torch.no_grad()
    def test_packed_activations_agree_across_drivers_and_preserve_controls(self):
        model = Policy().eval()
        model.memory_pool.weight.normal_(std=.01)
        x = torch.randn(3, INPUTS)*.2
        history = torch.randn(3, *EXTENDED_HISTORY)
        history[..., -1] = 1.
        history[0, -4:] = 0.
        history[1, -3:, -1] = 0.
        before = model(x, history)[0]
        training = {}
        torch.testing.assert_close(model(x, history, activity=training)[0], before, rtol=0, atol=0)
        network, memory = capture(training, len(x))
        self.assertEqual((len(b64decode(network[0])), len(b64decode(memory[0]))), (WIDTH, MEMORY_WIDTH))
        self.assertEqual(b64decode(memory[0])[:16], bytes(16))
        self.assertEqual(b64decode(memory[1])[:16], bytes([255])*4 + bytes(12))
        self.assertTrue(any(b64decode(memory[2])[784:]))
        frozen = Frozen(model.export())
        for i in range(len(x)):
            live = {}
            frozen.trace(x[i].numpy(), history[i].numpy(), activity=live)
            base, extra = capture(live)
            for a, b, n in ((network[i], base[0], ATTENTION), (memory[i], extra[0], MEMORY_ATTENTION)):
                a, b = (np.frombuffer(b64decode(data), dtype=np.uint8) for data in (a, b))
                np.testing.assert_allclose(a[:n], b[:n], atol=1)
                np.testing.assert_allclose(a[n:].view(np.int8), b[n:].view(np.int8), atol=1)
        # Older frozen drivers and examples expose no invented summaries.
        prior = {}
        model(x, history[:, :32], activity=prior)
        self.assertIsNone(capture(prior, len(x))[1])

    @torch.no_grad()
    def test_training_trace_exposes_memory_only_from_the_watched_seat(self):
        student = SimpleNamespace(model=Policy().eval(), bias=torch.as_tensor(PRESSES))
        view = DesignTrace(Trace(None, 55, 511), "large", 0, 1, 1)
        state = SimpleNamespace(ball=torch.zeros(1, 9), cars=torch.zeros(1, 2, 19),
                                scores=torch.zeros(1, 2), events=torch.zeros(1, 2, 7))
        row = SimpleNamespace(x=torch.zeros(2, INPUTS), past=torch.zeros(2, *EXTENDED_HISTORY),
                              a=torch.zeros(2, 8), earned=torch.zeros(2), value=torch.zeros(2),
                              terminal=torch.tensor([False, True]))
        row.past[1, -1, -1] = 1.
        view.before(state, torch.zeros(1, 3))
        view.after(state, SimpleNamespace(credits=torch.zeros(1, 2, 8)), row.a[None])
        decision, = view.packet(student, [row])["frames"]
        self.assertNotIn("midButtons", decision)
        self.assertEqual(b64decode(decision["memory"])[:16], bytes(12) + bytes([255])*4)
        self.assertEqual(len(b64decode(decision["network"])), WIDTH)

    @torch.no_grad()
    def test_trace_preserves_actual_midpoint_changes_on_watched_car_only(self):
        student = SimpleNamespace(model=Policy().eval(), bias=torch.as_tensor(PRESSES))
        view = DesignTrace(Trace(None, 55, 511), "large", 0, 1, 1)
        state = SimpleNamespace(ball=torch.zeros(1, 9), cars=torch.zeros(1, 2, 19),
                                scores=torch.zeros(1, 2), events=torch.zeros(1, 2, 7))
        row = SimpleNamespace(x=torch.zeros(2, INPUTS), past=torch.zeros(2, *EXTENDED_HISTORY),
                              a=torch.zeros(2, 8), earned=torch.zeros(2), value=torch.zeros(2),
                              terminal=torch.tensor([False, False]))
        final = torch.zeros(1, 2, 8)
        final[0, 0, 6] = 1.
        for jump in (1., 0.):
            final[0, 1, 5] = jump
            view.before(state, torch.zeros(1, 3))
            view.after(state, SimpleNamespace(credits=torch.zeros(1, 2, 8)), final)
        first, second = view.packet(student, [row, row])["frames"]
        self.assertEqual(first["action"][5:], [0, 0, 0])
        self.assertEqual(first["midButtons"], [1, 0, 0])
        self.assertNotIn("midButtons", second)
