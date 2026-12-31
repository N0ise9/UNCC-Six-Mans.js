"""The large policy's PPO graph must be equivalent to eager optimization."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from league_design_lessons import TRANSFER_END
from league_design_sim import Step, distribution
from league_large_lessons import LargeStudent, reinforce, sequence
from match_freedom import INPUTS
from tests.league.neural_league_design_fit_test import sample


@torch.no_grad()
def rollout(student, size, ticks=2):
    turns = []
    for _ in range(ticks):
        x = torch.randn(size, INPUTS, device=student.bias.device)
        mid = x+.1*torch.randn_like(x)
        history = x.new_empty(size, *student.model.history_shape).normal_()
        history[..., -1] = 1.
        a, first, value = distribution(student.model, student.bias, x, history)
        b, second, _ = distribution(student.model, student.bias, mid, history)
        refined = torch.rand_like(value) < .75
        active = torch.ones_like(refined)
        terminal = torch.rand_like(value) < .05
        turns.append(Step(x, mid, history, a, b, first+second*refined, value,
                          torch.randn_like(value), active, refined, terminal))
    return turns, torch.randn_like(value)


class Eager(unittest.TestCase):
    def test_active_samples_and_early_termination(self):
        # Exercise both passes on four active seats. Keep this synthetic
        # update below the divergence cutoff independent of history width.
        torch.manual_seed(1)
        student = LargeStudent("cpu")
        student.ppo.param_groups[0]["lr"] = 1e-7
        turns, bootstrap = rollout(student, 7)
        for step in turns:
            step.active.zero_()
        self.assertEqual(reinforce(student, turns, bootstrap), (0, 0, 0))
        turns[0].active[:4] = True
        self.assertEqual(reinforce(student, turns, bootstrap), (4, 8, 2))
        self.assertIsNone(student.ppo_graph)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class Captured(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(178)
        self.student = LargeStudent("cuda")
        self.student.batch_size = 128

    def test_parity_after_imitation_repeated_updates_and_tails(self):
        fast = self.student
        eager = LargeStudent("cuda", deepcopy(fast.state()))
        eager.batch_size = fast.batch_size
        eager.capture = False
        for n in (128, 149, 128):
            training = sample(128, "cuda")
            training = training._replace(history=torch.randn(128, *fast.model.history_shape, device="cuda"),
                play=torch.cat((training.play, torch.rand(128, sequence.WIDTH, device="cuda")), 1))
            for student in (eager, fast):
                student.fit(training, None, TRANSFER_END, "ssl", defer=True)
            turns, bootstrap = rollout(eager, n)
            if n != 128:
                turns[0].active[:3] = False
            state = torch.cuda.get_rng_state()
            counts = reinforce(eager, turns, bootstrap)
            expected = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(state)
            self.assertEqual(reinforce(fast, turns, bootstrap), counts)
            self.assertEqual(counts, (256, 512, 4) if n == 128 else (295, 590, 6))
            self.assertTrue(torch.equal(torch.cuda.get_rng_state(), expected))
            self.assertTrue(fast.ppo_graph and fast.fast)
            for a, b in zip(eager.model.parameters(), fast.model.parameters(), strict=True):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(eager.ppo.state[a], fast.ppo.state[b], rtol=1e-5, atol=1e-6)

    def test_rejections_do_not_apply_a_step_and_graph_recovers(self):
        student = self.student
        turns, bootstrap = rollout(student, 128, ticks=1)
        initial = turns[0]
        before = deepcopy(student.model.state_dict())
        for changed, error in ((initial._replace(old=initial.old+1.), ValueError),
                               (initial._replace(old=initial.old*torch.nan), FloatingPointError),
                               (initial._replace(earned=initial.earned*torch.nan), FloatingPointError)):
            with self.assertRaises(error):
                reinforce(student, [changed], bootstrap)
            self.assertFalse(student.ppo.state)
            torch.testing.assert_close(student.model.state_dict(), before, rtol=0., atol=0.)
        self.assertTrue(student.ppo_graph)
        self.assertEqual(reinforce(student, turns, bootstrap), (128, 256, 2))

    def test_low_headroom_falls_back_without_losing_a_batch(self):
        turns, bootstrap = rollout(self.student, 128)
        with patch.object(torch.cuda, "mem_get_info", return_value=(300, 500)):
            result = reinforce(self.student, turns, bootstrap)
        self.assertIs(self.student.ppo_graph, False)
        self.assertEqual(result, (256, 512, 4))


if __name__ == "__main__":
    unittest.main()
