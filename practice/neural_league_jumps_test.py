from types import SimpleNamespace
from unittest import TestCase

import torch

from gpu_actor import Actor
from league_jumps import GROUPS, LIMIT, JumpPractice, contrast, examples
from match_freedom import INPUTS


def play(n=1):
    rows = torch.zeros(12, n, INPUTS)
    rows[..., 11:13] = 1.
    rows[..., 2] = 17./2050.
    rows[..., 17] = 76./2050.
    mx = rows.clone()
    mx[..., 193] = 1.
    blank = torch.zeros(12, n, dtype=torch.bool)
    b = SimpleNamespace(x=rows, mid_x=mx, learner=~blank, policy=~blank, mid_active=~blank,
                        terminal=blank.clone(), contested=blank.clone(), touched=blank.clone(),
                        conceded=blank.clone(), impact=blank.float(), executed=torch.zeros(12, n, 8),
                        mid_executed=torch.zeros(12, n, 8))
    for x in (rows, mx):
        x[3:7, :, 11] = 0.
        x[3:7, :, 5] = .2
        x[3:7, :, 2] = .05
    # Launch between decisions, hold, release, then flip into a useful touch.
    b.mid_executed[2, :, 5] = b.executed[3, :, 5] = 1.
    rows[3, :, -12] = mx[3, :, -12] = 1.
    b.executed[5, :, 5] = 1.
    mx[5, :, -12] = 1.
    b.touched[5] = True
    b.impact[5] = .02
    mx[5, :, 14] = 1.
    # A separate grounded hit without pressing jump.
    b.touched[9] = True
    b.impact[9] = .01
    return b


class JumpExamples(TestCase):
    def test_separation_beats_pressing_everywhere_regardless_of_class_size(self):
        on = torch.zeros(3, requires_grad=True)
        off = torch.zeros(85, requires_grad=True)
        loss = contrast(on, off)
        self.assertLess(contrast(on+1., off-1.), loss)
        self.assertGreater(contrast(on+1., off+1.), loss)
        loss.backward()
        self.assertTrue((on.grad < 0).all() and (off.grad > 0).all())
        torch.testing.assert_close(on.grad.sum(), -off.grad.sum())

    def test_half_steps_use_pre_action_observation_and_own_button(self):
        b = play()
        practice = JumpPractice("cpu")
        practice.collect(b)
        self.assertEqual(practice.report(), dict(takeoffs=1, contacts=1, useful=1,
                                                 examples=dict.fromkeys(GROUPS, 1)))
        for name, row in zip(GROUPS, (b.mid_x[2], b.x[3], b.mid_x[3], b.x[5], b.mid_x[8]), strict=True):
            torch.testing.assert_close(practice.rows[name], row)

    def test_no_credit_through_turnover_restart_first_contact_or_other_controller(self):
        b = play(12)
        b.terminal[4, 0] = True
        b.learner[:, 1] = False
        b.policy[4, 2] = False
        b.mid_active[4, 3] = False
        b.contested[4, 4] = True
        b.conceded[7, 5] = True
        b.x[4, 6, 11] = 1.
        b.touched[4, 7] = True
        b.impact[5, 8] = 0.
        b.mid_x[2, 9, 13] = 1.
        b.mid_executed[2, 10, 5] = 0.
        groups, counts = examples(b)
        self.assertEqual(int(counts[2]), 1)
        for mask in groups[:4]:
            self.assertFalse(mask[:, :11].any())
            self.assertEqual(mask[:, 11].sum(), 1)

    def test_no_backwards_credit_for_early_contact_or_released_low_ball(self):
        b = play(3)
        b.mid_x[2, 0, 14] = b.touched[2, 0] = True
        b.x[5, 1, 2] = .01
        b.x[3, 2, 5] = 0.
        groups, counts = examples(b)
        self.assertFalse(counts[2])
        self.assertFalse(any(m.any() for m in groups[:4]))

    def test_first_half_launch_and_second_half_contact(self):
        b = play()
        b.executed[2, 0, 5] = 1.
        b.mid_x[2, 0, 11] = 0.
        b.mid_x[2, 0, 5] = .2
        b.mid_x[2, 0, -12] = 1.
        b.mid_x[5, 0, 14] = 0.
        groups, counts = examples(b)
        self.assertTrue(groups[0][4, 0])
        self.assertTrue(groups[1][5, 0])
        self.assertTrue(groups[2][11, 0])
        self.assertEqual(counts.tolist(), [1, 1, 1])

    def test_actual_suspension_delay_requires_impulse_and_leaving_ground(self):
        b = play(4)
        b.x[3, :, 11] = 1.
        b.x[3, :, 5] = 308./2300.
        b.mid_x[3, :, 5] = 278./2300.
        b.x[3, :, 2] = 27./2050.
        b.mid_x[3, :, 2] = 37./2050.
        b.mid_x[3, 1, 11] = 1.  # wheels never left in time
        b.mid_x[2, 2, 5] = .13  # already driving up a wall
        b.executed[3, 3, 5] = b.mid_x[3, 3, -12] = 0.
        groups, counts = examples(b)
        self.assertEqual(counts.tolist(), [2, 2, 2])
        self.assertTrue(groups[1][6, 0])
        self.assertTrue(groups[2][6, 3])

    def test_bounded_persistence_and_balanced_learning(self):
        b = play(14)
        p = JumpPractice("cpu")
        a = Actor(0, "cpu", None)
        p.backward(a.model, a.driver.bias)
        self.assertTrue(all(v.grad is None for v in a.model.parameters()))
        for _ in range(20):
            p.collect(b)
        saved = p.state()
        q = JumpPractice("cpu", saved)
        self.assertEqual(p.report(), q.report())
        self.assertEqual(q.report()["examples"], dict.fromkeys(GROUPS, LIMIT))
        q.backward(a.model, a.driver.bias)
        grad = a.model[-1].weight.grad
        self.assertGreater(grad[10].abs().sum(), 0.)
        self.assertFalse(grad[:10].any() or grad[11:].any())
        saved["launch"][0, 2] = float("nan")
        with self.assertRaises(ValueError):
            JumpPractice("cpu", saved)
