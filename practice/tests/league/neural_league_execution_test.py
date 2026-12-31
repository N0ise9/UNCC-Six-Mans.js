"""Regression checks for deterministic execution and contributor-only rehearsal."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import league_execution as execution
from league_design_sim import distribution
from league_large_lessons import LargeStudent, reinforce
from league_rewards import KEYS
from match_freedom import _parameters
from tests.league.neural_league_large_ppo_test import rollout


def clips(student, n=8):
    rows, _ = rollout(student, n, ticks=14)
    for r in rows:
        r.active.fill_(True)
        r.refined.fill_(True)
        r.terminal.zero_()
        for x in (r.x, r.mid):
            x[:, 10:12] = 1.
            x[:, 13] = 0.
            x[:, -12:-9] = 0.
        r.a[:, 5:] = r.b[:, 5:] = 0.
    marks = torch.zeros(14, 1, n, 5, dtype=torch.bool)
    marks[11, :, :, 0] = True
    marks[13, :, :, 1] = True
    return rows, list(marks), torch.zeros(n, dtype=torch.bool)


class Execution(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(54423)

    def test_permanent_team_assignments_and_same_field_comparison(self):
        for mode in (1, 2, 3):
            fields = 576//(2*mode)
            start, mask = execution.lineups(fields, mode, "cpu")
            self.assertEqual(start, 3*fields//4)
            self.assertEqual(int(mask.sum()), 96)
            self.assertFalse(mask[:start].any())
            teams = mask.view(fields, 2, mode)
            self.assertTrue((teams == teams[:, :, :1]).all())
        # Ignore homogeneous fields even if they recorded more events.
        sides = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]]).bool()
        goals = torch.tensor([[4, 5], [1, 0], [0, 1], [8, 0]]).float()
        touches = torch.tensor([[9, 9], [3, 7], [1, 2], [9, 9]]).float()
        got = execution.comparison(sides, goals, touches)
        self.assertEqual(got.dtype, torch.long)
        self.assertEqual(got.tolist(), [2, 0, 5, 8])

    @torch.no_grad()
    def test_frozen_seats_use_exact_joint_actions_and_do_not_shift_exploration(self):
        student = LargeStudent("cpu")
        row = rollout(student, 12, 1)[0][0]
        mask = torch.arange(12)%2 == 0
        for x in (row.x, row.mid):
            inputs = student.model, student.bias, x, row.past
            state = torch.get_rng_state()
            sampled, prob, _ = distribution(*inputs)
            torch.set_rng_state(state)
            actual, logp, _ = distribution(*inputs, competitive=mask)
            raw, _ = student.model(x, row.past)
            mean, _, logits = _parameters(raw, torch.tanh)
            expected = torch.cat((mean, (logits+student.bias >= 0).float()), 1)
            torch.testing.assert_close(actual[mask], expected[mask])
            torch.testing.assert_close(actual[~mask], sampled[~mask])
            torch.testing.assert_close(logp[~mask], prob[~mask])
        with self.assertRaises(ValueError):
            distribution(*inputs, actual, competitive=mask)

    def test_ppo_never_optimizes_a_competitive_seat(self):
        student = LargeStudent("cpu")
        rows, bootstrap = rollout(student, 4, ticks=2)
        mask = torch.tensor([True, False, True, False])
        for row in rows:
            row.active.fill_(True)
            row.old[mask] = torch.nan
            row.earned[mask] = torch.nan
        samples, optimized, steps = reinforce(student, rows, bootstrap, competitive=mask)
        self.assertEqual((samples, optimized, steps), (4, 8, 2))

    def test_only_attributed_touches_and_intact_histories_qualify(self):
        rows, marks, blocked = clips(LargeStudent("cpu"))
        blocked[0] = True
        rows[3].terminal[1] = True
        rows[12].active[2] = False
        marks[7][0, 3, 3] = True  # Ordinary goal without a terminal flag.
        rows[5].x[4, 13] = 1.
        marks[11][0, 5, 0] = False
        rows[6].refined[6] = False
        stop, seat = execution.select(rows, marks, blocked)
        self.assertEqual((stop.tolist(), seat.tolist()), ([11], [7]))
        marks[12][0, 7, 3] = True
        self.assertFalse(len(execution.select(rows, marks, blocked)[1]))

    def test_no_team_credit_or_contested_hit_can_supply_a_lesson(self):
        contacts = torch.tensor([[1., 0.], [1., 1.]])
        rewards = torch.zeros(2, 2, len(KEYS))
        rewards[:, :, 0] = 6.
        rewards[:, 1, KEYS.index("shot")] = .15
        rewards[1, 0, KEYS.index("save")] = .30
        result = execution.evidence(SimpleNamespace(touched=contacts), rewards,
                                    torch.tensor([False, True]))
        self.assertEqual(result[..., 0].tolist(), [[True, False], [False, False]])
        self.assertEqual(result[..., 1].tolist(), [[False, True], [False, True]])
        self.assertTrue(result[1, 0, 2])

    def test_updated_weights_and_early_goal_without_phantom_midpoint(self):
        student = LargeStudent("cpu")
        rows, marks, blocked = clips(student, 1)
        marks[13].zero_()
        marks[11][0, 0, 1] = marks[11][0, 0, 3] = True
        rows[11].refined[0] = False
        rows[11].b[0] = torch.nan
        rows[3].a[:, 5] = rows[3].b[:, 5] = 1.
        rows[3].mid[:, -12] = rows[4].x[:, -12] = 1.
        rows[5].b[:, 7] = 1.  # One isolated pulse should not be imitated.
        before = student.model.actor.weight.clone()
        counts = execution.rehearse(student, rows, marks, blocked)
        self.assertEqual(counts["playClips"], 1)
        self.assertEqual(counts["playCommands"], 23)
        self.assertEqual(counts["replayedEdges"], 2)
        self.assertLessEqual(counts["matchedEdges"], 2)
        self.assertFalse(torch.equal(before, student.model.actor.weight))
        with patch.object(student, "update") as update:
            execution.rehearse(student, rows, marks, ~blocked)
            update.assert_not_called()

    def test_starts_releases_false_starts_and_unavailable_labels(self):
        raw = torch.zeros(2, 14, requires_grad=True)
        prior = torch.tensor([[0., 1., 0.], [1., 0., 0.]])
        observed = prior.clone()
        observed[1, 2] = 1.
        target = torch.tensor([[1., 0., 0.], [1., torch.nan, 1.]])
        loss = execution.transition_loss(raw, torch.zeros(3), prior, target, observed)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(loss).all())
        self.assertEqual(raw.grad[:, 10:13].sign().tolist(), [[-1., 1., 1.], [-1., 0., 0.]])
