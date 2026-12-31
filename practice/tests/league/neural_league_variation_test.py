from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from competitive_memory import _commands
from gpu_actor import Actor, INPUTS
from league_variation import DriveTrials


class Variation(TestCase):
    def setUp(self):
        self.x = torch.zeros(2, 6, INPUTS)
        self.x[..., 11] = 1.
        self.x[..., 15] = .2
        self.cars = torch.zeros(2, 6, 19)
        self.cars[..., 16] = 1.
        self.yes = torch.ones(2, 6, dtype=torch.bool)
        self.no = ~self.yes
        self.explore = DriveTrials(self.cars)

    def test_open_ground_only_and_release_on_touch_jump_or_move(self):
        x = self.x
        x[0, 0, 13] = x[0, 1, 27] = x[0, 2, 14] = 1.
        x[0, 3, 11] = x[0, 4, 15] = 0.
        driving = self.yes.clone()
        driving[0, 5] = False
        with patch("torch.rand_like", return_value=torch.zeros_like(x[..., 0])):
            start = self.explore.begin(x, driving, .24)
        self.assertFalse(start[0].any())
        self.assertTrue(start[1].all())
        command = torch.zeros(2, 6, 8)
        command[..., 1] = .8
        command[1, 0, 5] = 1.
        chosen = self.no.clone()
        chosen[1, 1] = True
        self.explore.apply(command, start, chosen, self.no)
        self.assertFalse(self.explore.left[1, :2].any())
        self.assertTrue(self.explore.left[1, 2:].all())
        touch = self.no.clone()
        touch[1, 4] = True
        result = self.explore.midpoint(command*0., self.yes, self.cars, touch)
        self.assertFalse(result.any())
        self.assertFalse(self.explore.left.any())

    def test_one_real_draw_influences_six_decisions_without_locking_corrections(self):
        command = torch.zeros(2, 6, 8)
        command[..., 0] = -.6
        command[..., 1] = 1.
        for tick in range(7):
            first = self.explore.apply(command if not tick else command*0.,
                                       self.no if tick else self.yes, self.no, self.no)
            second = self.explore.midpoint(command*0., self.yes, self.cars, self.no)
            if tick < 6:
                self.assertTrue((first[..., 1] > 0.).all())
                self.assertTrue((second[..., 0] < 0.).all())
                self.assertTrue((second[..., 1] < 1.).all())
                self.assertFalse(second[..., 2:].any())
            else:
                self.assertFalse(first.any() or second.any())

    def test_wider_sample_has_exact_ppo_likelihood_only_on_trial_starts(self):
        actor = Actor(0, "cpu", None)
        actor.set_exploration(.24)
        mask = self.no.clone()
        mask[0, :3] = True
        x = self.x
        y = actor.model(x)
        norm, buttons = actor._distribution(y)
        wider, same = actor._distribution(y, mask)
        torch.testing.assert_close(wider.scale[~mask], norm.scale[~mask])
        torch.testing.assert_close(wider.scale[..., 2:], norm.scale[..., 2:])
        torch.testing.assert_close(same.probs, buttons.probs)
        self.assertTrue((wider.scale[mask][:, 1] >= .36).all())
        draw = actor.sample(x, trial=mask)
        args = (x, draw.action, draw.log_prob, draw.value, torch.ones_like(draw.value), self.no, x[-1])
        with self.assertRaisesRegex(ValueError, "Stale or invalid"):
            actor.update(*args, trial=self.no)
        result = actor.update(*args, epochs=1, trial=mask, learner_mask=self.yes, symmetry_weight=.08)
        self.assertEqual(result["driveTrials"], 3)
        self.assertEqual(result["epochs"], 1)

    def test_correction_has_full_range_even_on_first_midpoint(self):
        wide = torch.zeros(2, 6, 8)
        wide[..., :2] = 1.
        self.explore.apply(wide, self.yes, self.no, self.no)
        reverse = -wide
        torch.testing.assert_close(self.explore.midpoint(reverse, self.yes, self.cars, self.no), reverse)
        torch.testing.assert_close(self.explore.apply(reverse, self.no, self.no, self.no), reverse)

    def test_retention_reads_actual_midpoint_not_raw_draw(self):
        first = torch.zeros(2, 6, 8)
        applied = first.clone()
        applied[..., 1] = .3
        b = SimpleNamespace(x=self.x, executed=first, mid_active=self.yes,
                            mid_action=torch.ones_like(first), mid_executed=applied)
        commands, incompatible = _commands(b)
        self.assertFalse(incompatible.any())
        torch.testing.assert_close(commands, applied*.5)
