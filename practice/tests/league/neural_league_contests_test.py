"""Exercise the same per-car challenge logic used by the captured GPU graph."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from league_contests import Contests


class Duel:
    def __init__(self, size=2, n=1):
        self.size = size
        c = size*2
        self.f = f = SimpleNamespace(n=n, c=c, ball=torch.zeros(n, 9), cars=torch.zeros(n, c, 19),
                                    touched=torch.zeros(n, c), scores=torch.zeros(n, 2))
        self.state = Contests(f)
        self.x = torch.zeros(n, c, 28)
        self.live = torch.ones(n, c, dtype=torch.bool)
        self.held = torch.zeros(n, 2, dtype=torch.bool)
        self.goals = torch.zeros_like(self.held)
        self.danger = torch.zeros(n, 2)
        self.car = 0
        self.other = size
        self.sign = torch.tensor([1.]*size+[-1.]*size)
        f.cars[..., 1] = -3000.*self.sign
        f.cars[:, [self.car, self.other], 1] = torch.tensor([-220., 220.])
        f.cars[:, [self.car, self.other], 4] = torch.tensor([1200., -1200.])

    def pay(self, *seats):
        f, x = self.f, self.x
        x[..., 1] = f.cars[..., 1]*self.sign/5200.
        x[..., 4] = f.cars[..., 4]*self.sign/2300.
        x[..., 16] = (f.ball[:, 1:2]-f.cars[..., 1])*self.sign/10400.
        x[..., 19] = f.ball[:, 4:5]*self.sign/6000.
        f.touched.zero_()
        f.touched[:, list(seats)] = 1.
        return torch.stack(self.state.step(x, f, self.live, self.goals, self.held, self.danger))

    def quiet(self, *seats):
        assert not self.pay(*seats).any()

    def finish(self, elapsed=1):
        for _ in range(self.state.WINDOW-elapsed-1):
            self.quiet()
        return self.pay()


class ContestCredit(TestCase):
    def test_clean_challenge_and_verified_miss_on_either_color_all_modes(self):
        for size in (1, 2, 3):
            for team in (0, 1):
                p = Duel(size)
                winner, loser = team*size, (1-team)*size
                sign = 1-2*team
                p.quiet(winner)
                # The losing player overran both the original and moving ball.
                p.f.cars[:, loser, 1] = -250.*sign
                p.f.ball[:, 1] = 550.*sign
                p.f.ball[:, 4] = 1150.*sign
                expected = torch.zeros(2, 1, 2*size)
                expected[0, 0, winner] = .04
                expected[0, 0, loser] = -.025
                torch.testing.assert_close(p.finish(), expected)

    def test_fifty_requires_both_contacts_and_never_pays_a_second_challenge(self):
        p = Duel(3, 3)
        p.quiet(0)
        p.quiet()
        p.quiet(3)
        p.held[1, 0] = p.held[2, 1] = True
        expected = torch.zeros(2, 3, 6)
        expected[1, 0, [0, 3]] = .01
        expected[1, 1, 0] = expected[1, 2, 3] = .04
        torch.testing.assert_close(p.finish(3), expected)
        # Continuous contacts in the same scrum cannot be farmed.
        for _ in range(25):
            p.quiet(0, 3)
        p.f.cars[:, 3, 1] = 3000.
        p.quiet()
        p.f.cars[:, 3, 1] = 220.
        p.quiet(0, 3)
        torch.testing.assert_close(p.finish(), expected)

    def test_kickoff_contact_and_actual_goal_override_field_progress(self):
        p = Duel()
        p.live.zero_()
        p.x[..., 13] = 1.
        p.quiet()
        p.quiet(0, 2)
        p.live.fill_(True)
        p.x[..., 13] = 0.
        p.f.ball[:, 1] = 750.
        p.quiet()
        p.live.zero_()
        p.goals[0, 1] = True
        expected = torch.zeros(2, 1, 4)
        expected[1, 0, 2] = .04
        torch.testing.assert_close(p.pay(), expected)
        p.goals.zero_()
        p.live.fill_(True)
        self.assertFalse(p.finish().any())

    def test_scoring_touch_counts_before_the_field_restarts(self):
        for delay in (0, 1, 2, 3):
            with self.subTest(delay=delay):
                p = Duel()
                if delay:
                    p.quiet(0)
                    for _ in range(delay-1):
                        p.quiet()
                p.goals[0, 1] = True
                p.live.zero_()  # The clock already marked the goal as a restart.
                result = p.pay(2) if delay else p.pay(0, 2)
                expected = torch.zeros_like(result)
                if delay < p.state.CONTACTS:
                    expected[1, 0, 2] = .04
                torch.testing.assert_close(result, expected)
                p.goals.zero_()
                p.live.fill_(True)
                self.assertFalse(p.finish().any())

    def test_fast_return_preserves_timing_and_progress_from_first_hit(self):
        for size in (1, 2, 3):
            for sign in (1, -1):
                p = Duel(size)
                first, second = (0, size) if sign == 1 else (size, 0)
                p.f.cars[:, second, 1] = 650.*sign
                p.quiet(first)
                p.f.ball[:, 4] = 2700.*sign
                p.f.ball[:, 1] = 180.*sign
                p.f.cars[:, second, 1] = 570.*sign
                p.quiet()
                p.f.ball[:, 1] = 360.*sign
                p.f.cars[:, second, 1] = 490.*sign
                p.quiet(second)
                # At settlement, progress and gain qualify only when measured
                # from the first hit, before the return.
                p.f.ball[:, 1] = 550.*sign
                p.f.ball[:, 4] = 480.*sign
                expected = torch.zeros(2, 1, 2*size)
                expected[1, 0, first] = .04
                torch.testing.assert_close(p.finish(3), expected)

    def test_dribbler_tackle_keeps_three_contact_decisions_and_one_deadline(self):
        for tackle_first in (True, False):
            p = Duel()
            p.held[:, 1] = True
            if tackle_first:
                p.quiet()
                p.quiet(2)
                p.quiet()
            else:
                p.f.cars[:, 0, 4] = 0.
                p.quiet(2)
                p.f.cars[:, 0, 4] = 1200.
                p.quiet()
            p.held.zero_()
            p.quiet(0)
            expected = torch.zeros(2, 1, 4)
            expected[1, 0, [0, 2]] = .01
            torch.testing.assert_close(p.finish(4 if tackle_first else 3), expected)

    def test_free_touch_does_not_block_a_new_duel(self):
        for distance in (220., 1200.):
            p = Duel()
            p.f.cars[:, 2, 1] = distance
            p.f.cars[:, 2, 4] = 0.
            p.quiet(0)
            p.f.cars[:, 2, 1] = 220.
            p.f.cars[:, 2, 4] = -1200.
            p.f.cars[:, 1, 1] = -150.
            p.quiet(1)
            p.quiet(2)
            expected = torch.zeros(2, 1, 4)
            expected[1, 0, [1, 2]] = .01
            torch.testing.assert_close(p.finish(2), expected)

    def test_free_touch_expires_and_does_not_cross_a_restart(self):
        for action in ("expire", "restart", "reset"):
            p = Duel()
            p.f.cars[:, 2, 1] = 1200.
            p.quiet(0)
            if action == "expire":
                p.quiet()
                p.quiet()
            elif action == "restart":
                p.live.zero_()
                p.quiet()
                p.live.fill_(True)
            else:
                p.state.reset()
            p.f.cars[:, 0, 1] = -1200.
            p.f.cars[:, 2, 1] = 220.
            p.quiet(2)
            self.assertFalse(p.finish().any())

    def test_close_press_needs_an_actual_overrun_to_cost_a_miss(self):
        p = Duel(n=3)
        p.f.cars[:, 2, 1] = 175.
        p.quiet(0)
        p.f.ball[:, 1] = 550.
        p.f.ball[:, 4] = 1250.
        # Only the first challenger crosses the old ball plane at speed.
        # The others stop short or turn back before the ball passes.
        p.f.cars[:, 2, 1] = torch.tensor([-75., 30., -75.])
        p.f.cars[2, 2, 4] = 300.
        expected = torch.zeros(2, 3, 4)
        expected[0, :, 0] = .04
        expected[0, 0, 2] = -.025
        torch.testing.assert_close(p.finish(), expected)

    def test_shadow_aborted_challenge_and_bystander_never_count_as_misses(self):
        for style in ("shadow", "abort", "bystander", "uncontested"):
            p = Duel()
            if style == "shadow":
                p.f.cars[:, 2, 4] = 950.
            elif style == "bystander":
                p.f.cars[:, 2, 4] = 0.
            elif style == "uncontested":
                p.f.cars[:, 2, 1] = 1800.
            p.quiet(0)
            if style == "abort":
                p.f.cars[:, 2, 4] = 500.
            p.danger[:, 0] = 1.
            p.danger[:, 1] = -1.
            result = p.finish()
            self.assertFalse(result[0, 0, 2])
            if style != "abort":
                self.assertFalse(result.any())

    def test_a_late_intervention_or_same_team_double_touch_cancels_attribution(self):
        p = Duel()
        p.quiet(0, 1, 2)
        self.assertFalse(p.finish().any())
        p.state.reset()
        p.quiet(0, 2)
        p.quiet()
        p.quiet()
        p.quiet(1)
        p.held[:, 0] = True
        self.assertFalse(p.finish(4).any())

    def test_a_whiff_against_a_dribbler_needs_real_control_and_an_overrun(self):
        p = Duel(n=3)
        p.held[:2, 1] = True
        p.quiet()
        p.f.cars[[0, 2], 0, 1] = 200.
        p.f.cars[:, 2, 4] = 0.
        expected = torch.zeros(2, 3, 4)
        expected[0, 0, 0] = -.025
        torch.testing.assert_close(p.finish(), expected)

    def test_control_and_danger_override_progress_and_restarts_clear_each_field(self):
        p = Duel(n=3)
        p.quiet(0, 2)
        p.live[0] = False
        p.quiet()
        p.live.fill_(True)
        p.f.ball[:, 1] = 550.
        p.f.ball[:, 4] = 1200.
        p.held[1, 1] = True
        p.danger[2] = torch.tensor([-1., 1.])
        expected = torch.zeros(2, 3, 4)
        expected[1, 1:, 2] = .04
        torch.testing.assert_close(p.finish(2), expected)

    def test_passive_motion_does_not_make_a_challenge_successful(self):
        p = Duel()
        p.f.ball[:, 4] = 1000.
        p.quiet(0)
        p.f.ball[:, 1] = 540.
        self.assertFalse(p.finish().any())

    def test_distant_goal_path_neither_wins_nor_erases_a_challenge(self):
        p = Duel(n=2)
        p.quiet(0)
        p.danger[:, 1] = -1.
        p.f.ball[0, 1] = 550.
        p.f.ball[:, 4] = 1200.
        expected = torch.zeros(2, 2, 4)
        expected[0, 0, 0] = .04
        torch.testing.assert_close(p.finish(), expected)
