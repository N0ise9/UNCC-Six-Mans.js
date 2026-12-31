"""End-to-end reward allocation, including cases where the car should get zero."""
from unittest import TestCase
from unittest.mock import patch

import torch

from league_rewards import KEYS
from tests.league.neural_league_outcomes_test import Play


def part(p, name):
    return p.reward.credits[..., KEYS.index(name)]


class LeagueRewards(TestCase):
    def test_only_sustained_grounded_speed_cap_burn_costs_fuel(self):
        from league_rewards import boost_waste
        n = 20
        x = torch.zeros(n, 2, 28)
        x[..., 3] = x[..., 6] = x[..., 11] = 1.
        x[..., 10] = .5
        mid = x.clone()
        end = torch.zeros(n, 2, 19)
        end[..., 9] = end[..., 16] = 1.
        end[..., 3] = 2300.
        end[..., 15] = 48.
        events = torch.zeros(n, 2, 7)
        events[..., 6] = 1.
        first = torch.zeros(n, 2, 8)
        first[..., 6] = 1.
        second = first.clone()
        safe = torch.ones(n, 2, dtype=torch.bool)
        safe[1] = False
        x[2, :, 10] = mid[2, :, 10] = 0.  # Empty.
        events[3, :, 6] = 0.  # No physical burn.
        x[4, :, 3] = .97
        mid[5, :, 3] = .97
        end[6, :, 3] = 2100.
        end[7, :, 16] = 0.
        mid[8, :, 2] = .24
        first[9, :, 1] = -.3
        second[10, :, 5] = 1.
        first[11, :, 7] = 1.
        second[12, :, 6] = 0.  # Released but minimum burn continues.
        first[13, :, 6] = 0.
        for i in range(4):
            events[14+i, :, i] = 1.
        end[18, :, 15] = 50.
        x[19, :, 6] = -1.
        cost = boost_waste(x, end, events, (first, second, mid), safe)
        self.assertFalse(cost[1:].any())
        torch.testing.assert_close(cost[0], torch.full((2,), -.0004))

    def test_waste_is_personal_and_never_charged_for_a_touch_threat_or_kickoff(self):
        p = Play(n=4)
        x, f = p.x, p.f
        x[..., 3] = x[..., 6] = 1.
        x[..., 10] = .5
        f.cars[..., 3] = 2300.
        f.cars[..., 9] = f.cars[..., 16] = 1.
        f.cars[..., 15] = 48.
        f.events = torch.zeros(f.n, f.c, 7)
        f.events[:, 0, 6] = 1.
        controls = torch.zeros(f.n, f.c, 8)
        controls[:, 0, 6] = 1.
        f.touched[1, 0] = 1.
        x[2, 0, 27] = 1.
        x[3, :, 13] = 1.
        result = p.reward.step(f, f.scores, f.scores, p.stop, p.stop, x, controls,
                               boost_commands=(controls, controls, x))
        waste = part(p, "boostWaste")
        self.assertEqual(waste.count_nonzero(), 1)
        self.assertAlmostEqual(float(waste[0, 0]), -.0004, places=7)
        torch.testing.assert_close(result, p.reward.credits.sum(-1))

    def test_goal_dominates_concession_and_draw_is_neutral(self):
        for size in (1, 2, 3):
            p = Play(size, 3)
            p.stop.fill_(True)
            delta = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
            pay = p.pay(delta=delta, winner=delta-delta.flip(-1))
            torch.testing.assert_close(pay, torch.tensor(
                [[8., -7.], [-7., 8.], [0., 0.]]).repeat_interleave(size, -1))
            self.assertFalse(part(p, 'ownGoal').any())

    def test_own_goal_needs_new_threat_last_touch_and_actual_goal(self):
        for team in (0, 1):
            p = Play(3, 4)
            car = 3*team+1
            sign = 2*team-1
            p.f.ball[:, 1] = sign*3100.
            p.f.ball[:, 4] = sign*1500.
            # The second car was already facing an incoming shot.
            p.x[1, 0, 19] = sign*1900./6000.
            p.pay(car)
            self.assertFalse(part(p, 'ownGoal').any())
            p.x[:, 0, 19] = sign*1500./6000.
            p.f.ball[2, 4] = 0.   # Miss.
            p.pay(car)  # Following through is still the same shot.
            p.f.touched.zero_()
            p.stop.fill_(True)
            delta = torch.zeros_like(p.f.scores)
            delta[:, 1-team] = 1.
            delta[2] = 0.
            p.f.touched[3, (car+3)%6] = 1.  # An opponent got the final touch.
            payment = p.reward.step(p.f, delta, p.f.scores, p.stop, p.stop, p.x)
            self.assertEqual(part(p, 'ownGoal').count_nonzero(), 1)
            self.assertAlmostEqual(float(payment[0, car]), -5.60, places=5)
            self.assertEqual(payment[1, car], -5.)
            p.pay(delta=delta)
            self.assertFalse(part(p, 'ownGoal').any())

    def test_real_save_requires_touch_and_six_safe_intervals(self):
        p = Play(2, 3)
        p.f.ball[:, 1] = -3100.
        p.f.ball[:, 4] = -1600.
        p.pay()
        p.x[:, 0, 19] = -1600./6000.
        p.f.ball[:, 4] = 800.
        p.f.touched[:2, 1] = 1.
        p.reward.step(p.f, p.f.scores, p.f.scores, p.stop, p.stop, p.x)
        p.x[:, 0, 19] = 800./6000.  # Subsequent frames start with the cleared ball.
        self.assertFalse(part(p, 'save').any())
        for _ in range(4):
            p.pay()
            self.assertFalse(part(p, 'save').any())
        p.f.ball[1, 4] = -1600.  # A dangerous rebound invalidates the second block.
        p.pay()
        self.assertEqual(part(p, 'save').count_nonzero(), 1)
        self.assertAlmostEqual(float(part(p, 'save')[0, 1]), .30)
        p.pay()
        self.assertFalse(part(p, 'save').any())

    def test_cannot_farm_an_own_shot_then_save_it(self):
        p = Play()
        p.f.ball[:, 1] = -3300.
        p.f.ball[:, 4] = -1650.
        p.pay(0)
        p.x[:, 0, 19] = -1650./6000.
        p.pay(0)  # Cannot drop attribution with an extra tap.
        p.f.ball[:, 4] = 400.
        p.pay(0)
        self.assertFalse(part(p, 'touch').any())
        for _ in range(8):
            p.pay()
            self.assertFalse(part(p, 'save').any())

    def test_slowing_a_shot_past_the_forecast_never_earns_a_save(self):
        for team in (0, 1):
            p = Play()
            car = 2*team
            sign = 2*team-1
            p.f.ball[:, 1] = sign*2500.
            p.f.ball[:, 4] = sign*1500.
            p.pay()
            p.x[:, 0, 19] = sign*1500./6000.
            p.x[:, car, 4] = 1.
            p.f.ball[:, 4] = sign*850.
            for tick in range(12):
                payment = p.pay(car) if tick == 0 else p.pay()
                self.assertLessEqual(float(payment[0, car]), 0.)
                self.assertFalse(part(p, 'save').any() or part(p, 'speed').any())
                p.x[:, 0, 19] = sign*850./6000.
                p.f.ball[:, 1] += sign*850./15

    def test_real_incoming_shot_near_crossbar_is_not_an_own_goal(self):
        p = Play()
        p.f.ball[0, :6] = torch.tensor([0., -4220., 810., 0., -1000., 0.])
        p.pay()
        self.assertTrue(p.reward.threat[0, 1])
        p.x[:, 0, 19] = -1000./6000.
        p.f.ball[0, :6] = torch.tensor([0., -4286., 806., 0., -1000., -130.])
        p.pay(0)
        self.assertTrue(p.reward.threat[0, 1])
        p.stop.fill_(True)
        p.pay(delta=torch.tensor([[0., 1.]]))
        self.assertFalse(part(p, 'ownGoal').any())

    def test_pad_during_teammates_block_and_stationary_control_do_not_pay(self):
        p = Play()
        p.f.events = torch.zeros(1, 4, 7)
        p.f.events[0, 0, 3] = 60.
        p.f.ball[:, 1] = -3200.
        p.x[:, 0, 19] = -1700./6000.
        self.assertGreater(float(p.pay(1)[0, 1]), 0.)
        self.assertFalse(part(p, 'pickup').any())
        p = Play()
        p.f.cars[:, 1, 0] = 120.
        p.pay(1)
        for _ in range(15):
            p.pay()
            self.assertFalse(part(p, 'possession').any())
        self.assertFalse(p.reward.paid.any())

    def test_controlling_car_only_gradual_symmetric_pressure_and_cap(self):
        p = Play(3)
        p.f.cars[:, 1, 0] = 120.
        p.f.ball[:, 3] = p.f.cars[:, 1, 3] = 250.
        p.pay(1)
        earnings = []
        for _ in range(155):
            p.f.ball[:, 0] += 250./15
            p.f.cars[:, 1, 0] += 250./15
            p.pay()
            payment = part(p, 'possession')[0]
            self.assertFalse(payment[[0, 2]].any())
            torch.testing.assert_close(payment[3:], (-payment[1]/3).expand(3))
            earnings.append(float(payment[1]))
        self.assertGreater(earnings[20], earnings[5])
        self.assertAlmostEqual(sum(earnings), .12, places=5)
        self.assertEqual(earnings[-1], 0.)
        p.f.cars[0, 1, 0] = 3000.
        p.pay()
        p.f.cars[0, 1, 0] = p.f.ball[0, 0]+120.
        p.pay(1)
        for _ in range(5):
            p.pay()
            self.assertFalse(part(p, 'possession').any())
        p.stop.fill_(True)
        p.pay()
        self.assertFalse(p.reward.paid.any())

    def test_short_carry_requires_real_motion_and_cannot_farm_a_loop(self):
        for seat, sign in ((0, 1), (1, -1)):
            p = Play(1)
            f = p.f
            # Keep both directions off the goal line. An own-net threat
            # breaks control and requires a new confirmed touch.
            f.ball[:, 0] = f.cars[:, seat, 0] = 1800.
            f.cars[:, seat, 1] = -120.*sign
            f.cars[:, seat, 4] = f.ball[:, 4] = 600.*sign
            p.pay(seat)
            def travel(step, ticks):
                result = 0.
                for _ in range(ticks):
                    f.ball[:, 1] += step*sign
                    f.cars[:, seat, 1] += step*sign
                    p.pay()
                    result += float(part(p, "possession")[0, seat])
                return result
            self.assertEqual(travel(0., 5), 0.)
            self.assertGreater(travel(40., 8), .015)
            f.cars[:, seat, 4] = f.ball[:, 4] = -600.*sign
            self.assertEqual(travel(-40., 8), 0.)
            f.cars[:, seat, 4] = f.ball[:, 4] = 600.*sign
            self.assertEqual(travel(40., 8), 0.)
            self.assertGreater(travel(40., 1), 0.)
            p.reward.reset()
            self.assertFalse(p.reward.carry_best.any())
            self.assertFalse(p.reward.carry_origin.any())

    def test_tangential_motion_and_untouched_ball_do_not_count_as_carries(self):
        p = Play(1, n=2)
        f = p.f
        f.cars[:, 0, 0] = 120.
        f.ball[:, 4] = 300.
        f.cars[0, 0, 3:5] = torch.tensor([300., 40.])
        f.cars[1, 0, 4] = 300.
        f.touched[0, 0] = 1.
        for _ in range(6):
            active = torch.ones_like(f.touched, dtype=torch.bool)
            _, paid = p.reward.possession(f, p.stop, active, f.scores)
            self.assertFalse(paid.any())
            f.touched.zero_()
            f.ball[:, 1] += 20.
            f.cars[:, 0, 1] += 20.

    def test_pickup_and_demo_are_event_based_and_seat_specific(self):
        p = Play()
        p.f.events = torch.zeros(1, 4, 7)
        p.f.events[0, 1, 0] = p.f.events[0, 3, 1] = 1.
        p.x[0, 3, 21] = .1
        p.f.cars[0, 3, 18] = 1.
        p.f.events[0, :, 3] = torch.tensor([12., 0., 100., 33.])
        p.pay()
        torch.testing.assert_close(part(p, 'demo'), torch.tensor([[0., .05, 0., -.05]]))
        torch.testing.assert_close(part(p, 'pickup'), torch.tensor([[.0003, 0., .0015, 0.]]))
        p.f.events.zero_()
        p.pay()
        self.assertFalse(part(p, 'pickup').any() or part(p, 'demo').any())

    def test_demo_requires_an_identifiable_challenger_or_threatened_keeper(self):
        for side in (0, 1):
            p = Play(size=3, n=5)
            a, b = 3*side, 3*(1-side)
            p.f.events = torch.zeros(5, 6, 7)
            p.f.events[:, a, 0] = p.f.events[:, b, 1] = 1.
            p.f.cars[:, b, 18] = 1.
            p.x[1:3, b, 1] = -.9
            p.x[2, b, 27] = 1.
            p.x[3:, b, 21] = .2
            p.f.events[4, a+1, 0] = p.f.events[4, b+1, 1] = 1.
            p.pay()
            demo = part(p, 'demo')
            torch.testing.assert_close(demo[:, a], torch.tensor([0., 0., .05, .05, 0.]))
            self.assertTrue((demo[:, b] == -.05).all())
            self.assertEqual((demo > 0).sum(), 2)

    def test_cut_blocks_approach_payments_but_not_the_result_or_another_car(self):
        p = Play()
        p.f.events = torch.zeros(1, 4, 7)
        p.x[0, :2, 4] = .6
        p.x[0, :2, 16] = .05
        p.x[0, :2, 21] = torch.tensor([.1, .2])
        p.x[0, 1, 26] = .5
        p.x[0, 1, 10] = .8
        p.pay()
        p.f.events[0, :2, 3] = 12.
        p.pay()
        self.assertAlmostEqual(float(part(p, 'rotation')[0, 1]), -.024)
        self.assertTrue(part(p, 'pickup')[0, 0] > 0)
        self.assertEqual(float(part(p, 'pickup')[0, 1]), 0.)
        p.x[0, 1, 26] = 0.
        p.f.events.zero_()
        p.f.ball[:, 4] = 1300.
        p.pay(1)
        self.assertGreater(float(p.reward.plays.quality[0, 1]), 0.)
        self.assertEqual(p.reward.blocked.tolist(), [[False, True, False, False]])
        self.assertFalse(p.reward.plays.pending.any())
        self.assertFalse((part(p, 'touch')+part(p, 'boost')).any())
        p.stop.fill_(True)
        p.pay(delta=torch.tensor([[1., 0.]]))
        self.assertEqual(float(part(p, 'team')[0, 1]), 6.)
        self.assertFalse(part(p, 'speed').any())

    def test_multiplier_applies_to_useful_credits_and_never_inflates_team_result(self):
        p = Play()
        p.f.ball[:, 4] = 2000.
        z = torch.zeros_like(p.f.touched)
        with patch.object(p.reward.mechanics, 'step', return_value=(z, z, z+1.1)):
            earned = p.pay(0)
            torch.testing.assert_close(part(p, 'bonus'), .05*part(p, 'touch'))
            torch.testing.assert_close(p.reward.credits.sum(-1), earned)
            p.stop.fill_(True)
            p.pay(delta=torch.tensor([[1., 0.]]))
            self.assertFalse(part(p, 'bonus').any())

    def test_forecast_only_ball_danger_cannot_reward_incidental_activity(self):
        p = Play()
        p.f.events = torch.zeros(1, 4, 7)
        p.f.events[0, 0, 3] = 100.
        p.x[:, :2, 27] = 1.  # A bank shot visible to the driver.
        self.assertFalse((p.pay()[:, :2] > 0).any())
        p.x[:, :2, 27] = 0.
        p.f.ball[:, 1] = -4000.
        p.f.ball[:, 4] = -900.
        self.assertFalse((p.pay()[:, :2] > 0).any())
