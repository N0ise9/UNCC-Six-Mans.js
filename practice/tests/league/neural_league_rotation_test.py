"""Check attribution, timing and the two team perspectives."""
from math import cos, sin
from types import SimpleNamespace
from unittest import TestCase

import torch

from gpu_match import HZ
from league_rotation import Rotation


class Play:
    """Same play in two fields, blue attacking in one and orange in the other."""

    def __init__(self, size=2):
        self.size = size
        self.f = SimpleNamespace(c=2*size, ball=torch.zeros(2, 9),
                                 cars=torch.zeros(2, 2*size, 19),
                                 touched=torch.zeros(2, 2*size))
        self.x = torch.zeros(2, 2*size, 28)
        self.active = torch.zeros(2, 2*size, dtype=torch.bool)
        self.rotation = Rotation(self.f)
        self.ball()
        for i in range(size):
            self.car(i, 0., -1800.*i, eta=.3+i, rank=i)

    def ball(self, y=1700., vy=0.):
        self.target = y
        self.f.ball[:, 1] = torch.tensor([y, -y])
        self.f.ball[:, 4] = torch.tensor([vy, -vy])

    def car(self, seat, x, y, rank=0, eta=.3, opponent=1., vy=0., z=17.,
            boost=25., active=True, danger=False, target_x=0., target_y=None):
        if target_y is None:
            target_y = self.target
        for field, side in enumerate((1., -1.)):
            i = field*self.size+seat
            self.active[field, i] = active
            self.f.cars[field, i, :3] = torch.tensor([x*side, y*side, z])
            state = self.x[field, i]
            state[:3] = torch.tensor([x/4100., y/5200., z/2050.])
            state[4] = vy/2300.
            state[10] = boost/100.
            state[15:18] = torch.tensor([-x/8200., (self.target-y)/10400., (93.-z)/2050.])
            state[21:28] = torch.tensor([eta/3., target_x/4100., target_y/5200., 93./2050.,
                                         (opponent-eta)/4., rank/2., float(danger)])

    def mark(self, seat):
        event = torch.zeros_like(self.active)
        event[0, seat] = event[1, self.size+seat] = True
        return event

    def park(self, seat=0, y=-5400.):
        self.car(seat, 0., y, rank=seat)
        mask = self.mark(seat)
        self.f.cars[..., 10][mask] = self.f.cars[..., 1][mask].sign()
        self.f.cars[..., 16][mask] = 1.
        self.x[..., 7][mask] = 1. if y > 0. else -1.
        self.x[..., 11][mask] = 1.

    def run(self, *hits, count=1, **events):
        self.f.touched.zero_()
        for seat in hits:
            self.f.touched[0, seat] = self.f.touched[1, (seat+self.size) % self.f.c] = 1.
        for _ in range(count):
            values = self.rotation.step(self.x, self.f, self.active, **events)
        result = torch.stack((*values, self.rotation.net_idle))
        torch.testing.assert_close(result[:, 0, :self.size], result[:, 1, self.size:])
        assert not result[:, 0, self.size:].any() and not result[:, 1, :self.size].any()
        return result[:, 0, :self.size]


class RotationTests(TestCase):
    def test_wrong_side_relief_tracks_reachable_cover_and_immediate_threats(self):
        for size in (2, 3):
            p = Play(size)
            p.car(0, 0., 2300.)
            full = p.run(count=3*HZ)[0, 0]
            self.assertAlmostEqual(float(full)*HZ, -.003)
            p.car(1, 0., 1300., 1, eta=.8)
            self.assertEqual(p.run()[0, 0], 0.)
            p.ball(vy=-600.)
            self.assertEqual(p.run()[0, 0], full)
            p.ball(-100.)
            p.car(1, 0., -500., 1, eta=.8)
            self.assertEqual(p.run()[0, 0], full)
            p.ball()
            p.car(1, 0., 1300., 1, eta=.8)
            self.assertEqual(p.run(unsafe=p.mark(0))[0, 0], full)
            self.assertEqual(p.run(p.size)[0, 0], full)
            self.assertEqual(p.run()[0, 0], 0.)
            p.car(0, 0., 2300., danger=True)
            self.assertEqual(p.run()[0, 0], full)
            p.car(0, 0., 2300.)
            # A missing, late, beaten or overcommitted teammate cannot cover.
            for change in (dict(active=False), dict(eta=2., opponent=2.1),
                           dict(opponent=.5), dict(vy=1600.)):
                p.car(1, 0., 1300., 1, **(dict(eta=.8) | change))
                self.assertEqual(p.run()[0, 0], full)

    def test_net_idle_begins_after_three_full_seconds_in_either_goal(self):
        for size in (1, 2, 3):
            for y in (-5400., 5400.):
                p = Play(size)
                p.park(y=y)
                self.assertFalse(p.run(count=3*HZ)[3].any())
                # An incoming shot alone is not a save attempt.
                fee = p.run(unsafe=p.mark(0))[3]
                self.assertEqual(fee.count_nonzero(), 1)
                self.assertAlmostEqual(float(fee[0])*HZ, -.015)
                self.assertEqual(p.run(count=HZ)[3, 0], fee[0])
                self.assertEqual(p.run(0)[3, 0], 0.)
                self.assertFalse(p.run(count=3*HZ)[3].any())
                self.assertEqual(p.run()[3, 0], fee[0])
                self.assertEqual(p.run(collision=p.mark(0))[3, 0], 0.)
                self.assertEqual(p.run()[3, 0], 0.)

    def test_net_idle_excludes_line_holds_turns_and_movement(self):
        for column, value in [(0, 910.), (1, -5120.), (1, -6010.), (2, 125.), (16, 0.),
                              (10, 1.), (10, 0.), (3, 90.), (5, 100.)]:
            with self.subTest(column=column, value=value):
                p = Play(1)
                p.park()
                p.run(count=3*HZ)
                p.f.cars[0, 0, column] = value
                p.f.cars[1, 1, column] = -value if column in (0, 1, 3, 10) else value
                self.assertFalse(p.run()[3].any())
                self.assertFalse(p.rotation.net_ticks.any())
        p = Play(1)
        p.park()
        p.run(count=3*HZ)
        p.x[..., 3] = 120./2300.  # Stopped in this decision.
        self.assertFalse(p.run()[3].any())

    def test_wall_jitter_does_not_hide_an_idle_car_or_charge_a_real_turn(self):
        # An 8.5-second 2v2 hold near the back wall. Reproduce the narrow
        # observed movement and repeated angular impulses on both colors.
        p = Play(2)
        p.park(y=5925.)
        total = 0.
        for tick in range(128):
            angle = .02*sin(.9*tick)
            for field, sign in enumerate((1., -1.)):
                car = p.f.cars[field, field*p.size]
                car[0] = sign*(-513.-27.*tick/127)
                car[1] = sign*(5925.+sin(tick))
                car[3] = sign*35.*sin(tick)
                car[8] = .41 if tick%10 == 0 else -.06
                car[9] = sign*sin(angle)
                car[10] = sign*cos(angle)
            cost = float(p.run()[3, 0])
            self.assertAlmostEqual(cost, -.001 if tick >= 3*HZ else 0.)
            total += cost
        self.assertAlmostEqual(total, -.083)
        for field, sign in enumerate((1., -1.)):
            car = p.f.cars[field, field*p.size]
            car[9], car[10] = sign*sin(.31), sign*cos(.31)
        self.assertFalse(p.run()[3].any())
        self.assertEqual(int(p.rotation.net_ticks.max()), 1)

    def test_net_idle_allows_jitter_but_restarts_for_slow_drift_or_turn(self):
        p = Play(3)
        for seat in range(3):
            p.park(seat)
        for tick in range(3*HZ+1):
            for field, side in enumerate((1, -1)):
                cars = p.f.cars[field, field*3:]
                cars[0, 0] = side*(tick % 2)
                cars[1, 0] = side*2*tick
                cars[1, 3] = side*2*HZ
                cars[2, 9] = side*sin(.01*tick)
                cars[2, 10] = -side*cos(.01*tick)
                cars[2, 8] = .01*HZ
            fees = p.run()[3]
        torch.testing.assert_close(fees, torch.tensor([-.001, 0., 0.]))

    def test_net_idle_resets_only_affected_seats_and_clears_graph_warmup_in_place(self):
        p = Play()
        p.park(0)
        p.park(1, 5400.)
        p.run(count=3*HZ)
        r = p.rotation
        # Reward masks a whole field on kickoff and a single car on demo.
        active = p.active.clone()
        active[0] = False
        active[1, 2] = False
        r.step(p.x, p.f, active)
        self.assertEqual(r.net_idle.count_nonzero(), 1)
        self.assertLess(r.net_idle[1, 3], 0.)
        r.step(p.x, p.f, p.active)
        self.assertEqual(r.net_idle.count_nonzero(), 1)
        self.assertEqual(r.net_ticks[0, 0], 1)
        self.assertEqual(r.net_ticks[1, 2], 1)
        buffers = (r.net_ticks, r.net_position, r.net_nose, r.net_idle)
        r.reset()
        self.assertFalse(any(t.any() for t in buffers))
        self.assertFalse(p.run(count=3*HZ)[3].any())
        self.assertEqual(p.run()[3].count_nonzero(), 2)

    def test_shared_approach_geometry_matches_standalone_rotation(self):
        p = Play()
        p.car(0, 0., 1300., vy=900.)
        p.car(1, 0., 1050., 1, eta=.55, vy=1100.)
        expected = p.run(count=2)
        self.assertLess(expected[1, 1], 0.)
        p.rotation.reset()
        velocity = p.x[..., 3:6]*2300.
        delta = p.x[..., 15:18]*p.rotation.offset
        gap = delta.norm(dim=-1)
        approach = (velocity*(delta/gap.clamp_min(1.)[..., None])).sum(-1)
        p.x[..., 3:6] = p.x[..., 15:18] = 0.  # Ensure the shared inputs are used.
        actual = p.run(count=2, geometry=(delta, gap, velocity, approach))
        torch.testing.assert_close(actual, expected)

    def test_wrong_side_grows_then_saturates_and_the_back_quarter_is_exempt(self):
        for size in (1, 2, 3):
            p = Play(size)
            p.car(0, 0., 2300.)
            self.assertFalse(p.run(count=6).any())
            early = p.run()[0, 0]
            late = p.run(count=3*HZ)[0, 0]
            self.assertTrue(0 > early > late)
            self.assertAlmostEqual(float(late)*HZ, -.003)
            self.assertEqual(late, p.run()[0, 0])
            p.ball(-3950.)
            p.car(0, 0., -2560.)
            self.assertEqual(p.run(count=10)[0, 0], 0.)
            p.car(0, 0., -2400.)
            self.assertLess(p.run(count=7)[0, 0], 0.)
            p.rotation.reset()
            self.assertEqual(p.run()[0, 0], 0.)

    def test_receiver_needs_a_clean_live_pass_and_a_run_to_the_forecast_point(self):
        p = Play()
        p.ball(vy=1350.)
        p.car(0, 0., 1540., vy=1000.)
        p.car(1, -500., 1960., 1, eta=.8, vy=800., target_y=2750.)
        self.assertLess(p.run(count=7)[0, 1], 0.)
        for touches in [(1,), (0, 1), (0, p.size)]:
            self.assertLess(p.run(*touches)[0, 1], 0.)
        p.run(0)
        self.assertEqual(p.run(count=HZ-1)[0, 1], 0.)
        self.assertLess(p.run()[0, 1], 0.)
        p.run(0)
        self.assertLess(p.run(p.size)[0, 1], 0.)
        self.assertLess(p.run()[0, 1], 0.)
        for change in (dict(vy=0.), dict(vy=-500.), dict(eta=2.), dict(opponent=.1),
                       dict(target_y=1750.), dict(danger=True)):
            with self.subTest(change=change):
                run = dict(eta=.8, vy=800., target_y=2750.)
                p.car(1, -500., 1960., 1, **(run | change))
                self.assertLess(p.run(0)[0, 1], 0.)

    def test_short_first_car_attack_requires_live_cover_and_a_winnable_race(self):
        for size in (1, 2, 3):
            p = Play(size)
            p.car(0, 0., 2120., vy=-650., eta=.5)
            cost = p.run(count=7)[0, 0]
            if size == 1:
                self.assertLess(cost, 0.)
                continue
            self.assertEqual(cost, 0.)
            self.assertLess(p.run(unsafe=p.mark(0))[0, 0], 0.)
            p.car(0, 0., 2120., vy=-650., eta=.5, opponent=.1)
            self.assertLess(p.run()[0, 0], 0.)
            p.car(0, 0., 2120., vy=-650., eta=.5)
            for seat in range(1, size):
                p.car(seat, 0., 1300., seat, active=False)
            self.assertLess(p.run()[0, 0], 0.)
            p.car(1, 0., 1300., 1, vy=1600.)  # About to overtake the ball too.
            self.assertLess(p.run()[0, 0], 0.)

    def test_support_can_meet_a_backboard_return_with_cover(self):
        p = Play(3)
        p.ball(4100., 1350.)
        # Contested cover. The forecast rebound itself must justify the run.
        p.car(0, 0., 2800., eta=.95)
        p.car(1, 0., 4350., 1, vy=500., eta=1., target_y=4650.)
        self.assertEqual(p.run(count=7)[0, 1], 0.)
        p.car(1, 0., 4350., 1, vy=500., eta=1., target_y=5200.)
        self.assertLess(p.run()[0, 1], 0.)  # Forecast goes through the opening.
        p.car(1, 0., 4350., 1, vy=500., eta=1., target_y=4650.)
        p.ball(4100., 250.)  # Cannot reach the board before this intercept.
        self.assertLess(p.run()[0, 1], 0.)
        p.ball(4100., -810.)
        p.car(1, 0., 4350., 1, vy=-730., eta=1., target_y=3300.)
        self.assertEqual(p.run()[0, 1], 0.)
        p.active &= p.mark(1)
        self.assertLess(p.run()[0, 1], 0.)

    def test_actual_mechanic_or_defender_hit_allows_only_a_short_follow_through(self):
        p = Play()
        p.ball(2700., 1200.)
        p.car(0, 0., 3930.)
        self.assertLess(p.run(count=7)[0, 0], 0.)
        for event in (dict(skill=.02*p.mark(0)), dict(collision=p.mark(0))):
            self.assertEqual(p.run(**event)[0, 0], 0.)
            self.assertEqual(p.run(count=7)[0, 0], 0.)
            self.assertLess(p.run()[0, 0], 0.)
            self.assertLess(p.run(unsafe=p.mark(0), **event)[0, 0], 0.)
            self.assertLess(p.run()[0, 0], 0.)
        p.car(0, 3200., 3930.)
        self.assertLess(p.run(collision=p.mark(0))[0, 0], 0.)
        p.car(0, 0., 3930.)
        p.ball(2700., 500.)  # The ball would reach this defender too late.
        self.assertLess(p.run(collision=p.mark(0))[0, 0], 0.)
        p.ball(2700., -1200.)
        self.assertLess(p.run(collision=p.mark(0))[0, 0], 0.)

    def test_exemptions_share_a_limit_and_do_not_restart_the_ramp(self):
        p = Play(1)
        p.car(0, 0., 3100., vy=-1200.)
        self.assertEqual(p.run(count=HZ)[0, 0], 0.)
        p.car(0, 0., 2100.)
        self.assertLess(p.run()[0, 0], 0.)
        self.assertEqual(p.run(skill=.001*p.mark(0), count=HZ)[0, 0], 0.)
        self.assertLess(p.run(skill=.001*p.mark(0))[0, 0], 0.)
        p.active.zero_()
        p.run()
        p.car(0, 0., 2100.)
        self.assertLess(p.run(count=7)[0, 0], 0.)
        p.car(0, 0., 2100., vy=-1200.)
        self.assertEqual(p.run()[0, 0], 0.)
        p.ball(-1600.)
        p.car(0, 0., -300., vy=-1200.)
        self.assertLess(p.run()[0, 0], 0.)

    def test_returning_through_the_play_still_costs_a_cut_and_crowding(self):
        p = Play()
        p.car(0, 0., 1480., vy=900.)
        p.car(1, 0., 1970., 1, eta=.55, vy=-1100.)
        self.assertAlmostEqual(float(p.run(count=2)[1, 1]), -.024)
        cost = p.run(count=5)
        self.assertEqual(cost[0, 1], 0.)
        self.assertAlmostEqual(float(cost[2, 1])*HZ, -.006)

    def test_single_car_miss_cannot_earn_support_or_cut_credit(self):
        p = Play(1)
        p.car(0, 0., 1400., vy=900.)
        p.run(0)
        p.car(0, 0., 2100., 1, eta=2., opponent=.1, boost=0.)
        self.assertFalse(p.run(count=HZ)[1:].any())
        self.assertFalse(p.rotation.cut_window.any())

    def test_only_sustained_cut_overlapping_a_better_commitment_gets_penalized(self):
        for size in (2, 3):
            p = Play(size)
            p.car(0, 0., 1300., vy=900.)
            p.car(1, 0., 1050., 1, eta=.55, vy=1100.)
            self.assertFalse(p.run().any())
            cost = p.run()[1]
            self.assertAlmostEqual(float(cost[1]), -.024)
            self.assertEqual(cost.count_nonzero(), 1)
            self.assertFalse(p.run(count=HZ)[1].any())
            for change in [dict(vy=-1100.), dict(eta=.2), dict(danger=True),
                           dict(active=False), dict(target_x=1400.)]:
                p.rotation.reset()
                p.car(1, 0., 1050., 1, **dict(dict(eta=.55, vy=1100.), **change))
                self.assertFalse(p.run(count=2)[1].any())
            p.rotation.reset()
            p.car(0, 0., 1300., vy=-900.)
            p.car(1, 0., 1050., 1, eta=.55, vy=1100.)
            self.assertFalse(p.run(count=2)[1].any())

    def test_crowding_only_costs_support_in_attack_and_allows_crossing(self):
        p = Play(3)
        p.car(0, 0., 1300.)
        p.car(1, 250., 1300., 1)
        p.car(2, 0., 1300., 2, z=1000.)
        self.assertFalse(p.run(count=5).any())
        cost = p.run()[2]
        self.assertAlmostEqual(float(cost[1])*HZ, -.006)
        self.assertEqual(cost.count_nonzero(), 1)
        p.car(0, 0., 1300., active=False)
        self.assertFalse(p.run()[2].any())
        p.car(0, 0., -1300.)
        p.car(1, 250., -1300., 1)
        self.assertFalse(p.run(count=HZ)[2].any())

    def test_spacing_needs_live_reachable_support_and_a_real_teammate_advance(self):
        p = Play(3)
        p.ball(vy=1000.)
        p.car(0, 0., 1460., vy=500.)
        p.car(1, 900., 50., 1, eta=1.4)
        p.car(2, -750., -1400., 2, eta=2.4)
        self.assertFalse(p.run(count=2*HZ).any())
        paid = p.run(0)[2]
        torch.testing.assert_close(paid, torch.tensor([0., .006, .006]))
        self.assertFalse(p.run(0).any())
        p.run(count=HZ)
        self.assertFalse(p.run(0, 1).any())
        p.ball(vy=-1100.)
        p.run(count=HZ)
        self.assertFalse(p.run(0).any())
        p.ball(vy=1100.)
        p.car(1, 900., 50., 1, eta=3.)
        p.car(2, -750., -3300., 2, eta=2.4)
        p.run(count=HZ)
        self.assertFalse(p.run(0).any())

    def test_cut_window_tracks_the_actor_across_role_change_and_expires_or_clears(self):
        for case in ["expiry", "danger", "unsafe", "demo", "restart", "mate", "opponent"]:
            with self.subTest(case=case):
                p = Play(3)
                p.car(0, 0., 1300., vy=900.)
                p.car(1, 0., 1050., 1, eta=.55, vy=1100.)
                window = p.rotation.cut_window
                p.run()
                self.assertFalse(window.any())
                p.run()
                self.assertTrue(torch.equal(window, p.mark(1)))
                p.car(1, 0., 1450., active=case != "demo", danger=case == "danger")
                p.car(0, 0., 850., 1, eta=.9)
                if case == "expiry":
                    p.run(1)
                    p.run(count=round(.8*HZ)-1)
                    self.assertTrue(torch.equal(window, p.mark(1)))
                    p.run()
                elif case == "restart":
                    p.rotation.reset()
                elif case in ("mate", "opponent"):
                    p.run(0 if case == "mate" else p.size)
                else:
                    p.run(unsafe=p.mark(1) if case == "unsafe" else None)
                self.assertFalse(window.any())

    def test_moving_support_with_a_playable_angle_is_paid_once_per_play(self):
        for case in ["opening", "parked", "no_lead", "unsafe", "bump", "too_far"]:
            with self.subTest(case=case):
                p = Play()
                p.car(0, 0., 1200., vy=-800. if case == "no_lead" else 800.)
                earned = []
                for step in range(7):
                    y = -100. if case == "parked" else -100.+50.*step
                    p.car(1, 3400. if case == "too_far" else 1000., y, 1, eta=1.3, vy=750.)
                    earned.append(float(p.run(collision=p.mark(1) if case == "bump" else None,
                                              unsafe=p.mark(1) if case == "unsafe" else None)[2, 1]))
                self.assertAlmostEqual(sum(earned), .018 if case == "opening" else 0.)
                self.assertEqual(sum(earned[:2]), 0.)
                p.ball(vy=1000.)
                self.assertAlmostEqual(float(p.run(0)[2, 1]), .006 if case == "parked" else 0.)

    def test_chasing_a_committed_teammate_never_earns_the_support_bonus(self):
        p = Play()
        p.car(0, 0., 1450., vy=700.)
        for y in (0., 100., 200., 300., 400.):
            p.car(1, 0., y, 1, eta=1., vy=1500.)
            self.assertFalse(p.run()[2].any())

    def test_last_back_recovers_a_live_lane_without_credit_for_a_drifting_ball(self):
        for case in ["lateral", "home", "drift", "away", "unpressured"]:
            with self.subTest(case=case):
                p = Play()
                p.ball(-1000.)
                p.car(0, 0., -300.)
                wide = case in ("lateral", "away", "unpressured")
                p.car(1, 1320. if wide else 0., -1500. if wide else -1050., 1, eta=1.4,
                      opponent=2. if case == "unpressured" else .7)
                p.run()
                if case == "drift":
                    p.ball(-650.)
                for i in range(3):
                    x = 1500. if case == "away" else 700.-50.*i if wide else 0.
                    y = -1500. if wide else -1050. if case == "drift" else -1550.-50.*i
                    p.car(1, x, y, 1, eta=1.4, vy=-750., opponent=2. if case == "unpressured" else .7)
                    paid = p.run()[2]
                self.assertAlmostEqual(float(paid[1]), .025 if case in ("home", "lateral") else 0.)
                self.assertFalse(p.run()[2].any())
                p.run(p.size)
                self.assertFalse(p.run()[2].any())

    def test_handoff_into_playable_support_is_independent_of_remaining_boost(self):
        for size in (2, 3):
            for boost in (0., 25., 100.):
                p = Play(size)
                p.car(1, 0., 1250., eta=.5, vy=750.)
                earned = []
                for y in range(2300, -100, -100):
                    p.car(0, 0., y, 1, eta=1.7, opponent=.65, boost=boost, vy=-1500.)
                    earned.append(float(p.run()[1, 0]))
                self.assertAlmostEqual(sum(earned), .035)
                self.assertAlmostEqual(earned[-3], .035)

    def test_rotation_requires_a_real_priority_change_and_a_safe_return(self):
        for case in ["wide", "can_block", "no_help", "no_play", "danger", "abandoned", "stale",
                     "winning", "inactive", "restart", "stationary", "interrupted", "idle_mate"]:
            with self.subTest(case=case):
                p = Play()
                p.car(0, 0., 1550.)
                if case != "no_play":
                    p.run(0)
                p.car(1, 0., 1250., eta=.5, active=case != "no_help", vy=0. if case == "idle_mate" else 750.)
                p.car(0, 0. if case == "can_block" else 1300., 1000., 1,
                      eta=.2 if case == "winning" else 1.7, opponent=.65, danger=case == "danger")
                self.assertFalse(p.run()[1].any())
                if case == "inactive":
                    p.active.zero_()
                    p.run()
                if case == "restart":
                    p.rotation.reset()
                if case == "abandoned":
                    p.car(1, 0., 1250., eta=.5, vy=-750.)
                if case == "stale":
                    p.car(1, 0., 1250., eta=.5)
                    p.run(count=HZ)
                if case == "interrupted":
                    p.run(p.size)
                p.car(0, 0., 1000. if case == "stationary" else 50., 1, eta=1.45, vy=-900.)
                reward = p.run(count=3)[1]
                self.assertAlmostEqual(float(reward[0]), .035 if case == "wide" else 0.)
                self.assertEqual(float(reward[1]), 0.)
                self.assertFalse(p.run()[1].any())
