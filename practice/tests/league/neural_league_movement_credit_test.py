"""Adversarial examples for delayed and positional personal rewards."""
from math import cos, sin
from unittest import TestCase

from tests.league.neural_league_contests_test import Duel
from tests.league.neural_league_mechanics_test import Field
from tests.league.neural_league_rotation_test import Play


class MovementCredit(TestCase):
    def test_cover_expires_immediately_on_pressure_even_if_the_teammate_is_first(self):
        for size in (2, 3):
            p = Play(size)
            p.ball(vy=800.)
            p.car(0, 450., 2250., 1, eta=1.1)
            p.car(1, 0., 1380., eta=.4, opponent=1., vy=600.)
            self.assertEqual(float(p.run(count=45)[0, 0]), 0.)
            for eta, opponent in ((.40, .45), (.15, .35), (.65, .58)):
                p.car(1, 0., 1380., eta=eta, opponent=opponent, vy=600.)
                self.assertAlmostEqual(float(p.run()[0, 0]), -.0002)
            p.car(1, 0., 1380., eta=.4, opponent=1., vy=600.)
            self.assertEqual(float(p.run()[0, 0]), 0.)
            self.assertAlmostEqual(float(p.run(p.size)[0, 0]), -.0002)

    def test_chasing_the_first_car_from_deep_is_not_opening_a_pass_lane(self):
        for size in (2, 3):
            p = Play(size)
            for _ in range(2):
                p.run(size)  # New possession cannot validate the same bad approach.
                for i in range(5):
                    p.car(0, 0., 1200.+50.*i, vy=750.)
                    p.car(1, 100., -800.+100.*i, 1, eta=1.5, vy=1500.)
                    self.assertFalse(p.run()[2].any())
                p.ball(vy=1100.)
                self.assertFalse(p.run(0)[2].any())

    def test_running_a_circle_does_not_outscore_holding_an_outlet(self):
        for size in (2, 3):
            p = Play(size)  # Mirrors each position and action across both teams.
            paid = 0.
            for i in range(7):
                p.car(0, 0., 1200.+50.*i, vy=750.)
                angle = .35+.03*i
                p.car(1, 2000.*sin(angle), 1700.-2000.*cos(angle), 1,
                      vy=900.*sin(angle), eta=1.5)
                p.x[..., 3][p.mark(1)] = 900.*cos(angle)/2300.
                paid += float(p.run()[2, 1])
            self.assertEqual(paid, 0.)
            # A real teammate advance can still make that location useful.
            p.ball(vy=1100.)
            self.assertAlmostEqual(float(p.run(0)[2, 1]), .006)

    def test_moving_into_a_projected_pass_lane_is_useful(self):
        p = Play(2)
        paid = 0.
        for i in range(7):
            p.car(0, 0., 1200.+50.*i, vy=750.)
            p.car(1, 500.+60.*i, 100., 1, eta=1.5, target_x=2000., target_y=1500.)
            p.x[..., 3][p.mark(1)] = 900./2300.
            paid += float(p.run()[2, 1])
        self.assertAlmostEqual(paid, .018)

    def test_destroyed_contestants_cannot_collect_after_their_credit_chain_ended(self):
        for size in (1, 2, 3):
            for two_hits in (False, True):
                p = Duel(size)
                p.quiet(*([0, size] if two_hits else [0]))
                p.f.ball[0, 1], p.f.ball[0, 4] = 550., 1150.
                p.live[0, 0] = False
                p.f.cars[0, 0, 18] = 1.
                self.assertEqual(float(p.finish()[:, 0, 0].abs().sum()), 0.)

    def test_air_dribble_bump_must_clear_a_potential_blocker(self):
        for side in (0, 1):
            for lateral in (0., 115.):
                p = Field(2, side)
                for i in range(6):
                    p.carry(i, air=True, touch=i in (0, 5), lateral=110. if 1 < i < 5 else 0.)
                for i in range(1, 9):
                    p.ball[1] += 70.*p.d
                    p.car[1] += 80.*p.d
                    p.car[0] += lateral
                    p.car[3], p.car[4] = 15.*lateral, 1200.*p.d
                    p.car[2] = p.ball[2]-200.
                    _, skill, _ = p.advance(collision=i == 8)
                if lateral:
                    self.assertEqual(skill, 0.)
                else:
                    self.assertGreater(skill, .019)
