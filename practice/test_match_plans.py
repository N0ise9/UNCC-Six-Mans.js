"""Counterfactual lanes, team symmetry and selector boundaries."""
from dataclasses import replace
from math import pi
from unittest import TestCase

import numpy as np

from arena import Car, Frame
from match_plans import PLAN_WIDTH, plan
from match_policy import INDEX, read


def car(i, x, y, *, team=1, vx=0., vy=0., yaw=-pi/2):
    return Car(i, team, (x, y, 17.), (vx, vy, 0.), yaw, 40.)


STRIKER = car(0, 0., 2200., team=0, vy=1450., yaw=pi/2)
ATTACK = Frame(1., STRIKER, (), (0., 2500., 93.), (0., 0., 0.))


def evaluate(*others, **changes):
    f = replace(ATTACK, others=others, **changes)
    return plan(f, read(f))


class MatchPlans(TestCase):
    def test_blocked_goal_and_moving_keeper(self):
        open_goal = evaluate()
        self.assertEqual(open_goal.target("ground")[0], 0.)
        for side in (-1., 1.):
            goalie = car(1, side*300., 4800.)
            blocked = evaluate(goalie)
            self.assertLess(blocked.target("power_shot")[0]*side, 0.)
            self.assertLess(blocked.bias[INDEX["ground"]], open_goal.bias[INDEX["ground"]])
            self.assertGreater(blocked.bias[INDEX["control"]], blocked.bias[INDEX["ground"]])
            moving = evaluate(car(1, 0., 4700., vx=1400.*side, yaw=0. if side > 0 else pi))
            self.assertLess(moving.target("placement")[0]*side, 0.)
            self.assertEqual(evaluate(replace(goalie, demolished=True)).target("ground"),
                             open_goal.target("ground"))

    def test_mirror_changes_world_targets_only(self):
        def side(d):
            blue = d > 0
            me = car(0, 0., 2200.*d, team=int(not blue), vy=1450.*d, yaw=pi/2*d)
            keeper = car(1, 320.*d, 4800.*d, team=int(blue), yaw=-pi/2*d)
            return evaluate(keeper, me=me, ball=(0., 2500.*d, 93.),
                            pads=((150.*d, 2400.*d, False, 0.),))

        blue, orange = side(1), side(-1)
        np.testing.assert_allclose(blue.features, orange.features, atol=1e-6)
        np.testing.assert_allclose(blue.bias, orange.bias, atol=1e-6)
        for key in ("ground", "control", "corner_clear", "small_pads"):
            x, y, z = blue.target(key)
            self.assertEqual(orange.target(key), (-x, -y, z))

    def test_pass_avoids_a_cut_midway_and_leads_the_receiver(self):
        left = car(2, -1600., 3200., team=0, yaw=0.)
        right = car(3, 1600., 3200., team=0, yaw=pi)
        for side in (-1., 1.):
            defender = car(1, side*850., 2800.)
            result = evaluate(defender, left, right)
            self.assertLess(result.target("pass_play")[0]*side, 0.)
            self.assertGreater(result.bias[INDEX["pass_play"]], 0.)
        drifting = replace(right, vel=(300., 0., 0.))
        self.assertGreater(evaluate(drifting).target("pass_play")[0], right.pos[0])
        self.assertIsNone(evaluate(replace(right, demolished=True)).target("pass_play"))

    def test_clear_away_from_own_goal_and_keep_cover(self):
        for x in (-1020., 1020.):
            me = replace(STRIKER, pos=(x, -3850., 17.))
            p = evaluate(car(1, 0., -3300.), me=me, ball=(x, -3550., 93.),
                         velocity=(0., -650., 0.))
            gx, gy, _ = p.target("save")
            self.assertGreater(gx*x, x*x)
            self.assertGreater(gy, -3550.)
            self.assertGreater(p.bias[INDEX["save"]], p.bias[INDEX["ground"]])
        mate = car(3, 0., -1200., team=0, yaw=pi/2)
        support = evaluate(STRIKER, me=mate)
        self.assertIsNone(support.target("ground"))
        self.assertIsNone(support.target("joint_pass"))
        self.assertGreater(support.bias[INDEX["positioning"]], 0.)

    def test_risk_budget_depends_on_cover_and_clock(self):
        goalie = car(1, 0., 4800.)
        cover = car(2, -500., 800., team=0, yaw=pi/2)
        committed = replace(cover, pos=(-500., 3100., 17.))
        shot = INDEX["ground"]
        self.assertGreater(evaluate(goalie, cover).bias[shot],
                           evaluate(goalie, committed).bias[shot])
        ahead = evaluate(goalie, remaining=2., scores=(1, 0))
        behind = evaluate(goalie, remaining=2., scores=(0, 1))
        self.assertGreater(behind.bias[shot], ahead.bias[shot])

    def test_defender_vacating_the_lane_gives_room_to_carry(self):
        defender = car(1, 0., 3250.)
        contested = evaluate(defender)
        freed = evaluate(replace(defender, vel=(1700., 0., 0.), yaw=0.))
        self.assertLess(contested.bias[INDEX["control"]], 0.)
        self.assertGreater(freed.bias[INDEX["control"]], 0.)
        self.assertEqual(freed.target("control")[0], 0.)

    def test_low_boost_weighs_the_route_and_pad_timer(self):
        me = replace(STRIKER, pos=(0., 0., 17.), boost=5.)
        on_route = (100., 1100., False, 0.)
        detour = (600., -100., True, 0.)
        unavailable = (0., 200., False, 3.)
        p = evaluate(me=me, pads=(detour, unavailable, on_route))
        self.assertEqual(p.target("small_pads"), (100., 1100., 0.))
        self.assertEqual(p.target("boost"), p.target("small_pads"))
        self.assertGreater(p.bias[INDEX["small_pads"]], 0.)
        self.assertIsNone(evaluate(me=me, pads=(unavailable,)).target("small_pads"))

    def test_additive_prior_preserves_eligibility_and_observation(self):
        obs = read(ATTACK)
        before = obs.bias.copy()
        p = plan(ATTACK, obs)
        np.testing.assert_array_equal(obs.bias, before)
        self.assertGreaterEqual(p.count, 6)
        self.assertEqual(p.features.shape, (PLAN_WIDTH,))
        self.assertEqual(p.bias.shape, obs.bias.shape)
        for vector, bound in ((p.features, 1.), (p.bias, .7)):
            self.assertEqual(vector.dtype, np.float32)
            self.assertTrue(np.isfinite(vector).all())
            self.assertLessEqual(float(abs(vector).max()), bound)
        self.assertFalse(p.bias[before < -100].any())
        for idle in (evaluate(kickoff=True), evaluate(me=replace(STRIKER, demolished=True))):
            self.assertEqual(idle.count, 0)
            self.assertFalse(idle.bias.any())
            self.assertFalse(idle.features.any())
            self.assertIsNone(idle.target("ground"))
