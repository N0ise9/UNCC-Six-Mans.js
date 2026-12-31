"""Verify event credit, anti-farming and full-team incentives on both colors."""
from collections import Counter
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from match_priorities import (CONCEDE, DENIAL, FINISH, GOAL, OPPONENT, PASS, RESULT,
                              SAVE, SHOT, Objectives, potential)
from tests.match.test_match_outcomes import field


class Priorities(TestCase):
    def setUp(self):
        # Isolate event payouts from the telescoping field potential.
        self.enterContext(patch("match_priorities.potential", return_value=0.))
        self.reset()

    def reset(self, side=0):
        self.events = Counter()
        self.delayed = Counter()
        self.play = Objectives(side)

    def step(self, before, after, tick, **kwargs):
        def pay(i, when, value):
            self.delayed[i, when] += value
        return self.play.step(before, after, tick, self.events, pay, **kwargs)

    def test_all_cars_share_goal_delta_and_only_a_real_result_decides_the_game(self):
        self.assertGreater(CONCEDE, GOAL)
        for side in (0, 1):
            self.reset(side)
            stale = field(100, 0, scores=(3, 7))
            self.assertEqual(self.step(stale, field(100, 0), 0), [0.]*3)
            goals = (side == 0, side == 1)
            self.assertEqual(self.step(stale, field(5218, 2500, scores=goals), 1), [GOAL]*3)
            self.assertEqual(self.step(stale, field(-5218, -2500, scores=goals[::-1]), 2,
                                       terminal=True, result=-1), [-CONCEDE-RESULT]*3)

    def test_both_sides_pay_once_for_a_rival_dribble_then_credit_the_original_steal(self):
        for us in (0, 1):
            self.reset(us)
            idle = field(0, 0)
            for i in range(10):
                tap = field(0, 0, touched=(1-us,), close=(1-us,))
                self.assertEqual(self.step(idle, tap, i), [-OPPONENT if i == 2 else 0.]*3)
            for i in range(10, 19):
                keep = field(0, 0, touched=(us+2,), close=(us+2,))
                self.step(idle, keep, i)
            self.assertEqual(self.events["theirPossessions"], 1)
            self.assertEqual(self.events["ourPossessions"], 1)
            self.assertEqual(self.events["denials"], 1)
            self.assertEqual(self.delayed, {(1, 10): DENIAL})
            self.assertLess(DENIAL, OPPONENT)

    def test_contests_and_instant_blocks_cannot_farm_denial(self):
        for touches in ((1,), (0, 1)):
            self.reset()
            idle = field(0, 0)
            for i in range(20):
                touch = touches if i%4 == 0 else (0,) if i%4 == 1 else ()
                self.assertEqual(self.step(idle, field(0, 0, touched=touch, close=(0,)), i), [0.]*3)
            self.assertFalse(self.delayed)
            self.assertEqual(self.events["denials"], 0)
            self.assertEqual(self.events["theirPossessions"], 0)
            self.assertEqual(self.events["ourPossessions"], 1)

    def test_scoring_redirect_rewards_the_passer_at_release_and_all_teammates_at_goal(self):
        self.step(field(5100, 0, x=-1000), field(5100, 0, x=-920, vx=1400, touched=(0,)), 1)
        goal = field(5220, 2250, touched=(4,), scores=(1, 0))
        result = self.step(field(5100, 0, x=-100, vx=1370), goal, 9)
        self.assertEqual(self.events["assists"], 1)
        self.assertEqual(self.delayed, {(0, 1): FINISH+PASS})
        self.assertEqual(result, [GOAL, GOAL, GOAL+SHOT+FINISH])

    def settle_and_shoot(self, receiver=4):
        self.step(field(2600, 0, x=-1000), field(2600, 0, x=-920, vx=1400, touched=(0,)), 2)
        settle = field(2600, 60, x=-50, vx=1230, touched=(receiver,), close=(receiver,))
        self.step(field(2600, 0, x=-100, vx=1320), settle, 11)
        shot = field(2730, 2100, touched=(receiver,))
        self.step(settle, shot, 12)
        self.step(shot, field(3150, 2090), 15)

    def test_confirmed_pass_and_shot_only_become_an_assist_at_the_goal(self):
        self.settle_and_shoot()
        self.assertEqual(self.delayed, {(0, 2): PASS, (2, 12): SHOT})
        self.assertFalse(self.events["assists"])
        self.step(field(5100, 2030), field(5220, 2050, scores=(1, 0)), 37)
        self.assertEqual(self.events["assists"], 1)
        self.assertEqual(self.delayed, {(0, 2): PASS+FINISH, (2, 12): SHOT+FINISH})

    def test_deflection_retouch_solo_setup_and_expired_pass_do_not_claim_earlier_goal(self):
        for contact, receiver, tick in (((1,), 4, 38), ((4, 1), 4, 38), ((4,), 4, 38),
                                        ((), 0, 38), ((), 4, 60)):
            self.reset()
            self.settle_and_shoot(receiver)
            self.step(field(3500, 2080), field(3620, 2060, touched=contact), 20)
            self.step(field(5100, 2030), field(5220, 2050, scores=(1, 0)), tick)
            self.assertFalse(self.events["assists"])
            if contact or tick == 60:
                self.assertAlmostEqual(self.delayed[2, 12], SHOT)

    def test_verified_save_rewards_blocking_touch_but_no_credit_for_making_own_threat(self):
        for own in (False, True):
            self.reset()
            threat = field(-3970, -2500, touched=(0,) if own else ())
            if own:
                self.step(field(-3800, 0), threat, 0)
            blocked = field(-4100, 1800, touched=(2,))
            self.step(threat, blocked, 2)
            self.assertFalse(self.delayed)
            self.step(blocked, field(-3600, 1750), 6)
            self.assertEqual(self.delayed[1, 2], 0. if own else SAVE)
            self.assertEqual(self.events["saves"], int(not own))
            self.assertEqual(self.play.verified.save, None if own else (1, 2))

    def test_failed_save_never_earns_save_points(self):
        blocked = field(-4100, 1800, touched=(2,))
        self.step(field(-3970, -2500), blocked, 2)
        result = self.step(blocked, field(-5220, -2300, scores=(0, 1)), 6)
        self.assertFalse(self.delayed)
        self.assertEqual(result, [-CONCEDE]*3)


class Threat(TestCase):
    def test_danger_is_signed_on_both_colors_and_sitting_still_pays_nothing(self):
        for us in (0, 1):
            d = 1-2*us
            threat = field(-4100*d, -1700*d)
            safe = field(-4100*d, 1700*d)
            self.assertLess(potential(threat[us]), potential(safe[us]))
            tracker = Objectives(us)
            self.assertEqual(tracker.step(threat, threat, 0, Counter(), self.fail), [0.]*3)
            earned = tracker.step(threat, safe, 1, Counter(), self.fail)
            lost = tracker.step(safe, threat, 2, Counter(), self.fail)
            self.assertTrue(all(p > 0 for p in earned))
            self.assertEqual(earned, [-p for p in lost])
