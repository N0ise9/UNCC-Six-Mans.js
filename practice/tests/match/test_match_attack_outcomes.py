"""Delayed chance creation and controlled attacking progress on both teams."""
from collections import Counter
from dataclasses import replace
from unittest import TestCase

from match_outcomes import Outcomes
from tests.match.test_match_outcomes import field


class AttackOutcomes(TestCase):
    def start(self, side=0):
        self.side = side
        self.d = 1-2*side
        self.out = Outcomes(side)
        self.counts = Counter()
        self.credit = []

    def play(self, tick, before, after):
        def original(slot, when, amount):
            self.credit.append((slot, when, amount))
        self.out.step(before, after, ("play",)*3, tick, self.counts, original=original)
        return after

    def combination(self, side, relay=2, end=4):
        self.start(side)
        d = self.d
        self.play(0, field(1050*d, 0, x=1200),
                  field(1100*d, 1200*d, x=1200, touched=(side,)))
        self.play(10, field(1850*d, 1170*d, x=1200),
                  field(1850*d, 0, x=1100, vx=-1350, touched=(relay+side,)))
        return self.play(22, field(1850*d, 0, x=100, vx=-1290),
                         field(1950*d, 2200*d, touched=(end+side,)))

    def test_two_directed_links_pay_earlier_action_only_after_shot_is_real(self):
        for side in (0, 1):
            for relay, end in ((2, 4), (0, 0)):
                strike = self.combination(side, relay, end)
                self.assertFalse(self.credit)
                path = self.play(25, strike, field(2350*self.d, 2150*self.d))
                self.play(42, path, field(5220*self.d, 2100*self.d, scores=(1-side, side)))
                self.assertEqual(self.counts["shots"], 1)
                self.assertEqual(self.counts["createdShots"], 1)
                self.assertEqual(self.counts["buildupShots"], 1)
                self.assertEqual(self.credit.count((0, 0, .05)), 1)
                self.assertIn((relay//2, 10, .12), self.credit)
                self.assertIn((end//2, 22, .24), self.credit)

    def test_no_credit_for_blocked_wide_or_expired_buildup(self):
        for opts in (dict(touched=(1,)), dict(vx=1500), dict(touched=(0, 2))):
            strike = self.combination(0)
            self.play(23, strike, field(2050, 2180, **opts))
            self.assertFalse(self.credit)
            self.assertFalse(self.counts["buildupShots"])
        strike = self.combination(0)
        self.play(43, strike, field(4700, 2000))
        self.assertEqual(self.counts["createdShots"], 1)
        self.assertFalse(self.counts["buildupShots"])
        self.assertNotIn((0, 0, .05), self.credit)

    def test_receiver_carry_and_flick_keep_the_earlier_passer(self):
        self.start()
        self.play(0, field(1100, 0, x=950),
                  field(1100, 0, x=850, vx=-1400, touched=(4,)))
        current = self.play(9, field(1100, 0, x=100, vx=-1380),
                            field(1150, 800, close=(2,), touched=(2,)))
        for tick in range(10, 17):
            current = self.play(tick, current, field(1150+53*(tick-9), 800, close=(2,), touched=(2,)))
        strike = self.play(17, current, field(1630, 2300, touched=(2,)))
        self.play(20, strike, field(2010, 2240))
        self.assertEqual(self.counts["completedPasses"], 1)
        self.assertEqual(self.credit.count((2, 0, .05)), 1)
        self.assertIn((1, 9, .12), self.credit)
        self.assertIn((1, 17, .24), self.credit)

    def test_soft_reception_requires_same_receiver_in_control_before_strike(self):
        for close, shooter, expected in (((2,), 2, 1), ((), 2, 0), ((4,), 4, 0)):
            self.start()
            self.play(0, field(1800, 0, x=950),
                      field(1800, 0, x=870, vx=-950, touched=(0,)))
            self.play(12, field(1800, 0, x=140, vx=-920),
                      field(1800, 0, x=80, vx=-810, touched=(2,), close=(2,)))
            strike = self.play(16, field(1800, 0, x=-75, vx=-780, close=close),
                               field(1910, 2100, touched=(shooter,)))
            self.play(19, strike, field(2290, 2090))
            self.assertEqual(self.counts["buildupShots"], expected)
            self.assertEqual(self.credit.count((0, 0, .05)), expected)
            self.assertEqual(self.counts["shots"], 1)

    def frame(self, y, speed=1120, *, defender=1300, closing=-900, demolished=False,
              touch=(), close=(), x=900):
        d = self.d
        frames = field(y*d, speed*d, x=x, touched=touch, close=close)
        i = 1-self.side
        rival = replace(frames[i].me, pos=(x, defender*d, 17.), vel=(0., closing*d, 0.),
                        demolished=demolished)
        frames[i] = replace(frames[i], me=rival)
        return frames

    def breakaway(self, side=0, *, defender=1750, closing=-900, x=900, speed=1120):
        self.start(side)
        before = self.frame(1090, 0, defender=defender, closing=closing, x=x)
        car = replace(before[side].me, pos=(x, 880*self.d, 17.), vel=(0., 1210*self.d, 0.))
        before[side] = replace(before[side], me=car)
        return self.play(1, before, self.frame(1150, speed, defender=defender, x=x, touch=(side,)))

    def test_defender_must_be_beaten_then_control_or_verified_shot_follow(self):
        for side in (0, 1):
            self.breakaway(side)
            current = self.play(9, self.frame(1700), self.frame(1750, 780, touch=(side+2,), close=(side+2,)))
            for tick in range(10, 24):
                current = self.play(tick, current, self.frame(1750+52*(tick-9), 780, close=(side+2,)))
                self.assertEqual(self.counts["defendersBeaten"], int(tick >= 13))
            self.assertEqual(self.credit.count((0, 1, .045)), 1)
            self.assertFalse(self.counts["sustainedAttacks"])
            strike = self.breakaway(side, x=0, speed=2200)
            self.assertFalse(self.counts["defendersBeaten"])
            self.play(6, strike, self.frame(1880, 2180, x=0))
            self.assertEqual(self.counts["shots"], 1)
            self.assertEqual(self.counts["defendersBeaten"], 1)
            self.assertIn((0, 1, .045), self.credit)

    def test_escaping_requires_live_challenger_and_real_follow_through(self):
        for start, end in ((dict(closing=500), {}), (dict(defender=880), {}),
                           ({}, dict(defender=2400)), ({}, dict(demolished=True)),
                           ({}, dict(close=())), ({}, dict(touch=(1,)))):
            current = self.breakaway(**start)
            for tick in range(2, 14):
                current = self.play(tick, current, self.frame(
                    1150+75*(tick-1), **dict({"close": (0,)}, **end)))
            self.assertFalse(self.counts["defendersBeaten"])
            self.assertNotIn((0, 1, .045), self.credit)

    def test_sustained_attack_requires_control_and_cannot_be_farmed(self):
        for close, x in (((0,), 900), ((), 900), ((0,), 3200)):
            current = self.breakaway(closing=0, x=x)
            for tick in range(2, 33):
                current = self.play(tick, current, self.frame(
                    1150+75*(tick-1), close=close, touch=close, x=x))
            expected = int(bool(close) and x == 900)
            self.assertEqual(self.counts["sustainedAttacks"], expected)
            self.assertEqual(self.credit.count((0, 1, .03)), expected)

    def test_advancing_into_the_corner_does_not_count_as_sustained_attack(self):
        self.start()
        current = self.play(0, field(3340, 0), field(3400, 800, vx=1450, touched=(0,)))
        for tick in range(1, 23):
            current = self.play(tick, current,
                                field(3400+50*tick, 800, x=95*tick, vx=1450, close=(0,)))
        self.assertFalse(self.counts["sustainedAttacks"])
