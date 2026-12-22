"""Team play credit follows only the measured consequences of an active approach."""
from collections import Counter
from dataclasses import replace
from math import pi
from random import Random
from types import SimpleNamespace
from unittest import TestCase

from arena import Car, Controls, Frame
from neural_field_play import Sequence, report
from neural_play import Arena, threat


class SequenceTests(TestCase):
    def begin(self, size=1, team=0, *, passive=False, coast=False, recover=False,
              crowd=False, role="first", kickoff=False, contact=True, covered=True, shot=False):
        self.stats = Counter()
        self.seq = Sequence(size)
        self.rewards = [0.] * size
        self.attack = SimpleNamespace(owner=0, helper=None)
        self.roles = [role] + ["last"] * (size-1)
        self.tick = 0
        self.d = d = 1 - 2*team
        self.before = None
        for t in range(12):
            y = -1150 + 60*t + 3*t*t
            z = max(17, 180 - 35*t) if recover else 17
            speed = 1500 if coast else 900 + 90*t
            me = Car(0, team, (0, d*y, z), (0, d*speed, 0), d*pi/2, 20, grounded=z <= 17)
            players = [me]
            for j in range(1, size):
                y = -190 if crowd else -2100 if covered else 2000
                players.append(replace(me, id=j, pos=(0, d*y, 17), grounded=True, vel=(0, 0, 0)))
            hit = t == 11 and contact
            frames = [Frame(t/15, c, (), (0, 0, 93), (0, d*1425*hit, 0),
                            touched=hit and i == 0, kickoff=kickoff and t < 11)
                      for i, c in enumerate(players)]
            if t == 0:
                self.before = frames
                continue
            cmd = Controls() if passive else Controls(throttle=1., pitch=.7)
            self.step(frames, cmd, shot=(0, 11, ()) if shot and hit else None)

    def step(self, frames, command=Controls(throttle=1.), *, hit=False, goal=0, shot=None):
        self.tick += 1
        self.seq.step(self.tick, self.before, frames, [command]*len(frames), self.roles,
                      hit, goal, self.attack, shot, self.rewards, self.stats, threat)
        self.before = frames

    def carry(self, steps=6):
        for _ in range(steps):
            y = (self.tick - 10)*95*self.d
            frames = [replace(f, ball=(0, y, 93), touched=False) for f in self.before]
            car = replace(frames[0].me, pos=(0, y - 152*self.d, 17), vel=(0, 1425*self.d, 0))
            frames[0] = replace(frames[0], me=car)
            self.step(frames)

    def test_efficiency_and_recovery_need_safe_advance_on_both_sides(self):
        for size in (1, 2, 3):
            for team in (0, 1):
                self.begin(size, team, recover=True)
                self.carry(4)
                self.assertEqual(sum(self.rewards), 0)
                self.carry()
                gains = list(self.rewards)
                self.assertGreater(gains[0], .055)
                self.assertEqual(sum(gains[1:]), 0)
                self.carry()
                self.assertEqual(self.rewards, gains)
                self.assertEqual(report(self.stats)[size - 1], dict(
                    size=size, approaches=1, controlled=1, advanced=1, recoveries=1, shots=0, goals=0))

    def test_reject_inactive_or_unsafe_approaches(self):
        for flags in (dict(passive=True), dict(coast=True), dict(crowd=True), dict(role="last"),
                      dict(kickoff=True), dict(contact=False), dict(covered=False)):
            self.begin(size=2, **flags)
            self.carry()
            self.assertFalse(self.stats, flags)
            self.assertEqual(sum(self.rewards), 0)

    def test_rivals_double_commits_and_demolitions_break_the_chain(self):
        for case in ("rival", "both", "demo", "danger", "unrelated"):
            self.begin(2)
            frames = [replace(f, touched=case == "both") for f in self.before]
            if case == "demo":
                frames[0] = replace(frames[0], me=replace(frames[0].me, demolished=True))
            if case == "danger":
                frames = [replace(f, velocity=(0, -2600, 0)) for f in frames]
            if case == "unrelated":
                frames[1] = replace(frames[1], touched=True)
            self.step(frames, hit=case == "rival")
            self.carry()
            self.assertEqual(self.stats, {"field_2_approaches": 1}, case)
            self.assertEqual(sum(self.rewards), 0)

    def test_only_verified_shot_and_its_own_conversion_earn_credit(self):
        self.begin(shot=True)
        self.assertEqual(self.stats["field_1_shots"], 1)
        self.assertGreater(self.rewards[0], 0)
        shot_reward = self.rewards[0]
        self.step([replace(self.before[0], touched=False)], shot=(0, 11, ()), goal=1)
        self.assertGreater(self.rewards[0], shot_reward)
        self.assertLessEqual(self.rewards[0], .24)
        self.assertEqual(self.stats["field_1_goals"], 1)
        for case in ("stale", "rival", "other", "untouched"):
            self.begin()
            shot = (0, self.tick if case == "stale" else self.tick+1, ())
            self.step([replace(self.before[0], touched=False)], hit=case == "rival",
                      goal=1, shot=shot if case != "other" else None)
            self.assertEqual(sum(self.rewards), 0)

    def test_credit_is_capped_even_after_repeated_challenges(self):
        self.begin(shot=True)
        self.seq.budget = .012
        prior = self.rewards[0]
        self.step([replace(self.before[0], touched=False)], shot=(0, 11, ()), goal=1)
        self.assertAlmostEqual(self.rewards[0] - prior, .012)
        self.assertEqual(self.seq.budget, 0.)

    def test_active_pass_shares_credit_with_its_receiver_only(self):
        self.begin(size=3)
        self.carry(2)
        frames = [replace(f, ball=(0, 780, 93)) for f in self.before]
        frames[1] = replace(frames[1], touched=True, me=replace(frames[1].me, pos=(520, 700, 17)))
        self.attack = SimpleNamespace(owner=1, helper=(0, 11))
        self.step(frames)
        self.assertEqual(self.stats["field_3_advanced"], 1)
        self.assertGreater(self.rewards[0], 0)
        self.assertEqual(self.rewards[0], self.rewards[1])
        self.assertEqual(self.rewards[2], 0)

    def test_no_delayed_payments_on_lost_control(self):
        self.begin()
        for _ in range(22):
            self.step([replace(self.before[0], touched=False, ball=(0, 1150, 93))])
        self.carry()
        self.assertEqual(self.stats, {"field_1_approaches": 1})
        self.assertEqual(sum(self.rewards), 0)

    def test_arena_explicit_opt_in_and_reset(self):
        weights = dict(live={}, prior={}, timing={}, replays={})
        levels = dict(gameplay=True, retention=True, finishing=True)
        field = Arena(3, Random(44), lane="matches")
        field.reset(weights, [], [], levels)
        self.assertIsNone(field.sequence)
        field.reset(weights, [], [], levels | dict(field_play=True))
        original = field.sequence
        self.assertIsInstance(original, Sequence)
        field.act_team([Controls()]*3)
        field.new_play(after_goal=True)
        self.assertIsNot(original, field.sequence)
        field.reset(weights, [], [], levels)
        self.assertIsNone(field.sequence)
