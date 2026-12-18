"""Causal play rewards, attribution and negative controls."""
from collections import Counter
from dataclasses import replace
from random import Random
from unittest import TestCase

import numpy as np

from arena import Car, Controls, Frame
from neural_features import V4_WIDTH, V5_WIDTH
from neural_play import Arena, threat
from neural_sequences import Attack, adapt, guidance, outlet_run, reinforce, report


def frame(i=0, y=1200., speed=800., *, hit=False, x=0., side=0):
    d = 1 if side == 0 else -1
    car = Car(2*i + side, side, (x, (y - 130)*d, 17.), (0., d*800, 0.), d*1.57, 40)
    return Frame(0., car, (), (x, y*d, 93.), (0., speed*d, 0.), touched=hit)


TURN = Controls(1., steer=1.)


class SequenceTests(TestCase):
    def run_carry(self, side=0, command=TURN, blocked=False):
        play, rewards = Attack(1), [0.]
        prior = frame(speed=0, side=side)
        for tick in range(1, 24):
            now = frame(y=1200 + max(0, tick-3) * 60, speed=800 if tick >= 3 else 0,
                        hit=tick == 3, side=side)
            play.step(tick, [prior], [now], [command], blocked and tick == 6, 0, rewards, threat)
            prior = now
        return play, rewards, prior

    def test_control_and_progress_once_then_shot_and_real_goal_both_colors(self):
        for side in (0, 1):
            play, rewards, prior = self.run_carry(side)
            self.assertEqual(play.stages, {"controlled", "advanced"})
            self.assertAlmostEqual(rewards[0], .20)
            shot = frame(y=2500, speed=2200, hit=True, side=side)
            play.step(24, [prior], [shot], [TURN], False, 0, rewards, threat)
            self.assertIn("shots", play.stages)
            self.assertNotIn("goals", play.stages)
            finish = replace(shot, touched=False, ball=(0, 5230*shot.me.direction, 93))
            play.step(41, [shot], [finish], [TURN], False, 1, rewards, threat)
            self.assertAlmostEqual(rewards[0], .73)
            self.assertEqual(play.confirmed, [(0, 17)])
            stats = Counter()
            play.record(stats)
            self.assertEqual(stats["build_1_goals"], 1)
            self.assertEqual(stats["build_1_starts"], 1)

    def test_passive_or_straight_contacts_and_interceptions_do_not_unlock_progress(self):
        for cmd, blocked in ((Controls(), False), (Controls(1.), False), (TURN, True)):
            play, rewards, prior = self.run_carry(command=cmd, blocked=blocked)
            play.step(24, [prior], [frame(y=2500, speed=2200, hit=True)], [TURN], False, 1, rewards, threat)
            self.assertFalse(play.stages)
            self.assertEqual(rewards, [0.])

    def test_own_goal_block_or_unrelated_touch_cannot_count_as_finish(self):
        for blocked, scored, deflected in ((True, 1, False), (False, -1, False), (False, 1, True)):
            play, rewards, prior = self.run_carry()
            shot = frame(y=2500, speed=2200, hit=True)
            play.step(24, [prior], [shot], [TURN], False, 0, rewards, threat)
            follow = replace(shot, touched=deflected, velocity=(1800, 1400, 0))
            play.step(25, [shot], [follow], [TURN], blocked, scored, rewards, threat)
            self.assertNotIn("goals", play.stages)
            self.assertAlmostEqual(rewards[0], .41)

    def test_one_touch_finish_credits_passer_only_for_unbroken_active_reception(self):
        for mode in ("finish", "blocked", "idle", "double", "timeout"):
            play, rewards = Attack(2), [0., 0.]
            first = frame(speed=0)
            other = replace(first, me=replace(frame(1, 2000).me, vel=(0, 100, 0)))
            for tick in (1, 2):
                play.step(tick, [first, other], [first, other], [TURN]*2, False, 0, rewards, threat)
            launch = replace(first, velocity=(0, 1150, 0))
            mate = replace(launch, me=other.me)
            play.step(3, [first, other], [replace(launch, touched=True), mate], [TURN]*2,
                      False, 0, rewards, threat)
            before = frame(1, 2160, speed=1150)
            after = frame(1, 2240, speed=2300, hit=True)
            if mode == "idle":
                before = replace(before, me=other.me)
                after = replace(after, me=other.me)
            end = 42 if mode == "timeout" else 16
            for tick in range(4, end):
                ball = (0, 1200 + 1150 * (tick - 3) / 15, 93.)
                play.step(tick, [launch, mate], [replace(launch, ball=ball), replace(mate, ball=ball)], [TURN]*2,
                          tick == 8 and mode == "blocked", 0, rewards, threat)
            play.step(end, [launch, before], [replace(launch, touched=mode == "double"), after],
                      [TURN]*2, False, 0, rewards, threat)
            if mode == "finish":
                self.assertEqual(play.stages, {"assisted", "advanced", "shots"})
                self.assertIn((0, 13), play.confirmed)
                self.assertGreater(rewards[1], rewards[0])
                self.assertGreater(rewards[0], 0)
            else:
                self.assertFalse(play.stages)
                self.assertEqual(rewards, [0., 0.])

    def test_guidance_declines_danger_and_keeps_cover(self):
        first = frame(y=2200)
        self.assertIsNotNone(guidance(first, "first"))
        self.assertIsNone(guidance(first, "last"))
        close = replace(frame(0, 2400, side=1).me, pos=(30, 2400, 17))
        self.assertIsNone(guidance(replace(first, others=(close,)), "first"))
        second = replace(first, me=frame(1, 3400, x=1300).me, others=(first.me,))
        self.assertIsNotNone(outlet_run(second, "last"))
        self.assertIsNone(outlet_run(replace(second, others=(first.me, close)), "last"))
        self.assertIsNone(outlet_run(replace(second, others=(first.me, frame(2).me)), "last"))

    def test_reinforcement_respects_rollout_resets_and_preserves_actions(self):
        history = []
        for i in range(11):
            x = np.zeros((2, 38))
            x[:, 35] = 1
            a = np.array([[2, 0, 1, 1, 1, 0, 1, 0]] * 2)
            history.append((x, a, [False, i == 4], [[-1]*8, [-1]*8]))
        for age in (35, 9):
            reinforce(history, 1, age)
            self.assertTrue(all(row[-1][1] == [-1]*8 for row in history))
        reinforce(history, 1, 3)
        for i, row in enumerate(history):
            self.assertEqual(row[-1][1], [2, 0, -1, -1, -1, -1, 1, -1] if 5 <= i < 8 else [-1]*8)
            self.assertEqual(row[-1][0], [-1]*8)
            self.assertEqual(row[1][1].tolist(), [2, 0, 1, 1, 1, 0, 1, 0])

    def test_situations_use_normal_team_inputs_and_only_record_finished_starts(self):
        counts = Counter()
        for size in (1, 2, 3):
            arena = Arena(size, Random(884), "situations")
            for _ in range(100):
                arena.reset(dict(live={}, prior={}, replays={}, timing={}), [], [], {})
                if arena.buildup:
                    break
            self.assertTrue(arena.buildup)
            self.assertEqual(len(arena.learners), size)
            for row in arena.observations():
                self.assertFalse(row[V4_WIDTH:V5_WIDTH].any())
            self.assertFalse(arena.stats)
            arena.ticks = arena.length - 1
            _, done, _ = arena.act_team([Controls()]*size)
            self.assertTrue(done)
            counts.update(arena.stats)
        self.assertEqual([r["starts"] for r in report(counts)], [1, 1, 1])
        self.assertEqual(sum(r["goals"] for r in report(counts)), 0)
        adapt(counts, Counter(build_2_starts=15, build_2_advanced=10, build_2_shots=8))
        self.assertGreater(report(counts)[1]["level"], 0.)
        self.assertEqual(report(counts)[2]["level"], 0.)
