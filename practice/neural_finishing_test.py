"""Negative controls for learning from the outcomes of ordinary team play."""
from collections import Counter
from dataclasses import replace
from random import Random
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from arena import Car, Controls, Frame
from neural_features import INPUTS, WIDTH
from neural_finishing import Conversion, Examples, created, report
from neural_match_lessons import MatchLessons
from neural_retention import Schedule
from neural_rollouts import Fields
from neural_sequences import Attack


def view(team=0, index=0, speed=0., hit=False):
    d = 1 - 2*team
    car = Car(team + 2*index, team, (0., 2460.*d, 17.), (0., 900.*d, 0.), 1.57*d, 50.)
    return Frame(0., car, (), (0., 2600.*d, 93.), (0., speed*d, 0.), touched=hit)


def approach(play, side=0, active=True):
    for i in range(6):
        seats = []
        for index in range(play.size):
            f = view(side, index)
            car = replace(f.me, pos=(0., (2200. + 52*i)*f.me.direction, 17.),
                          vel=(0., (650. + i*50)*f.me.direction, 0.))
            seats.append(SimpleNamespace(frame=replace(f, me=car),
                                         now=np.full(WIDTH, i, np.float32),
                                         previous=np.full(WIDTH, i-1, np.float32)))
        cmd = Controls(throttle=1., steer=1. if i < 2 else 0.) if active else Controls()
        play.remember(seats, [cmd] * play.size)


class FinishingTests(TestCase):
    def test_both_teams_first_time_shot_only_a_clean_goal_becomes_a_lesson(self):
        for side in (0, 1):
            for outcome in ("goal", "save", "redirect", "late", "own_goal", "already_paid"):
                attack, play, samples, rewards = Attack(1), Conversion(1), [], [0.]
                approach(play, side)
                shot = view(side, speed=2050., hit=True)
                play.step(6, [view(side)], [shot], False, 0, attack, rewards, samples)
                self.assertTrue(play.on_target)
                self.assertEqual((samples, rewards), ([], [0.]))
                if outcome == "already_paid":
                    attack.stages.update(("shots", "goals"))
                later = replace(shot, touched=outcome == "redirect")
                play.step(10, [shot], [later], outcome == "save", 0, attack, rewards, samples)
                play.step(55 if outcome == "late" else 27, [later], [replace(later, touched=False)],
                          False, -1 if outcome == "own_goal" else 1, attack, rewards, samples)
                success = outcome in ("goal", "already_paid")
                self.assertEqual(len(samples), int(success))
                self.assertEqual(play.scored, success)
                self.assertEqual(rewards, [.24 if outcome == "goal" else 0.])
                if success:
                    size, name, x, y = samples[0]
                    self.assertEqual((size, name, x.shape), (1, "goal", (6, INPUTS)))
                    np.testing.assert_array_equal(x[:, 0], np.arange(6))
                    np.testing.assert_array_equal(x[:, WIDTH], np.arange(6)-1)
                    self.assertTrue((y[:, 2:5] == -1).all())
                    self.assertTrue((y[:, 7] == -1).all())

    def test_rocket_sim_rejects_coasting_deflections_and_misses(self):
        shot = view(speed=2200., hit=True)
        self.assertTrue(created(view(), shot, False))
        self.assertFalse(created(view(speed=1800.), shot, False))
        self.assertFalse(created(view(speed=1800.), shot, True))
        self.assertFalse(created(view(), replace(shot, velocity=(1800., 2200., 0.)), False))
        for case in ("idle", "contested", "kickoff", "double", "demo"):
            play, attack, rewards, samples = Conversion(2), Attack(2), [0., 0.], []
            approach(play, active=case != "idle")
            before = [replace(view(), kickoff=case == "kickoff"), view(index=1)]
            after = [replace(shot, me=replace(shot.me, demolished=case == "demo")),
                     view(index=1, hit=case == "double")]
            play.step(7, before, after, case == "contested", 1, attack, rewards, samples)
            self.assertFalse(play.on_target or play.scored or samples or any(rewards))

    def test_pass_needs_confirmed_reception_and_matching_release(self):
        for valid in (True, False):
            play, attack, samples = Conversion(2), Attack(2), []
            approach(play)
            frames = [view(), view(index=1)]
            release = replace(view(), velocity=(1350., 250., 0.), touched=True)
            attack.owner, attack.release = 0, SimpleNamespace(tick=7)
            play.step(7, frames, [release, frames[1]], False, 0, attack, [0., 0.], samples)
            self.assertFalse(samples)
            attack.owner, attack.helper = 1, (0, 7 if valid else 6)
            attack.release = None
            play.step(18, frames, [view(), view(index=1, hit=True)], False, 0, attack, [0., 0.], samples)
            self.assertEqual([x[1] for x in samples], ["pass"] if valid else [])

    def test_advancing_carry_held_for_multiple_ticks_only_trains_once(self):
        play, attack, samples = Conversion(1), Attack(1), []
        approach(play)
        attack.owner, attack.progress = 0, True
        for tick in range(8):
            attack.streak = tick
            play.step(tick, [view()], [view(speed=900.)], False, 0, attack, [0.], samples)
            self.assertEqual(len(samples), int(tick >= 5))
        self.assertEqual(samples[0][1], "carry")

    def test_focus_does_not_displace_mechanics_or_retries(self):
        rng, budget, ticks = Random(45), Schedule(), Counter()
        for _ in range(5000):
            skill, retry = budget.choose(rng, lambda _: True)
            focus = not skill and not retry and budget.focus_attack()
            duration = rng.randint(12, 75 if skill else 105 if retry else 240)
            budget.finish(duration, skill, bool(retry), bool(focus))
            ticks["full"] += duration
            ticks["skills" if skill else "retries" if retry else "focus" if focus else "ordinary"] += duration
        for key, target in dict(full=.5, skills=.15, retries=.05, focus=.10, ordinary=.20).items():
            self.assertAlmostEqual(ticks[key] / sum(ticks.values()), target, delta=.002)

    def test_teams_remain_uncued_and_only_completed_attacks_are_reported(self):
        fields = Fields([1, 2, 3], ["situations"] * 3)
        stats = Counter()
        for f in fields.arenas:
            f.rng.seed(61)
            f.budget.attack = 90
            f.reset(dict(live={}, prior={}, timing={}, replays={}), [], [],
                    dict(retention=True, finishing=True, gameplay=True, match_focus=True))
            self.assertEqual(f.focus_attack, "generated")
            self.assertTrue(all(not seat.history.objective for seat in f.learners))
            self.assertIsNone(f.attempt)
            f.length = 6
            for tick in range(f.length):
                f.act_team([Controls()] * f.size)
                self.assertEqual(f.stats[f"attack_{f.size}_plays"], int(tick == 5))
            self.assertEqual(f.stats["retention_gameplay"], f.size * f.length)
            stats.update(f.stats)
        for row in report(stats)["rows"]:
            self.assertEqual((row["plays"], row["replays"], row["generated"]), (1, 0, 1))
            self.assertFalse(row["shots"] or row["goals"])

    def test_lessons_cross_worker_once_and_matching_controls_are_masked(self):
        fields = Fields([2], ["matches"])
        lessons = MatchLessons(gameplay=True, finishing=True)
        rng = Random(35)
        self.assertIsNone(Examples().sample(8, rng, None))
        for i in range(8):
            x = np.full((1, INPUTS), i+1, dtype=np.float32)
            y = np.array([[2, 0, -1, -1, -1, 0, 1, -1]], dtype=np.int64)
            fields.arenas[0].finishes.append((2, "goal", x, y))
        lessons.finishing.extend(fields.take_lessons()[-1])
        self.assertEqual(fields.take_lessons()[-1], [])
        actor = SimpleNamespace(action_logits=lambda x: torch.zeros(len(x), 8, 3))
        for _ in range(2):
            name, size, (x, y) = lessons.sample(2, rng, actor)[-1]
            self.assertEqual((name, size, len(x)), ("attack", 6, 12))
            self.assertEqual(sorted(x[x[:, 0] > 0, 0]), list(range(1, 9)))
            self.assertTrue((y[:, [1, 5]] == -1).all())
            self.assertEqual((y[:, 0] == 2).sum(), 8)
