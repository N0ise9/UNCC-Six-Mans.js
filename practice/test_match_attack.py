"""Reproducible contact geometry on both teams, without any private controls."""
from collections import Counter
from dataclasses import replace
from math import pi
from pathlib import Path
import unittest

from arena import Car, Frame
from match_attack import STRIKE, contact, diagonal, dodge_time, fuel, initiative, prepare, route
from match_opponents import NAMES, update
from match_plans import plan
from match_policy import INDEX, read
from match_rollout import FINISHES
from match_train import practice_jobs
from neural_intercept import Intercept


def field(d):
    me = Car(0, int(d < 0), (0., d*1400., 17.), (0., d*1400., 0.), d*pi/2, 10.)
    other = Car(1, 1-me.team, (0., d*2700., 17.), (0., -d*900., 0.), -d*pi/2, 32.)
    return Frame(1., me, (other,), (0., d*2350., 93.), (0., d*110., 0.), flip_available=True)


class Attacks(unittest.TestCase):
    def test_triples_keep_existing_motor_even_during_demolitions(self):
        for d in (1, -1):
            f = field(d)
            self.assertTrue(initiative(f))
            others = tuple(replace(f.others[0], id=i, team=f.me.team ^ (i%2), demolished=i==4)
                           for i in range(1, 6))
            self.assertTrue(initiative(replace(f, others=others[:3])))
            self.assertFalse(initiative(replace(f, others=others)))

    def test_beaten_shooter_guards_the_return_and_keeps_saves(self):
        for d in (-1, 1):
            f = field(d)
            obs = read(f)
            self.assertLess(obs.race, -.24)
            self.assertGreater(obs.bias[INDEX["ground"]], -100)
            self.assertLessEqual(prepare(f, obs, plan(f, obs)), 2)
            for key in STRIKE:
                self.assertLess(obs.bias[INDEX[key]], -100)
            self.assertGreater(obs.bias[INDEX["fake_challenge"]], -100)
            block = route(f, "fake_challenge", None)
            self.assertLess(block[1]*d, f.ball[1]*d)
            self.assertIsNone(route(f, "speed", None))
            self.assertIsNone(route(f, "save", None))

    def test_no_change_to_support_kickoff_or_emergency(self):
        f = field(1)
        for scene in (replace(f, kickoff=True), replace(f, velocity=(0, -3900., 0.)),
                      replace(f, others=f.others+(replace(f.me, id=2, pos=(0, 2200, 17)),))):
            obs = read(scene)
            self.assertTrue(obs.danger or obs.role or scene.kickoff)
            old = obs.bias.copy()
            prepare(scene, obs, plan(scene, obs))
            self.assertTrue((old == obs.bias).all())

    def test_more_room_for_cross_alignment_when_first(self):
        for d in (-1, 1):
            f = field(d)
            hit = Intercept(.64, f.ball, (950.*d, 0., 0.), f.me)
            goal = (0., d*5120., 155.)
            aim = contact(f, hit, goal, .8)
            pressed = contact(f, hit, goal, -.05)
            self.assertGreater(d*aim[0], d*pressed[0])
            self.assertGreater(d*aim[0], 0)
            self.assertLess(d*aim[1], d*pressed[1])
            self.assertLess(d*pressed[1], 2350)

    def test_dodge_responds_to_relative_speed_and_rejects_cross_traffic(self):
        f = replace(field(1), ball=(0., 1825., 93.), velocity=(0., 0., 0.))
        self.assertTrue(dodge_time(f, 0))
        for velocity in ((0., 1050., 0.), (0., -1100., 0.), (1200., 0., 0.), (0., 0., 850.)):
            self.assertFalse(dodge_time(replace(f, velocity=velocity), 0))
        self.assertFalse(dodge_time(replace(f, flip_available=False), 0))

    def test_diagonal_needs_real_runway_and_a_safe_landing(self):
        for d in (-1, 1):
            f = field(d)
            hit = Intercept(1.55, (520.*d, 4110.*d, 93.), f.velocity, f.me)
            self.assertLess(diagonal(f, hit, .45), 0.)
            self.assertFalse(diagonal(f, hit, -.5))
            self.assertFalse(diagonal(f, replace(hit, time=.8), .75))
            self.assertFalse(diagonal(f, replace(hit, point=f.ball), .75))
            self.assertFalse(diagonal(replace(f, flip_available=False), hit, .75))

    def test_pad_detour_keeps_forward_progress(self):
        f = field(1)
        target = (0., 4050., 93.)
        bad = ((0., 600., True, 0.), (45., 2500., True, 1.), (900., 2450., True, 0.))
        self.assertIsNone(fuel(replace(f, pads=bad), target))
        f = replace(f, pads=bad+((180., 2450., False, 0.),))
        self.assertEqual(fuel(f, target), (180., 2450., 17.))
        self.assertIsNone(fuel(f, f.ball))
        self.assertIsNone(fuel(replace(f, me=replace(f.me, boost=78.)), target))

    def test_pressure_starts_do_not_change_ladder_or_replace_full_games(self):
        starts = Counter()
        for g in range(640):
            r = dict(generation=g, stage=7, mode=1+(g//32)%3)
            jobs = practice_jobs(Path(), r, ["frozen"], 12, True)
            self.assertEqual(sum(j[5] in FINISHES for j in jobs), 2)
            self.assertEqual(jobs[-1][7] == 300, (g+1)%16 == 0)
            if jobs[0][5] in FINISHES:
                starts[(jobs[0][2], jobs[0][3], jobs[0][5])] += 1
                counts = dict(games=1, goalsFor=4, goalsAgainst=0, finishingStarts=1)
                ladder = update(None, jobs[:1], [dict(counts=counts)])
                self.assertEqual(ladder["window"]["games"], 0)
        for name in (NAMES[0], "Nexto"):
            for mode in (1, 2, 3):
                for start in FINISHES:
                    self.assertGreater(starts[(name, mode, start)], 0)
