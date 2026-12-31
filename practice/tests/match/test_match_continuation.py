"""Attack decisions must be earned from visible motion and simulated contacts."""
from collections import Counter
from dataclasses import replace
from math import pi
from pathlib import Path
import unittest

from arena import Car, Controls, Frame
from match_contact import Jump
from match_continuation import after_touch, project
from match_creation import STARTS
from match_guard import _path
from match_opponents import NAMES, update
from match_rollout import FINISHES, play
from match_touch import Forecast, _attempts, _field, _refine
from match_train import practice_jobs, trial
from tests.match.test_match_plans import evaluate, car
from tests.match.test_match_support import FIELD, THIRD, car as teammate, target, reverse, mirror


class Continuations(unittest.TestCase):
    def test_real_shot_vs_covering_defender_and_a_second_car(self):
        for d in (1, -1):
            team = int(d < 0)
            me = Car(0, team, (0, 1800*d, 17), (0, 1000*d, 0), d*pi/2, 60.)
            f = Frame(1., me, (), (0, 2200*d, 93.), (0., 180*d, 0.))
            field = _field()
            field.prepare(f)
            result = field.trial(Controls(1.), 55)
            path = _path(result[1], result[2], field.spin, -d)
            self.assertTrue(path)
            rival = Car(1, 1-team, (0, 4200*d, 17), (0, -300*d, 0), -d*pi/2, 30.)
            mate = Car(2, team, (200*d, 2800*d, 17), (0, 440*d, 0), d*pi/2, 20.)

            def check(*cars):
                return after_touch(f, result, field.after, path, tuple(project(c, 55/120.) for c in cars))

            open_net = check(replace(rival, pos=(3500*d, 3200*d, 17)))
            marked = check(rival)
            setup = check(rival, mate)
            self.assertTrue(open_net.finish)
            self.assertFalse(marked.finish)
            self.assertIsNone(marked.receiver)
            self.assertEqual(setup.receiver, mate.id)
            self.assertGreater(open_net.score, setup.score)
            self.assertGreater(setup.score, marked.score)

    def test_touch_away_from_the_committed_defender(self):
        for side in (1, -1):
            pressure = car(1, side*240., 3800., vx=360.*side, vy=-975.)
            plan = evaluate(pressure)
            self.assertLess(side*plan.target("control")[0], 0.)
            self.assertLess(side*plan.target("ground")[0], 0.)
            self.assertEqual(evaluate(replace(pressure, demolished=True)).target("control")[0], 0.)

    def test_far_side_run_requires_cover_and_a_safe_first_touch(self):
        opponent = teammate(40, 2400., 4300., team=1)
        leader = teammate(10, 1600., 1450., vy=1250.)
        f = replace(FIELD, me=teammate(20, -700., 1830., vy=950.),
                    others=(leader, THIRD, opponent), ball=(1600., 2050., 93.))
        lane = target(f, receiving=True, outlet=True)
        self.assertGreater(lane[1], f.ball[1])
        self.assertLess(lane[0], 0.)
        self.assertEqual(mirror(lane), target(reverse(f), receiving=True, outlet=True))
        for g in (replace(f, others=(leader, opponent)),
                  replace(f, others=(leader, THIRD, replace(opponent, pos=(1550., 2100., 17.))))):
            self.assertLess(target(g, receiving=True, outlet=True)[1], f.ball[1])

    def test_refinement_needs_a_real_bracket_and_jump_tests_have_a_release(self):
        left, right = Controls(1., -.25), Controls(1., .25)
        samples = [(left, -1100.), (right, 1100.)]
        self.assertAlmostEqual(_refine(samples, 0., []).steer, 0.)
        self.assertIsNone(_refine(samples, 1200., []))
        self.assertIsNone(_refine(samples, 0., [0.]))
        jump = Jump(4., 4, 11, -1., .3, True)
        for _, launch, steps in _attempts([left, right], jump, 32):
            self.assertEqual(sum(n for n, _ in steps), 32)
            if launch:
                self.assertEqual([cmd.jump for _, cmd in steps], [True, False, True, False])
                self.assertEqual(steps[2][1].yaw, launch.yaw)

    def test_forecast_belongs_only_to_the_executed_jump_until_impact(self):
        jump = Jump(4., 6, 18, -1., .3, True)
        option = Forecast(Controls(jump=True), None, 0., 17, jump=jump)
        f = replace(FIELD, time=4.+8/120, me=replace(FIELD.me, grounded=False))
        first = option.pending(jump, f)
        self.assertEqual(first.tick, 9)
        self.assertEqual(first.pending(jump, replace(f, time=4.+16/120)).tick, 1)
        self.assertIsNone(option.pending(replace(jump), f))
        self.assertIsNone(option.pending(jump, replace(f, touched=True)))
        self.assertIsNone(option.pending(jump, replace(f, time=5.)))
        jump.impulse = False
        self.assertIsNone(option.pending(jump, f))

    def test_only_practice_receives_attack_starts_and_no_ladder_credit(self):
        samples = Counter()
        for g in range(512):
            r = dict(generation=g, stage=7, mode=1+(g//32)%3)
            jobs = practice_jobs(Path(), r, ["frozen"], 12, True)
            self.assertEqual(sum(j[5] in STARTS for j in jobs), 2)
            self.assertEqual(sum(j[5] in FINISHES for j in jobs), 2)
            self.assertEqual(jobs[-1][7] == 300, (g+1)%16 == 0)
            if jobs[0][5] in STARTS:
                samples[jobs[0][2]] += 1
                fake = dict(counts=dict(games=1, creationStarts=1, goalsFor=9))
                self.assertEqual(update(None, jobs[:1], [fake])["window"]["games"], 0)
        for name in (NAMES[0], "Nexto"):
            self.assertGreater(samples[name], 0)
        self.assertFalse(any(j[5] in STARTS for j in trial(Path(), (), "Nexto", 3, 32, 16, 12, 0)))
        for kind in STARTS:
            with self.assertRaisesRegex(ValueError, "practice only"):
                play(Path(), (), "Nexto", 3, 0, kind, 12, 45, False)
