"""Check actual bank returns, and recovery when there is no return to play."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import _start, episode, episodes_batch
from academy_feedback import measures
from academy_passing import Pass, PassRun, plan_passes
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained
from neural_features import History, commands


def _solo(level, seed, n):
    return [a for _, a in starts("pass_play", level, seed, n*3) if a[1] == 1]


class SelfPassTests(TestCase):
    def test_nearest_learned_controls_drive_the_first_forecast(self):
        player = untrained()
        frame = _start(*_solo(7, 633, 3)[0])[0].neural_frame(0)
        obs = History("pass_play").observe(frame, None)
        aim = player.pass_aim
        aim.examples[0] = 24
        aim.entries[0, 15, 0] = abs(frame.ball[0])/100.
        aim.entries[0, 15, 3] = .257
        aim.entries[0, 15, 4] = -.315
        aim.entries[0, 15, 5] = -5
        with patch("academy_passing._bank_error", return_value=.5) as preview:
            plan_passes(player, [obs])
        line = preview.call_args.args[1]
        self.assertAlmostEqual(abs(line.steer), .257, places=6)
        self.assertAlmostEqual(abs(line.chase), .315, places=6)
        self.assertTrue(line.launch)
        self.assertEqual(line.jump, 5)

    def test_retrieve_real_rebounds_in_new_fields(self):
        player = untrained()
        skill = curriculum("pass_play")
        demos = [dict(episode(*a), proposals=1) for level in (1, 4, 7)
                 for a in _solo(level, 945278, 12)]
        player.pass_aim.fit(demos, skill, FINAL)
        self.assertGreaterEqual(int(player.pass_aim.examples[0]), 24)
        self.assertTrue((player.pass_aim.entries[0, :, 5] < 0).any())
        args = [a for level in (1, 4, 7) for a in _solo(level, 42655, 6)]
        with patch("academy_passing.demonstrate", side_effect=AssertionError("Used instructor")):
            rows = episodes_batch(args, Decisions(player, args))
        self.assertGreaterEqual(measures(skill, FINAL, rows)[0]["passed"], 15)
        for row in demos + rows:
            if row["success"]:
                release = int(np.flatnonzero(row["states"][:, 8])[0])
                self.assertLessEqual(row["actions"][:release, 6].sum(), 2)
                self.assertLessEqual(row["actions"][release:, 6].sum(), 8)
                self.assertGreater(len(row["actions"])-release, 4)

    def test_missing_return_brakes_or_levels_without_boost(self):
        frame = _start(*_solo(7, 356, 3)[0])[0].neural_frame(0)
        line = Pass(.4, -.95, 3, True)
        run = PassRun(line, True)
        self.assertTrue(run.command(9, True, frame).boost)
        self.assertFalse(run.command(17, False, frame).boost)
        self.assertLess(run.command(25, False, frame).throttle, 0.)
        run = PassRun(line, True)
        self.assertTrue(run.command(9, True, frame).boost)
        missed = replace(frame, ball=(0., frame.me.pos[1]-300., 90.))
        self.assertLess(run.command(11, False, missed).throttle, 0.)
        self.assertFalse(run.command(12, False, frame).boost)
        airborne = replace(frame, me=replace(frame.me, pos=(3700., 0., 800.),
                                             vel=(300., 900., 650.), pitch=.6, grounded=False))
        recover = PassRun(line, True).command(9, True, airborne)
        self.assertFalse(recover.jump or recover.boost)
        self.assertLess(recover.pitch, 0.)

    def test_bank_can_close_from_above_without_resuming_a_lost_chase(self):
        frame = _start(*_solo(2, 356, 3)[0])[0].neural_frame(0)
        approach = replace(frame, me=replace(frame.me, pos=(4078., 675., 249.), vel=(0., 1270., 675.)),
                           ball=(3932., 891., 140.), velocity=(105., 660., 315.))
        run = PassRun(Pass(-.63, .92, 5), True, release=9)
        self.assertGreater(run.command(18, False, approach).throttle, 0.)
        self.assertFalse(run.abandoned)
        away = replace(approach, velocity=(105., 1690., 315.))
        self.assertLess(run.command(19, False, away).throttle, 0.)
        self.assertTrue(run.abandoned)
        self.assertLess(run.command(20, False, approach).throttle, 0.)

    def test_unfitted_policy_cannot_hold_boost_after_release_or_timeout(self):
        player = untrained()
        for size in (1, 2, 3):
            frame = _start("pass_play", size, 331, .75)[0].neural_frame(0)
            obs = History("pass_play").observe(frame, None)
            for ticks in ((10, 11, 48), (20, 48)):
                apply = plan_passes(player, [obs])
                for tick in ticks:
                    x = obs.copy()
                    x[8] = float(tick == 10)
                    action = np.array([2., 2., 1., 1., 1., 1., 1., 1.])
                    apply([x], [action], [0], tick)
                    cmd = commands(action)
                    self.assertFalse(cmd.boost or cmd.jump)
                    self.assertLessEqual(cmd.throttle, 0.)
