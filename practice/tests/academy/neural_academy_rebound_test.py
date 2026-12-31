"""Fresh rebound starts must be read, controlled, and aimed in actual physics."""
from dataclasses import replace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch, _start
from academy_feedback import measures
from academy_mechanics import Instruction, _upgrade, controls
from academy_rebound import demonstrate, _forecast
from academy_rebound_aim import ReboundAim, plan_returns
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained
from neural_features import OBJECTIVES


KEY = "trajectory"


class ReboundTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skill = curriculum(KEY)
        guide = Instruction(7, 2., 2)
        cls.demos = [guide.demonstrate(case) for _, case in starts(KEY, 3, 88913001, 36)]

    def test_training_needs_distinct_first_choice_qualified_demonstrations(self):
        player = untrained()
        old = {k: v for k, v in player.state_dict().items() if not k.startswith("rebound.")}
        player.load_state_dict(_upgrade(old))
        good = next(row for row in self.demos if row["success"] and row["error"] <= 2.)
        weak = [dict(row, **change) for row in self.demos for change in (
            dict(success=False), dict(proposals=2), dict(error=2.01),
            dict(seconds=6.1), dict(stability=.49), dict(efficiency=.49))]
        weak += [{k: v for k, v in row.items() if k != "proposals"} for row in self.demos]
        wrong = good["states"].copy()
        wrong[:, OBJECTIVES[KEY][1]] = 0.
        weak.append(dict(good, states=wrong))
        player.rebound.fit(weak, self.skill, FINAL)
        self.assertEqual(int(player.rebound.examples), 0)
        player.rebound.fit([good]*36, self.skill, FINAL)
        player.rebound.fit([good], self.skill, FINAL)
        self.assertEqual(int(player.rebound.examples), 1)
        self.assertIsNone(plan_returns(player, good["states"][:1]))

    @skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_gpu_calibration_matches_cpu_with_repeated_examples(self):
        cpu, gpu = ReboundAim(), ReboundAim().cuda()
        for batch in (self.demos[:24], self.demos[16:]):
            for model in (cpu, gpu):
                model.fit(batch, self.skill, FINAL)
        self.assertGreaterEqual(int(gpu.examples), 24)
        for k, buf in gpu.state_dict().items():
            self.assertTrue(buf.is_cuda)
            torch.testing.assert_close(buf.cpu(), cpu.state_dict()[k], rtol=0., atol=0.)

    def test_frozen_policy_generalizes_without_the_instructor_and_reacts_to_the_wall(self):
        learner = untrained()
        learner.rebound.fit(self.demos, self.skill, FINAL)
        saved = untrained()
        saved.load_state_dict(learner.state_dict())
        before = {k: v.clone() for k, v in saved.rebound.state_dict().items()}
        args = [case for level in (1, 3, 7) for _, case in starts(KEY, level, 982078, 9)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Exam used a demonstration")), \
             patch("academy_rebound.demonstrate", side_effect=AssertionError("Exam called instructor")):
            rows = episodes_batch(args, Decisions(saved, args), diagnose=True)
            serial = episode(*args[0], controls(saved))
        report = measures(self.skill, FINAL, rows)[0]
        self.assertEqual(report["passed"], len(args), report)
        np.testing.assert_allclose(rows[0]["actions"], serial["actions"], atol=1.e-5)
        self.assertFalse(any("reboundCut" in r for r in rows))
        for k, buf in saved.rebound.state_dict().items():
            self.assertTrue(torch.equal(buf, before[k]))
        row = rows[0]
        first = row["states"][:1].copy()
        drive = plan_returns(saved, first)
        self.assertIsNotNone(drive)
        action = np.zeros((1, 8), np.float32)
        drive(first, action, [0])
        self.assertEqual(action[0, 0], 1.)  # Coast into the read.
        inside = np.flatnonzero(row["states"][:, 12] * first[0, 12] < 0.)[0]
        drive(row["states"][inside:inside+1], action, [0])
        self.assertGreater(action[0, 0], 1.)
        first[0, 8] = 1.
        action[:] = .25
        drive(first, action, [0])
        self.assertTrue((action == .25).all())

    def test_same_pass_at_different_depths_tracks_goal_center(self):
        frame = _start(KEY, 1, 73, .55)[0].neural_frame(0)
        cuts = []
        for shift in (-550., 550.):
            def move(pos):
                return pos[0], pos[1]+shift, pos[2]
            start = replace(frame, ball=move(frame.ball), me=replace(frame.me, pos=move(frame.me.pos)))
            line = demonstrate(start, 0)[0]
            angle, speed = _forecast(start, line)
            self.assertGreater(speed, 350.)
            self.assertLess(abs(angle), 2.)
            cuts.append(line.cut)
        self.assertGreater(abs(cuts[1]-cuts[0]), 1.)
