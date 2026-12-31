"""Chip calibration needs a real pop, pursuit and separate scoring contact."""
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch

from academy_chip import Chip, plan_chip
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import _upgrade, controls
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained
from neural_features import OBJECTIVES


class ChipTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = "chip_shoot"
        cls.skill = curriculum(cls.key)
        cls.demos = [dict(episode(cls.key, 1+i%3, 2560+i, (i%5)/4), proposals=1) for i in range(36)]

    @skipUnless(torch.cuda.is_available(), "requires the neural CUDA environment")
    def test_cuda_updates_from_cpu_rollouts_match_cpu_after_resume(self):
        cpu, gpu = Chip(), Chip().cuda()
        for batch in (self.demos[:24], self.demos[20:]):
            cpu.fit(batch, self.skill, FINAL)
            gpu.fit(batch, self.skill, FINAL)
            self.assertGreater(int(cpu.powers.sum()), 0)
            for name, value in gpu.state_dict().items():
                self.assertTrue(value.is_cuda, name)
                torch.testing.assert_close(value.cpu(), cpu.state_dict()[name], rtol=0, atol=0)
            # Checkpoints are read on CPU, then loaded into the GPU trainer.
            saved = gpu.cpu().state_dict()
            gpu = Chip().cuda()
            gpu.load_state_dict(saved)
        self.assertGreaterEqual(int(gpu.powers.sum()), 24)

    def test_weak_duplicated_or_assessment_examples_cannot_activate(self):
        chip = Chip()
        good = next(row for row in self.demos if measures(self.skill, FINAL, [row])[0]["passed"])
        bad = [dict(row, **change) for row in self.demos for change in (
            dict(stability=.49), dict(error=2.01), dict(proposals=2), dict(efficiency=.49),
            dict(success=False), dict(seconds=7.))]
        bad.extend({k: v for k, v in row.items() if k != "proposals"} for row in self.demos)
        chip.fit(bad, self.skill, FINAL)
        self.assertEqual(int(chip.powers.sum()), 0)
        chip.fit([good]*50, self.skill, FINAL)
        chip.fit([good], self.skill, FINAL)
        self.assertEqual(int(chip.powers.sum()), 1)
        policy = untrained()
        policy.chip = chip
        self.assertIsNone(plan_chip(policy, good["states"][:1]))

    def test_only_the_correct_skill_and_contact_switch_the_controls(self):
        policy = untrained()
        policy.chip = Chip()
        policy.chip.fit(self.demos, self.skill, FINAL)
        self.assertGreaterEqual(int(policy.chip.powers.sum()), 24)
        row = next(row for row in self.demos if row["success"])
        first = row["states"][0]
        states = np.tile(first, (3, 1))
        states[1, OBJECTIVES[self.key][1]] = 0
        states[2, 35] = 0
        self.assertIsNone(plan_chip(policy, states[1:]))
        drive = plan_chip(policy, states)
        self.assertIsNotNone(drive)
        actions = np.zeros((3, 8), dtype=np.float32)
        drive(states, actions, [0, 1, 2], 0)
        self.assertTrue(actions[0, 0] > 1.)
        self.assertFalse(actions[:, 6].any() or actions[1:].any())
        touch = np.flatnonzero(row["states"][:, 8])[0]
        drive(row["states"][touch:touch+1], actions[:1], [0], touch)
        self.assertTrue(actions[0, 6])
        self.assertFalse(actions[0, [2, 3, 4, 5, 7]].any())

    def test_fresh_shots_score_under_final_limits_after_checkpoint_transfer(self):
        policy = untrained()
        legacy = {k: v for k, v in policy.state_dict().items() if not k.startswith("chip.")}
        policy.load_state_dict(_upgrade(legacy))
        policy.chip.fit(self.demos, self.skill, FINAL)
        saved = untrained()
        saved.load_state_dict(policy.state_dict())
        before = {k: v.clone() for k, v in saved.chip.state_dict().items()}
        args = [(self.key, i%3+1, 8500+i, i//3 / 2.) for i in range(9)]
        # Wide crosses need a straight nose at the pop, then a separate shot.
        args.extend((self.key, 1+i%3, 930014+i, 1.) for i in (1, 7, 37, 55))
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor in test")):
            rows = episodes_batch(args, Decisions(saved, args), diagnose=True)
            serial = episode(*args[-1], controls(saved))
        self.assertEqual(measures(self.skill, FINAL, rows)[0]["passed"], len(rows))
        np.testing.assert_allclose(rows[-1]["actions"], serial["actions"], atol=1.e-5)
        for name, value in saved.chip.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))
