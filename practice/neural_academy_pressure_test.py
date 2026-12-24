"""Real pressure contacts must earn their own result on independent fields."""
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import controls
from academy_pressure_aim import PRESSURE, PressureAim, plan_pressure
from academy_suite import curriculum
from neural_academy_approach_test import FINAL, untrained


class PressureTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {name: [dict(episode(*args), proposals=1) for level in (1, 7)
                           for _, args in starts(name, level, 244024, 18)]
                    for name in PRESSURE}

    def test_only_real_distinct_shots_can_calibrate_each_skill(self):
        player = untrained()
        for i, name in enumerate(PRESSURE):
            rows = self.rows[name]
            good = next(r for r in rows if r["success"] and r["error"] < 2.)
            bad = [dict(good, **edit) for edit in (dict(success=False), dict(error=2.1),
                                                   dict(proposals=2), dict(efficiency=.49))]
            player.pressure.fit(name, bad, curriculum(name), FINAL)
            self.assertEqual(int(player.pressure.examples[i]), 0)
            player.pressure.fit(name, [good]*26, curriculum(name), FINAL)
            self.assertEqual(int(player.pressure.examples[i]), 1)
            self.assertIsNone(plan_pressure(player, good["states"][:1]))

    @skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cpu_and_cuda_match_on_repeated_training(self):
        cpu, gpu = PressureAim(), PressureAim().cuda()
        for name in PRESSURE:
            for model in (cpu, gpu):
                for batch in (self.rows[name][:24], self.rows[name][8:]):
                    model.fit(name, batch, curriculum(name), FINAL)
        for name, tensor in gpu.state_dict().items():
            self.assertTrue(tensor.is_cuda)
            torch.testing.assert_close(tensor.cpu(), cpu.state_dict()[name], rtol=0., atol=0.)

    def test_held_out_fields_use_frozen_steering_with_live_rivals(self):
        learner = untrained()
        for name in PRESSURE:
            learner.pressure.fit(name, self.rows[name], curriculum(name), FINAL)
        saved = untrained()
        saved.load_state_dict(learner.state_dict())
        for i, name in enumerate(PRESSURE):
            with self.subTest(name=name):
                self.assertGreaterEqual(int(saved.pressure.examples[i]), 24)
                args = [a for level in (1, 7) for _, a in starts(name, level, 446331, 9)]
                with patch("academy_episode._Proposal", side_effect=AssertionError("Used teacher")), \
                     patch("academy_pressure.demonstrate", side_effect=AssertionError("Used demo")):
                    rows = episodes_batch(args, Decisions(saved, args))
                    single = episode(*args[0], controls(saved))
                np.testing.assert_array_equal(rows[0]["actions"], single["actions"])
                report = measures(curriculum(name), FINAL, rows)[0]
                self.assertGreaterEqual(report["passed"], 16, report)
        for key, tensor in learner.pressure.state_dict().items():
            self.assertTrue(torch.equal(tensor, saved.pressure.state_dict()[key]))
