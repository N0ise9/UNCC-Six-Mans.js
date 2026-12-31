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
from academy_pressure import opponent
from academy_pressure_aim import _frame
from academy_pressure_aim import PRESSURE, PressureAim, plan_pressure
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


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

    def test_boost_pickup_does_not_hide_a_rivals_acceleration(self):
        learner = untrained()
        name = "challenge"
        learner.pressure.fit(name, self.rows[name], curriculum(name), FINAL)
        # Both wings and a mix of team sizes. In each case a pad pickup
        # more than reimburses the boost spent on the first decision.
        starts_by_index = list(starts(name, 5, 508551, 180))
        args = [starts_by_index[i][1] for i in (4, 20, 32, 35, 41, 88, 92, 170)]
        rows = episodes_batch(args, Decisions(learner, args))
        for row in rows:
            first, next_car = [opponent(_frame(x)) for x in row["states"][:2]]
            self.assertGreater(next_car.boost, first.boost)
            self.assertGreater(first.vel[1] - next_car.vel[1], 95)
            self.assertTrue(row["success"])
            self.assertLessEqual(row["error"], 2.)

    def test_fake_challenge_waits_for_visible_possession_loss(self):
        name = "fake_challenge"
        learner = untrained()
        learner.pressure.fit(name, self.rows[name], curriculum(name), FINAL)
        args = [a for level in (1, 7) for _, a in starts(name, level, 241200, 9)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("teacher in exam")):
            rows = episodes_batch(args, Decisions(learner, args), diagnose=True)
        releases, brakes = set(), set()
        for row in rows:
            x, a = row["states"], row["actions"]
            brake = int(np.flatnonzero(a[:, 0] < 1.)[0])
            loss = int(np.flatnonzero(x[:, 13]*6000 < -600.)[0])
            commit = int(np.flatnonzero(a[:, 5] + a[:, 6])[0])
            self.assertLess(brake, loss)
            self.assertEqual(commit, loss)
            self.assertLess(np.min(x[brake:loss, 23]*2300), 120)
            self.assertTrue(row["success"], row["checks"])
            releases.add(commit)
            brakes.add(brake)
        self.assertGreaterEqual(len(releases), 3)
        self.assertGreaterEqual(len(brakes), 2)

        # Same live car and lane. Delay just the heavy touch, keeping the
        # original approach in the observations until the ball breaks loose.
        x = rows[0]["states"]
        loss = int(np.flatnonzero(x[:, 13]*6000 < -600.)[0])
        run = plan_pressure(learner, x[:1])
        for tick in range(loss+4):
            observation = x[tick if tick < loss else loss-1 if tick < loss+3 else loss]
            actions = np.zeros((1, 8), dtype=np.float32)
            run(observation[None, :], actions, [0], tick)
            self.assertEqual(bool(actions[0, 5] or actions[0, 6]), tick == loss+3)

    def test_fake_challenge_rejects_a_preemptive_dive_or_passive_block(self):
        name = "fake_challenge"
        for _, args in starts(name, 7, 241200, 9):
            row = episode(*args)
            if row["success"]:
                break
        self.assertTrue(row["success"])
        for mode in ("rush", "no brake", "wait", "old timer"):
            actions = row["actions"].copy()
            if mode == "rush":
                actions[:, 0] = 2.
            elif mode == "no brake":
                actions[:, 0] = np.maximum(actions[:, 0], 1.)
            elif mode == "wait":
                actions[12:] = [1., 1., 1., 1., 1., 0., 0., 0.]
            else:
                actions[12:, 0] = 2.
                actions[12:15, 5] = actions[12:, 6] = 1.
            stream = iter(actions)
            coast = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
            result = episode(*args, lambda states: next(stream, coast)[None, :])
            self.assertFalse(result["success"], mode)

    def test_fake_brakes_before_contact_and_escapes_without_running_over_the_ball(self):
        learner = untrained()
        name = "fake"
        learner.pressure.fit(name, self.rows[name], curriculum(name), FINAL)
        # Short and wide cuts that used to overrun the first tap or leave
        # too little space to brake once the defender went up.
        args = [a for level, indices in ((5, (8, 23, 36, 44)), (7, (23, 32, 53, 62, 64, 83, 85)))
                for i, (_, a) in enumerate(starts(name, level, 884151, 90)) if i in indices]
        rows = episodes_batch(args, Decisions(learner, args))
        for row in rows:
            self.assertTrue(row["success"])
            self.assertLessEqual(row["error"], 2.)
            contacts = np.flatnonzero(row["states"][:, 8])
            self.assertEqual(len(contacts), 1)
            self.assertTrue((row["actions"][:contacts[0], 0] < 1.).any())
            self.assertTrue((row["actions"][contacts[0]:, 0] == 1.).all())
