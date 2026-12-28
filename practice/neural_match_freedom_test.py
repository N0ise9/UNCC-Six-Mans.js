"""Independent raw PPO, including the worker/trainer probability boundary."""
from dataclasses import astuple
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import torch

from arena import Controls
import match_freedom as freedom


def observation():
    x = np.zeros(freedom.INPUTS, np.float32)
    x[-8:] = (1., -1., -.33, .5, 1., 1., 0., 1.)
    return x


def episode(learner, n=256):
    rng = np.random.default_rng(933)
    weights, x = learner.export(), observation()
    rows = []
    for _ in range(n):
        control, record = freedom.sample(weights, x, rng)
        rows.append((record, control.steer-control.throttle, True))
    return [rows]


class FreedomTests(unittest.TestCase):
    def test_numpy_only_worker(self):
        script = """
import sys, numpy as np
from match_freedom import sample, INPUTS, SHAPES
weights = tuple(np.zeros(s, np.float32) for s in SHAPES)
x = np.zeros(INPUTS, np.float32)
sample(weights, x, None)
sample(weights, x, np.random.default_rng(1))
assert "torch" not in sys.modules
"""
        subprocess.run([sys.executable, "-B", "-c", script], cwd=Path(__file__).parent, check=True)

    def test_default_is_exact_and_each_endpoint_and_button_is_reachable(self):
        state = torch.random.get_rng_state()
        model = freedom.Learner("cpu")
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
        w = model.export()
        self.assertEqual(tuple(a.shape for a in w), freedom.SHAPES)
        x = observation()
        a, record = freedom.sample(w, x, None)
        self.assertEqual(astuple(a), tuple(x[-8:]))
        self.assertIsNone(record)
        for start in (-1., 0., 1.):
            x[-8:-3] = start
            for target in (-1., 1.):
                w[-1][:5] = target*10.
                w[-1][10:13] = 12.
                a, _ = freedom.sample(w, x, None)
                self.assertEqual(astuple(a), (target,)*5+(False, True, False))
        self.assertTrue(np.all(model.export()[-1] == 0.))

    def test_seeded_rollouts_explore_every_channel_and_copy_the_observation(self):
        w = freedom.Learner("cpu").export()
        x = observation()
        def collect(seed):
            rng = np.random.default_rng(seed)
            return np.array([astuple(freedom.sample(w, x, rng)[0]) for _ in range(512)])
        values = collect(17)
        self.assertTrue(np.array_equal(values, collect(17)))
        self.assertFalse(np.array_equal(values, collect(18)))
        self.assertTrue((np.ptp(values, axis=0) > 0.).all())
        self.assertTrue((np.abs(values) <= 1.).all())
        _, record = freedom.sample(w, x, np.random.default_rng(24))
        x.fill(0.)
        np.testing.assert_array_equal(record[0], observation())

    def test_returns_stop_at_terminal_and_seat_boundaries(self):
        _, row = freedom.sample(freedom.Learner("cpu").export(), observation(), np.random.default_rng(8))
        paths = [[(row, 1., False), (row, 2., True), (row, 8., False)], [(row, 9., True)]]
        _, _, _, adv, returns = freedom._batch(paths, gamma=.5, lam=1.)
        np.testing.assert_array_equal(returns, (8., 2., 2., 9.))
        np.testing.assert_array_equal(returns, adv)

    def test_learning_from_saturated_inputs_and_probability_parity(self):
        model = freedom.Learner("cpu")
        paths = episode(model)
        metrics = model.update(paths)
        json.dumps(metrics, allow_nan=False)
        self.assertEqual(metrics["decisions"], 256)
        self.assertEqual((metrics["lessonSamples"], metrics["lessonLoss"]), (0, 0.))
        self.assertTrue(0 <= metrics["clipPct"] <= 100)
        w = model.export()
        a, _ = freedom.sample(w, observation(), None)
        self.assertLess(a.throttle, 1.)
        self.assertGreater(a.steer, -1.)
        rng = np.random.default_rng(29)
        x = observation()
        x[:-8] = rng.normal(size=freedom.INPUTS-8)
        _, (_, _, raw) = freedom.sample(w, x, rng)
        output = model.model(torch.from_numpy(x)).detach()
        np.testing.assert_allclose(raw, output.numpy(), atol=1e-6)
        mean, log_std, shift = freedom._parameters(raw, np.tanh)
        normal, buttons = model._distribution(output)
        np.testing.assert_allclose(mean, normal.mean.numpy(), atol=1e-6)
        np.testing.assert_allclose(np.exp(log_std), normal.stddev.numpy(), atol=1e-6)
        np.testing.assert_allclose(shift+freedom.TOGGLES, buttons.logits.numpy(), atol=1e-6)
        self.assertNotEqual(raw[-1], 0.)

    def test_lessons_teach_ground_and_air_without_inventing_rewards(self):
        for ground in (True, False):
            model = freedom.Learner("cpu")
            x = observation()
            x[10], x[11], x[-9] = .5, ground, True
            target = Controls(-1., 1., -1., 1., -1., False, not ground, False)
            # Zero advantage isolates the direction of the imitation gradient.
            paths = [[(record, 0., True) for record, _, _ in episode(model, 24)[0]]]
            stats = model.update(paths, lessons=[(x, target, .5)]*16)
            json.dumps(stats, allow_nan=False)
            self.assertEqual((stats["decisions"], stats["lessonSamples"]), (24, 16))
            self.assertGreater(stats["lessonLoss"], 0.)
            self.assertEqual((stats["policyLoss"], stats["valueLoss"]), (0., 0.))
            command, _ = freedom.sample(model.export(), x, None)
            if ground:
                self.assertLess(command.throttle, 1.)
                self.assertGreater(command.steer, -1.)
                self.assertEqual(astuple(command)[2:5], tuple(x[-6:-3]))
            else:
                self.assertLess(command.pitch, x[-6])
                self.assertGreater(command.yaw, x[-5])
                self.assertLess(command.roll, x[-4])
                self.assertEqual((command.throttle, command.steer), (1., -1.))

    def test_lesson_targets_change_buttons_relative_to_proposal_when_available(self):
        x = observation()
        target = Controls(jump=True, boost=True, handbrake=False)
        _, labels, scale = freedom._lesson_batch([(x, target, 1.)])
        np.testing.assert_array_equal(labels[0, 5:], [0., 1., 1.])
        np.testing.assert_array_equal(scale[0, 5:], 0.)  # airborne, no fuel or flip
        x[-12] = 1.  # previous jump held, release is still meaningful
        _, labels, scale = freedom._lesson_batch([(x, Controls(), 1.)])
        self.assertEqual(labels[0, 5], 1.)
        self.assertGreater(scale[0, 5], 0.)
        x[10] = x[11] = 1.
        _, _, scale = freedom._lesson_batch([(x, target, 2.), (x, target, .5)])
        self.assertTrue((scale[:, 1:] > 0.).all())  # launch includes aerial axes
        np.testing.assert_allclose(scale[0], 4.*scale[1])

    def test_imitation_can_raise_or_lower_each_toggle_probability(self):
        x = observation()
        x[10] = x[11] = 1.
        for change in (False, True):
            model = freedom.Learner("cpu")
            # Start at 50% so entropy regularization favors neither direction.
            with torch.no_grad():
                model.model[-1].bias[10:13].copy_(9.*torch.atanh(-model.bias/9.))
            _, record = freedom.sample(model.export(), x, np.random.default_rng(33))
            target = Controls(*x[-8:-3], not change, change, not change)
            model.update([[(record, 0., True)]*16], lessons=[(x, target, 1.)]*16)
            buttons = model._distribution(model.model(torch.from_numpy(x)))[1]
            self.assertTrue(((buttons.probs > .5) if change else (buttons.probs < .5)).all())

    def test_bounded_lesson_batch_and_separate_kl_limits(self):
        model = freedom.Learner("cpu")
        model.optimizer.param_groups[0]["lr"] = .03
        paths = episode(model, 32)
        x = observation()
        x[:250] = 1.
        commands = [(x, Controls(0., .5), 1.)]*(freedom.MAX_LESSONS+17)
        probe = torch.from_numpy(np.stack((observation(), x)))
        before = model._distribution(model.model(probe).detach())
        stats = model.update(paths, lessons=commands)
        self.assertEqual(stats["lessonSamples"], freedom.MAX_LESSONS)
        after = model._distribution(model.model(probe))
        kl = sum(torch.distributions.kl_divergence(a, b).sum(1) for a, b in zip(before, after))
        self.assertTrue((kl <= freedom.MAX_KL + 1e-6).all())
        self.assertTrue((kl > 0.).all())

    def test_bad_lessons_leave_model_and_adam_unchanged(self):
        model = freedom.Learner("cpu")
        model.update(episode(model, 16))
        paths, saved = episode(model, 16), model.state()
        x = observation()
        broken = x.copy()
        broken[10] = np.nan
        for bad in ((broken, Controls(), 1.), (x[:-1], Controls(), 1.),
                    (x.astype(float), Controls(), 1.), (x, Controls(roll=np.inf), 1.),
                    (x, Controls(steer=1.01), 1.), (x, Controls(boost=.25), 1.),
                    (x, Controls(), np.nan), (x, Controls(), 0.)):
            with self.assertRaises(ValueError):
                model.update(paths, lessons=[(x, Controls(), 1.), bad])
        torch.testing.assert_close(saved, model.state(), rtol=0, atol=0)

    def test_kl_bound_uses_whole_distribution_and_rejects_stale_data(self):
        model = freedom.Learner("cpu")
        model.optimizer.param_groups[0]["lr"] = .009
        paths = episode(model)
        x, _, old, _, _ = map(torch.from_numpy, freedom._batch(paths))
        model.update(paths)
        new = model.model(x)
        kl = sum(torch.distributions.kl_divergence(a, b).sum(1) for a, b in
                 zip(model._distribution(old), model._distribution(new))).mean().item()
        self.assertLessEqual(kl, freedom.MAX_KL)
        self.assertGreater(kl, 0.)
        with torch.no_grad():
            model.model[-1].bias[0] = 5.
        with self.assertRaisesRegex(ValueError, "stale"):
            model.update(paths)
        self.assertEqual(model.steps, 1)

    def test_checkpoint_resumes_identical_adam_trajectory(self):
        model = freedom.Learner("cpu")
        model.update(episode(model))
        stream = BytesIO()
        torch.save(model.state(), stream)
        stream.seek(0)
        restored = freedom.Learner("cpu", torch.load(stream, map_location="cpu", weights_only=True))
        self.assertEqual(restored.steps, 1)
        batch = episode(model)
        self.assertEqual(model.update(batch), restored.update(batch))
        for a, b in zip(model.export(), restored.export(), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_malformed_inputs_and_nonfinite_state_fail_closed(self):
        model = freedom.Learner("cpu")
        w = model.export()
        for index, bad in [(12, np.nan), (-4, -1.1), (-1, .5)]:
            x = observation()
            x[index] = bad
            with self.assertRaises(ValueError):
                freedom.sample(w, x, None)
        example = episode(model, 1)[0][0][0]
        with self.assertRaises(ValueError):
            model.update([[(example, float("nan"), False)]])
        self.assertEqual(model.steps, 0)
        model.update(episode(model))
        for which in ("model", "optimizer"):
            checkpoint = model.state()
            if which == "model":
                checkpoint["model"]["0.bias"][0] = float("nan")
            else:
                checkpoint["optimizer"]["state"][0]["exp_avg"][0, 0] = float("inf")
            with self.assertRaises(ValueError):
                freedom.Learner("cpu", checkpoint)
