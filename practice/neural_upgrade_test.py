"""Compatibility of the two-frame controller across observation revisions."""
from dataclasses import replace
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from arena import Car, Frame
from neural_features import (CONTEXT_SHAPES, FRAME_WIDTHS, INPUTS, LEGACY_WIDTH, V2_WIDTH, V3_WIDTH,
                             V6_WIDTH, VERSION, WIDTH, observe)
from neural_live import controller_files, driver_path, load_approved, logits
from neural_model import Agent, load_tensors, motion_prior, save_tensors


class MechanicsTests(TestCase):
    def test_awareness_is_appended_after_all_original_offsets(self):
        me = Car(0, 0, (0, 0, 17), (900, 0, 0), 0., 30)
        mate = replace(me, id=2, pos=(-600, 0, 17))
        rival = replace(me, id=1, team=1, pos=(600, 0, 17))
        frame = Frame(0., me, (rival, mate), (900, 0, 100), (0, 160, 0))
        actual = observe(frame)
        self.assertEqual(actual.shape, (WIDTH,))
        self.assertTrue(np.isfinite(actual).all())
        with patch("neural_features.awareness", return_value=range(32)) as extract:
            tagged = observe(frame)
        extract.assert_called_once_with(frame, [mate], [rival])
        np.testing.assert_array_equal(actual[:V2_WIDTH], tagged[:V2_WIDTH])
        np.testing.assert_array_equal(tagged[V2_WIDTH:V3_WIDTH], np.arange(32))
        np.testing.assert_array_equal(tagged[V3_WIDTH:V6_WIDTH], 0.)

    def test_motionless_diagonal_kickoffs_have_no_slip_angle(self):
        blue = Car(0, 0, (-2048, -2560, 17), (0., 0., 0.), pi / 4, 33.)
        orange = replace(blue, id=1, team=1, pos=(2048, 2560, 17), yaw=-3 * pi / 4)
        for me, other in ((blue, orange), (orange, blue)):
            frame = Frame(0., me, (other,), (0, 0, 93), (0, 0, 0), kickoff=True)
            self.assertEqual(observe(frame)[LEGACY_WIDTH + 12], 0.)

    def test_exactly_behind_is_consistent_on_both_teams(self):
        rows = []
        for team, d in enumerate((1, -1)):
            car = Car(0, team, (0, -1000 * d, 17), (0, 500 * d, 0), d * pi / 2, 33.)
            frame = Frame(0., car, (), (0, -2000 * d, 93), (0, 0, 0))
            rows.append(observe(frame)[LEGACY_WIDTH:])
        np.testing.assert_allclose(*rows, atol=1e-6)

    def test_lead_steering_and_race_margins(self):
        me = Car(0, 0, (0, 0, 17), (900, 0, 0), 0., 30)
        mate = replace(me, id=2, pos=(-600, 0, 17))
        rival = replace(me, id=1, team=1, pos=(600, 0, 17))
        out = replace(rival, id=3, pos=(900, 0, 17), demolished=True)
        frame = Frame(0., me, (mate, rival, out), (900, 0, 100), (0, 160, 0))
        features = observe(frame)
        self.assertEqual((VERSION, LEGACY_WIDTH, V2_WIDTH, V3_WIDTH, V6_WIDTH, WIDTH, INPUTS),
                         (8, 141, 165, 197, 368, 640, 1280))
        self.assertEqual(features.shape, (WIDTH,))
        extra = features[LEGACY_WIDTH:]
        self.assertEqual(extra[1], 0.)  # straight ahead now
        self.assertGreater(extra[2], 0.)  # lead the crossing ball
        turning = replace(me, angular=(0, 0, 1.))
        self.assertLess(observe(replace(frame, me=turning))[LEGACY_WIDTH + 4], extra[4])
        np.testing.assert_allclose(extra[17:19], [.5, -.5])

    def test_rotating_the_field_and_swapping_teams_preserves_observations(self):
        def rotate(v):
            return -v[0], -v[1], v[2]

        def swap(car):
            return replace(car, team=1 - car.team, pos=rotate(car.pos), vel=rotate(car.vel),
                           yaw=car.yaw + pi, angular=rotate(car.angular))

        me = Car(0, 0, (120, -800, 60), (-100, 910, 25), 1.72, 51,
                 grounded=False, pitch=.21, roll=-.15, angular=(1.8, -2., .61))
        others = (replace(me, id=1, team=1, pos=(-340, 760, 17)), replace(me, id=2, pos=(800, 500, 17)))
        frame = Frame(4., me, others, (20, -35, 213), (200, 90, -80), scores=(2, 1),
                      spin=(-1., .4, 1.), pads=((340, 200, False, 1.),), remaining=55.)
        mirrored = replace(frame, me=swap(me), others=tuple(map(swap, others)), scores=(1, 2),
                           ball=rotate(frame.ball), velocity=rotate(frame.velocity), spin=rotate(frame.spin),
                           pads=((-340, -200, False, 1.),))
        np.testing.assert_allclose(observe(mirrored), observe(frame), atol=1e-6)


class LegacyAgent(Agent):
    """Reproduce the original actor and forecast outputs for parity checks."""
    def __init__(self, width):
        super().__init__()
        self.trunk[0] = torch.nn.Linear(2 * width, 256)
        if width >= V6_WIDTH:
            # A trained memory residual must survive widening. The default
            # zero-initialized merge would hide an accidental reset.
            torch.nn.init.normal_(self.context.merge.weight, std=.1)
        else:
            del self.context
        if width >= V3_WIDTH:
            self.actor = torch.nn.Linear(143, 24)
            self.future = torch.nn.Linear(128, 24)
            return
        self.actor = torch.nn.Linear(128, 24)
        self.future = torch.nn.Linear(128, 9)

    def encode(self, x):
        return super().encode(x) if hasattr(self, "context") else self.trunk(x)

    def forward(self, x):
        if self.trunk[0].in_features >= V3_WIDTH * 2:
            return super().forward(x)
        hidden = self.trunk(x)
        return self.actor(hidden).view(-1, 8, 3) + self.prior, self.value(hidden).squeeze(-1), self.future(hidden)


class UpgradeTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(231)
        # Use distinct, nonzero observations for the two time slices and new columns.
        self.x = torch.randn(5, INPUTS)
        self.x[:, 56:133:19] = 1.
        self.x[:, 55:133:19] = 0.

    def prepare(self, version):
        self.width = FRAME_WIDTHS[version]
        self.old = LegacyAgent(self.width)
        self.legacy = self.x.reshape(5, 2, WIDTH)[:, :, :self.width].reshape(5, 2 * self.width)

    def assert_extended(self, key, old, new):
        if key == "trunk.0.weight":
            current = new.reshape(256, 2, WIDTH)
            self.assertTrue(torch.equal(current[:, :, :self.width], old.reshape(256, 2, self.width)))
            self.assertEqual(torch.count_nonzero(current[:, :, self.width:]).item(), 0)
        elif key in CONTEXT_SHAPES:
            self.assertTrue(torch.equal(new, old))
        elif key == "actor.weight":
            self.assertTrue(torch.equal(new[:, :old.shape[1]], old))
            self.assertEqual(torch.count_nonzero(new[:, old.shape[1]:]).item(), 0)
        else:
            self.assertTrue(torch.equal(new[:len(old)], old))
            self.assertEqual(torch.count_nonzero(new[len(old):]).item(), 0)

    def test_actor_uses_separate_detached_movement_predictions_for_active_cars_only(self):
        agent = Agent()
        with torch.no_grad():
            agent.actor.weight.zero_()
            agent.actor.weight[:15, 128:143].copy_(torch.eye(15))
            agent.future.weight.zero_()
            # Different winning classes, including logits requiring stable softmax.
            agent.future.bias[9:24].copy_(torch.tensor([1000., 0., -1., 0., 2., 3., -1., 3., 0.,
                                                       2., 1., 0., 1., 2., 5.]))
        self.x[0, 75] = 0.  # Missing second teammate.
        self.x[0, 112] = 1.  # Demolished second opponent.
        scores, values, forecast = agent(self.x)
        self.assertEqual((scores.shape, values.shape, forecast.shape), ((5, 8, 3), (5,), (5, 24)))
        expected = forecast[:, 9:].detach().reshape(-1, 5, 3).softmax(-1)
        expected[0, [1, 3]] = 0.
        actual = (scores - agent.prior).flatten(1)[:, :15].reshape(-1, 5, 3)
        torch.testing.assert_close(actual, expected)
        scores[:, 0, 0].sum().backward()
        self.assertIsNone(agent.future.weight.grad)
        self.assertIsNone(agent.future.bias.grad)
        self.assertGreater(agent.actor.weight.grad[:, 128:].abs().sum().item(), 0.)
        weights = {k: v.numpy() for k, v in agent.state_dict().items()}
        live = np.stack([logits(weights, row) for row in self.x.numpy()])
        np.testing.assert_allclose(live, scores.detach().numpy(), atol=1e-6)

    def test_current_motion_prior_accounts_for_heading_speed_and_coincident_positions(self):
        from neural_live import motion_prior as live_prior

        x = torch.zeros(1, INPUTS)
        x[0, 9] = .5
        cars = x[0, 38:133].view(5, 19)
        cars[:, 18] = 1.
        cars[:, 3] = torch.tensor([1., -1., 0., 1., 200. / 1150.])
        cars[2, 4] = 1.  # Crossing the lane.
        cars[3, 0] = .5  # At the ball.
        expected = torch.tensor([[3., 0., -4.], [-4., 0., 3.], [-460./120, 0., -460./120],
                                 [-460./120, 0., -460./120], [50./120, 0., -350./120]])
        torch.testing.assert_close(motion_prior(x)[0], expected)
        np.testing.assert_allclose(live_prior(x[0].numpy()), expected.numpy(), atol=1e-6)
        torch.testing.assert_close(Agent()(x)[2][0, 9:].view(5, 3), expected)

    def test_turning_into_a_challenge_only_redirects_ground_momentum(self):
        from neural_live import motion_prior as live_prior
        x = torch.zeros(1, INPUTS)
        x[0, 9] = .5
        cars = x[0, 38:133].view(5, 19)
        cars[:, 18] = 1.
        cars[:, 4] = 1.
        cars[:, 14] = torch.tensor([-.6, .6, -.6, .6, 0.])
        cars[:2, 16] = 1.
        estimates = motion_prior(x)[0]
        self.assertEqual(estimates.argmax(-1).tolist(), [0, 2, 1, 1, 1])
        np.testing.assert_allclose(live_prior(x[0].numpy()), estimates.numpy(), atol=1e-6)

    def test_upgrade_keeps_outputs_and_adam_state_and_resumes_learning(self):
        for version in range(1, VERSION):
            with self.subTest(version=version):
                self.prepare(version)
                self.check_resume(version)

    def test_mismatched_adam_history_does_not_overwrite_the_original(self):
        self.prepare(2)
        path = self.root / "training.pt"
        optimizer = torch.optim.Adam(self.old.parameters()).state_dict()
        first = optimizer["param_groups"][0]["params"][0]
        optimizer["state"][first] = {"exp_avg": torch.zeros(256, 282)}
        torch.save(dict(version=2, generation=27, agent=self.old.state_dict(), optimizer=optimizer), path)
        original = path.read_bytes()
        with self.assertRaises(ValueError):
            load_tensors(path)
        self.assertEqual(path.read_bytes(), original)

    def check_resume(self, version):
        optimizer = torch.optim.Adam(self.old.parameters(), amsgrad=True)
        scores, value, forecast = self.old(self.legacy)
        (scores[:, :5].sum() + value.square().mean() + forecast.square().mean()).backward()
        optimizer.step()
        path = self.root / "training.pt"
        torch.save(dict(version=version, generation=27, agent=self.old.state_dict(), optimizer=optimizer.state_dict()), path)
        original = path.read_bytes()
        record = load_tensors(path)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual((record["version"], record["generation"]), (VERSION, 27))
        agent = Agent()
        agent.load_state_dict(record["agent"])
        resumed = torch.optim.Adam(agent.parameters())
        resumed.load_state_dict(record["optimizer"])
        keys = ["trunk.0.weight", "actor.weight", "future.weight", "future.bias"]
        if version >= 6:
            keys.extend(CONTEXT_SHAPES)
        for key in keys:
            old_param, new_param = self.old.get_parameter(key), agent.get_parameter(key)
            self.assert_extended(key, old_param, new_param)
            before, after = optimizer.state[old_param], resumed.state[new_param]
            self.assertEqual(before["step"].item(), after["step"].item())
            for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                self.assert_extended(key, before[name], after[name])
        with torch.no_grad():
            scores, value, forecast = agent(self.x)
            if version >= 3:
                torch.testing.assert_close((scores, value, forecast), self.old(self.legacy))
            else:
                torch.testing.assert_close((scores, value, forecast[:, :9]), self.old(self.legacy))
                torch.testing.assert_close(forecast[:, 9:], motion_prior(self.x).flatten(1))
        scores, value, forecast = agent(self.x)
        (scores[:, :5].sum() + value.square().mean() + forecast[:, 9:].sum()).backward()
        resumed.step()
        self.assertEqual(after["step"].item(), 2)
        updated = agent.trunk[0].weight.reshape(256, 2, WIDTH)[:, :, self.width:]
        self.assertTrue((updated.abs().sum((0, 2)) > 0).all())
        self.assertGreater(agent.actor.weight[:, 128:].abs().sum().item(), 0.)
        self.assertGreater(agent.future.weight[9:].abs().sum().item(), 0.)
        save_tensors(path, dict(agent=agent.state_dict(), optimizer=resumed.state_dict()))
        self.assertTrue(torch.equal(load_tensors(path)["agent"]["trunk.0.weight"], agent.trunk[0].weight))

    def test_average_is_upgraded_independently_of_training_weights(self):
        self.prepare(6)
        average = LegacyAgent(V6_WIDTH)
        path = self.root / "training.pt"
        data = dict(version=6, agent=self.old.state_dict(), playing=average.state_dict(),
                    playing_steps=55, playing_milestones=4)
        torch.save(data, path)
        result = load_tensors(path)
        self.assertEqual((result["playing_steps"], result["playing_milestones"]), (55, 4))
        for key, source in (("agent", self.old), ("playing", average)):
            model = Agent()
            model.load_state_dict(result[key])
            self.assert_extended("trunk.0.weight", source.trunk[0].weight, model.trunk[0].weight)
            torch.testing.assert_close(model(self.x), source(self.legacy))
        data["playing"]["trunk.0.weight"] = Agent().trunk[0].weight.detach()
        torch.save(data, path)
        with self.assertRaisesRegex(ValueError, "playing average"):
            load_tensors(path)

    def test_v6_memory_is_required_for_checkpoints_and_exports(self):
        self.prepare(6)
        path, export = self.root / "model.pt", self.root / "exhibition.v6.npz"
        state = {k: v for k, v in self.old.state_dict().items() if k not in CONTEXT_SHAPES}
        torch.save(dict(version=6, agent=state), path)
        with self.assertRaises(ValueError):
            load_tensors(path)
        np.savez(export, version=np.int64(6), generation=np.int64(7), **{k: v.numpy() for k, v in state.items()})
        with self.assertRaises(ValueError):
            load_approved(export)

    def test_mode_specific_v6_files_are_preferred_until_a_current_export_exists(self):
        self.prepare(6)
        tensors = {k: v.numpy() for k, v in self.old.state_dict().items()}
        name = self.root / "approved-2.npz"
        prior = name.with_suffix(".v6.npz")
        name.with_suffix(".v5.npz").touch()
        np.savez(prior, version=np.int64(6), generation=np.int64(9), size=np.int64(2), **tensors)
        self.assertEqual(next(controller_files(self.root, (2, 2))), (prior, False))
        self.assertEqual(load_approved(prior)[0], 9)
        with self.assertRaises(ValueError):
            load_approved(prior, 3)
        wrong_mode = self.root / "approved-3.v6.npz"
        wrong_mode.write_bytes(prior.read_bytes())
        with self.assertRaises(ValueError):
            load_approved(wrong_mode)
        current = driver_path(name)
        np.savez(current, version=np.int64(VERSION), generation=np.int64(10), size=np.int64(2),
                 **load_approved(prior)[1])
        self.assertEqual(next(controller_files(self.root, (2, 2))), (current, False))
        self.assertEqual(load_approved(current)[0], 10)

    def test_approved_and_exhibition_exports_keep_their_logits(self):
        for version in range(1, VERSION):
            self.prepare(version)
            tensors = {k: v.numpy() for k, v in self.old.state_dict().items()}
            expected = self.old(self.legacy)[0].detach().numpy()
            for name in ("approved.npz", "exhibition.npz", "approved-3.npz"):
                with self.subTest(version=version, name=name):
                    path = self.root / name
                    mode = {"size": np.int64(3)} if name == "approved-3.npz" else {}
                    np.savez(path, version=np.int64(version), generation=np.int64(7), **mode, **tensors)
                    generation, weights = load_approved(path)
                    self.assertEqual(generation, 7)
                    for key in ("trunk.0.weight", "actor.weight", "future.weight", "future.bias"):
                        self.assert_extended(key, self.old.get_parameter(key), torch.from_numpy(weights[key]))
                    actual = np.stack([logits(weights, row) for row in self.x.numpy()])
                    np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_reject_unknown_versions_and_mismatched_input_dimensions(self):
        checkpoint, export = self.root / "model.pt", self.root / "approved.npz"
        current = Agent().state_dict()
        for actual in FRAME_WIDTHS:
            if actual != VERSION:
                self.prepare(actual)
            state = current if actual == VERSION else self.old.state_dict()
            for version in (0, VERSION + 1, *FRAME_WIDTHS, True, 1.0):
                if type(version) is int and version == actual:
                    continue
                with self.subTest(actual=actual, version=version):
                    torch.save(dict(version=version, agent=state), checkpoint)
                    with self.assertRaises(ValueError):
                        load_tensors(checkpoint)
                    np.savez(export, generation=np.int64(8), version=np.asarray(version),
                             **{k: v.numpy() for k, v in state.items()})
                    with self.assertRaises(ValueError):
                        load_approved(export)
