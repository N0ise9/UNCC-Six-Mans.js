"""Compatibility of the two-frame controller with its new mechanical inputs."""
from dataclasses import replace
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from arena import Car, Frame
from neural_features import INPUTS, LEGACY_WIDTH, VERSION, WIDTH, observe
from neural_live import load_approved, logits
from neural_model import Agent, load_tensors, save_tensors


class MechanicsTests(TestCase):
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
        self.assertEqual((VERSION, LEGACY_WIDTH, WIDTH, INPUTS), (2, 141, 165, 330))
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


class UpgradeTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(231)
        self.old = Agent()
        self.old.trunk[0] = torch.nn.Linear(282, 256)
        # Use distinct, nonzero observations for the two time slices and new columns.
        self.x = torch.randn(5, INPUTS)
        self.legacy = self.x.reshape(5, 2, WIDTH)[:, :, :141].reshape(5, 282)

    def assert_extended(self, old, new):
        current = new.reshape(256, 2, WIDTH)
        self.assertTrue(torch.equal(current[:, :, :141], old.reshape(256, 2, 141)))
        self.assertEqual(torch.count_nonzero(current[:, :, 141:]).item(), 0)

    def test_upgrade_keeps_outputs_and_adam_state_and_resumes_learning(self):
        optimizer = torch.optim.Adam(self.old.parameters(), amsgrad=True)
        self.old(self.legacy)[1].square().mean().backward()
        optimizer.step()
        path = self.root / "training.pt"
        torch.save(dict(version=1, generation=27, agent=self.old.state_dict(), optimizer=optimizer.state_dict()), path)
        record = load_tensors(path)
        self.assertEqual((record["version"], record["generation"]), (VERSION, 27))
        agent = Agent()
        agent.load_state_dict(record["agent"])
        self.assert_extended(self.old.trunk[0].weight, agent.trunk[0].weight)
        resumed = torch.optim.Adam(agent.parameters())
        resumed.load_state_dict(record["optimizer"])
        before = optimizer.state[self.old.trunk[0].weight]
        after = resumed.state[agent.trunk[0].weight]
        self.assertEqual(before["step"].item(), after["step"].item())
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            self.assert_extended(before[key], after[key])
        with torch.no_grad():
            torch.testing.assert_close(agent(self.x), self.old(self.legacy))
        agent(self.x)[1].square().mean().backward()
        resumed.step()
        self.assertEqual(after["step"].item(), 2)
        updated = agent.trunk[0].weight.reshape(256, 2, WIDTH)[:, :, 141:]
        self.assertTrue((updated.abs().sum((0, 2)) > 0).all())
        save_tensors(path, dict(agent=agent.state_dict(), optimizer=resumed.state_dict()))
        self.assertTrue(torch.equal(load_tensors(path)["agent"]["trunk.0.weight"], agent.trunk[0].weight))

    def test_approved_v1_export_keeps_its_logits(self):
        path = self.root / "approved.npz"
        tensors = {k: v.numpy() for k, v in self.old.state_dict().items()}
        np.savez(path, version=np.int64(1), generation=np.int64(7), **tensors)
        generation, weights = load_approved(path)
        self.assertEqual(generation, 7)
        self.assert_extended(self.old.trunk[0].weight, torch.from_numpy(weights["trunk.0.weight"]))
        expected = self.old(self.legacy)[0].detach().numpy()
        actual = np.stack([logits(weights, row) for row in self.x.numpy()])
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_reject_unknown_versions_and_v2_weights_claiming_v1(self):
        checkpoint, export = self.root / "model.pt", self.root / "approved.npz"
        current = Agent().state_dict()
        for version in (0, VERSION + 1, 1, True, 1.0):
            with self.subTest(version=version):
                # A bool or a float equal to 1 must fail even on a valid v1 model.
                state = current if type(version) is int else self.old.state_dict()
                torch.save(dict(version=version, agent=state), checkpoint)
                with self.assertRaises(ValueError):
                    load_tensors(checkpoint)
                np.savez(export, generation=np.int64(8), version=np.asarray(version),
                         **{k: v.numpy() for k, v in state.items()})
                with self.assertRaises(ValueError):
                    load_approved(export)
