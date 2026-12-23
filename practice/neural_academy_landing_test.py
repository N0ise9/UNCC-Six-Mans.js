"""Physics and checkpoint tests for Recovery and the signed throttle axis."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from academy_episode import episode
from academy_mechanics import Mechanics, _upgrade
from academy_model import Driver, controller
from arena import Controls
from neural_features import OBJECTIVES
from neural_trials import _car
from simulation import Simulation, brake_ticks


class LandingTests(TestCase):
    def test_only_qualified_airborne_practice_teaches_the_saved_controller(self):
        with TemporaryDirectory() as root:
            trainer = Mechanics(Path(root), 123, Driver(precision=True), 12, workers=1)
            self.addCleanup(trainer.pool.close)
            trainer.begin("recovery")
            landing = trainer.model.landing
            optimizer = trainer.landing_optimizer
            rows = [episode("recovery", 1, i, .16, variant=3) for i in range(12)]
            wins = [r for r in rows if r["success"]]
            self.assertGreaterEqual(len(wins), 5)
            old = {k: v.clone() for k, v in trainer.model.state_dict().items()
                   if not k.startswith("landing.")}
            initial = {k: v.clone() for k, v in landing.state_dict().items()}
            bad = [dict(wins[0], **change) for change in (
                dict(success=False), dict(error=99.), dict(efficiency=0.), dict(stability=0.))]
            landing.fit(bad, trainer.skill, trainer.stage, optimizer)
            self.assertFalse(optimizer.state)
            for key, value in initial.items():
                self.assertTrue(torch.equal(value, landing.state_dict()[key]))
            landing.fit(wins, trainer.skill, trainer.stage, optimizer)
            self.assertGreater(landing.evidence[0].item(), 0)
            self.assertTrue(torch.any(landing.gains != 0))
            self.assertFalse(torch.equal(initial["boost.0.weight"], landing.boost[0].weight))
            trainer.checkpoint()
            restored = Mechanics(Path(root), 123, Driver(precision=True), 12, workers=1)
            self.addCleanup(restored.pool.close)
            restored.begin("recovery")
            self.assertTrue(restored.landing_optimizer.state)
            for key, value in landing.state_dict().items():
                self.assertTrue(torch.equal(value, restored.model.landing.state_dict()[key]))
            restored.model.load_state_dict(_upgrade(old))
            for key, value in initial.items():
                self.assertTrue(torch.equal(value, restored.model.landing.state_dict()[key]))

    def test_learned_control_is_limited_to_airborne_recoveries(self):
        from academy_landing import Landing
        model = Landing()
        model.gains.fill_(.2)
        model.evidence.fill_(500)
        x = np.stack([episode("recovery", 1, 9, .15)["states"][0]]*3)
        x[1, 35] = 1.
        x[2, OBJECTIVES["recovery"]] = 0.
        x[2, OBJECTIVES["aerial"]] = 1.
        actions = np.tile([.875, 1.25, 1., 1., 1., 0, 0, 0], (3, 1)).astype(np.float32)
        result = model.apply_to(x, actions)
        self.assertNotEqual(result[0, 4], 1.)
        np.testing.assert_array_equal(result[1:], actions[1:])
        np.testing.assert_array_equal(result[:, [0, 1, 5, 7]], actions[:, [0, 1, 5, 7]])
        self.assertIn(result[0, 6], (0., 1.))


class BrakeTests(TestCase):
    def test_only_frozen_driving_playback_preserves_the_original_brake_response(self):
        model = Driver()
        archive = model.state_dict()
        archive._metadata[""]["version"] = 1
        archive["neutral"] = torch.tensor(.09)
        model.load_state_dict(archive)
        self.assertTrue(controller(model.eval()).shard(0, 1).native_brake)
        self.assertEqual(model.state_dict()._metadata[""]["version"], 1)
        model.resume_practice()
        self.assertFalse(controller(model.eval()).shard(0, 1).native_brake)
        self.assertEqual(model.neutral.item(), 0.)
        self.assertEqual(model.state_dict()._metadata[""]["version"], 2)

    def speed(self, velocity, pedal, steps=1):
        sim = Simulation(62, 1)
        sim._begin(False)
        sim._cars[0].set_state(_car(-400, -2000, 17, 0, velocity, 0))
        sim._cars[1].set_state(_car(800, 2500, 17, 0, 0, 0))
        sim._observe()
        sim.brake_slots = (0,)
        for _ in range(steps):
            sim.step_neural(Controls(throttle=pedal), Controls())
        return sim.frame(0).me.vel[0]

    def test_braking_is_gradual_in_both_directions_and_can_cross_into_reverse(self):
        for sign in (-1, 1):
            speeds = [sign*self.speed(1150*sign, -p*sign) for p in (0, .25, .5, .75, 1)]
            self.assertTrue(all(a > b > 0 for a, b in zip(speeds, speeds[1:])), speeds)
        self.assertLess(self.speed(0, -1.), self.speed(0, -.25))
        self.assertLess(self.speed(0, -.25), 0.)
        self.assertLess(self.speed(300, -.5, 12), 0.)

    def test_native_reverse_at_low_speed_preserves_small_corrections(self):
        for sign in (-1, 1):
            self.assertEqual(brake_ticks(-.025*sign, 25*sign, .3), (8, 0.))
            self.assertEqual(brake_ticks(-.25*sign, 26*sign), (2, 0.))
            velocities = [sign*self.speed(20*sign, -p*sign) for p in (.025, .1, .25, .5)]
            self.assertTrue(all(a > b for a, b in zip(velocities, velocities[1:])), velocities)

    def test_a_light_pedal_accumulates_fractional_brake_ticks(self):
        carry = ticks = 0
        for _ in range(10):
            active, carry = brake_ticks(-.025, 1000., carry)
            ticks += active
        self.assertEqual(ticks, 2)
        self.assertEqual(brake_ticks(-.025, -100., .4), (8, 0.))
        self.assertLess(self.speed(1150, -.025, 10), self.speed(1150, 0., 10))
