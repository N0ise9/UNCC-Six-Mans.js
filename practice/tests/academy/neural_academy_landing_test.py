"""Physics and checkpoint tests for Recovery and the signed throttle axis."""
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_landing import plan_routes
from academy_mechanics import (Instruction, Mechanics, Player, _simulate, _upgrade,
                               cases, controls, curriculum)
from academy_model import Driver, controller
from arena import Controls
from neural_features import INPUTS, OBJECTIVES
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


class RouteTests(TestCase):
    def setUp(self):
        self.model = Player(Driver(precision=True)).eval()
        # Known damping, neutral buttons and forward pedal. No live checkpoint.
        with torch.no_grad():
            for parameter in self.model.net.parameters():
                parameter.zero_()
            self.model.landing.gains.copy_(torch.tensor([[-3.3, -.77], [2.3, -.7], [-3., -.55]]))

    def starts(self, count):
        x = np.zeros((count, INPUTS), np.float32)
        x[:, OBJECTIVES["recovery"]] = 1
        x[:, 21] = 900/5200
        x[:, 22] = 900/2300
        x[:, 25] = 1.
        x[:, 34] = .75
        x[:, 9] = 1480/5200
        return x

    def test_plans_respect_moving_traffic_and_missing_or_demolished_cars(self):
        x = self.starts(7)
        x[:, 9] = 400/5200  # ball itself is clear of touchdown
        for row, column in ((1, 38), (2, 76), (3, 38), (4, 76), (5, 38), (6, 76)):
            x[row, column] = 4710/5200
            x[row, column+3] = -1000/2300
            x[row, column+18] = 1.
        x[3, 38+17] = 1.  # demolished
        x[4, 76+18] = 0.  # missing
        x[5, 35] = 1.  # already grounded
        x[6, 34] = 0.  # out of boost
        plan = plan_routes(self.model, x)
        np.testing.assert_array_equal(plan.turns != 0, [False, True, True, False, False, False, False])

    def test_opposite_sides_and_short_or_long_flights(self):
        x = self.starts(4)
        x[:2, 10] = np.array([140, -140])/5200
        x[2:, 21] = np.array([300, 1950])/5200
        plan = plan_routes(self.model, x)
        np.testing.assert_array_equal(plan.turns, [-1, 1, 0, 0])
        actions = np.zeros((2, 8), np.float32)
        plan.steer(x[[1, 0]], actions, [1, 0], 3)
        np.testing.assert_array_equal(actions[:, 3], [2., 0.])
        np.testing.assert_array_equal(actions[:, 6], [1., 1.])
        plan.steer(x[[1, 0]], actions, [1, 0], 11)
        np.testing.assert_array_equal(actions[:, 6], [0., 0.])

    def test_only_decisive_verified_pairs_change_an_archived_preference(self):
        landing = self.model.landing
        x = self.starts(1)
        plan = plan_routes(self.model, x)
        self.assertNotEqual(plan.turns[0], 0.)
        group = plan.groups[0]
        win = dict(success=True, error=.1, seconds=2., efficiency=.9, stability=.9)
        miss = dict(win, efficiency=.1)
        def compare(first, second):
            trial = dict(first, route_test=(group, True, second))
            landing.compare([trial], curriculum("recovery"), dict(level=7, practiceRadius=2.))
            self.assertEqual(trial, first)
        compare(win, win)
        compare(miss, miss)
        self.assertEqual(landing.route_wins.sum(), 0)
        for _ in range(3):
            compare(miss, win)
        self.assertNotEqual(plan_routes(self.model, x).turns[0], 0.)
        compare(miss, win)
        self.assertEqual(plan_routes(self.model, x).turns[0], 0.)
        self.assertNotEqual(plan_routes(self.model, x, alternate=True).turns[0], 0.)
        state = self.model.state_dict()
        state.pop("landing.route_wins")
        restored = Player(Driver(precision=True))
        restored.load_state_dict(_upgrade(state))
        torch.testing.assert_close(restored.landing.gains, landing.gains)
        self.assertEqual(restored.landing.route_wins.sum(), 0)

    def test_serial_batch_retry_and_reordering_match_with_live_physics(self):
        args = [a for _, a in cases("recovery", 1026, 6, 5, None)]
        original = Decisions(self.model, args)
        rows = episodes_batch(args, original)
        self.assertTrue(original.routes.turns.any())
        self.assertGreater(len({len(r["actions"]) for r in rows}), 1)
        retry = episodes_batch(args, Decisions(self.model, args, rows))
        for index in (0, 1, 4):
            case, row = args[index], rows[index]
            rng = Random(f"retry/{case[2]}")
            for result, actual in ((row, controls(self.model)),
                                   (retry[index], controls(self.model, rng, len(row["actions"])))):
                replay = episode(*case, actual)
                np.testing.assert_allclose(result["actions"], replay["actions"], atol=1e-6)
                self.assertEqual(result["success"], replay["success"])

    def test_route_trials_stay_out_of_grades_and_retired_starts(self):
        batch = list(cases("recovery", 1026, 3, 5, None))
        batch.append(next(cases("recovery", 1027, 3, 5, None)))
        guide = Instruction(5, 5., 2, capture=(1026, 0))
        observed = _simulate(self.model, batch, False, diagnose=True)
        practice = _simulate(self.model, batch, guide)
        self.assertTrue(any("route_test" in first for first, _, _ in practice))
        self.assertNotIn("route_test", practice[-1][0])
        for grade, (first, _, _) in zip(observed, practice, strict=True):
            self.assertNotIn("route_test", grade)
            for key in ("success", "error", "seconds", "efficiency", "stability"):
                self.assertEqual(grade[key], first[key])

    def test_lateral_recovery_avoids_a_real_challenge_on_the_same_start(self):
        # Independent three-car team start. Keep the opponent and ball live.
        args = [list(cases("recovery", 29831, 90, 7, 2))[28][1]]
        straight = Decisions(self.model, args, alternate=True)
        miss = episodes_batch(args, straight, diagnose=True)[0]
        self.assertEqual(straight.routes.turns[0], 0.)
        self.assertFalse(miss["success"])
        self.assertTrue(any(status == 1 and "car collision" in reason
                            for status, reason in miss["checks"].values()))
        evasive = Decisions(self.model, args)
        landing = episodes_batch(args, evasive, diagnose=True)[0]
        self.assertNotEqual(evasive.routes.turns[0], 0.)
        np.testing.assert_array_equal(miss["states"][0], landing["states"][0])
        self.assertTrue(landing["success"])
        self.assertLessEqual(landing["error"], 2.)
        self.assertGreaterEqual(min(landing["efficiency"], landing["stability"]), .5)
        self.assertTrue(landing["actions"][:, 6].any())
        self.assertTrue(all(status == 2 for status, _ in landing["checks"].values()))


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
