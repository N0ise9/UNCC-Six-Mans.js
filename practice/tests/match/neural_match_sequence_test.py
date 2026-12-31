"""Skill upgrade, inference parity, on-policy training and checkpoint restore."""
from concurrent.futures import Future
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from arena import Controls
from match_autonomy import Autonomy
from match_brain import decision
from match_freedom import DirectLearner, INPUTS, sample
from match_free_play import Adapter
from match_live import SHAPES
from match_retention import LENGTH
from tests.match.neural_match_retention_test import example
from simulation import Simulation
from tests.match.test_match_launch_library import SEEDS, calibrated


class TestSequences(TestCase):
    def setUp(self):
        self.report = {}
        learner = DirectLearner("cpu")
        obs = np.zeros(INPUTS, np.float32)
        _, record = sample(learner.export(), obs, np.random.default_rng(3))
        learner.update([[(record, .2, True)]])
        Autonomy("cpu", self.report, 10)
        self.report["autonomous"].update(ready=True, updates=1)
        self.player = Autonomy("cpu", self.report, 11, learner.state())
        self.assertIsNone(self.player.challenger().moves)
        with calibrated():
            self.player.enable_moves(Path(), tuple(np.zeros(s, np.float32) for s in SHAPES))

    def test_upgraded_driver_reaches_stationary_ball_and_releases_on_contact(self):
        actor = self.player.challenger()
        for side in (0, 1):
            for seed in SEEDS:
                sim, driver = Simulation(seed, 1), Adapter(actor, None)
                sim.reset("kickoff")
                pressed = False
                for tick in range(45):
                    f = sim.neural_frame(side)
                    obs = driver.prepare(f, None, None)
                    action, record = driver.step(f, None, None, prepared=obs)
                    self.assertIsNone(record)
                    self.assertTrue(driver.move.taken)
                    pressed |= action.jump
                    hud = decision(actor, obs, f, action, tick, move=driver.move)
                    self.assertEqual(hud["policy"][:5], hud["action"][:5])
                    pair = (Controls(), action) if side else (action, Controls())
                    sim.step_neural(*pair)
                    if sim.frame(side).touched:
                        break
                self.assertTrue(pressed)
                self.assertEqual(set(sim.opening_hits), {side})
                driver.step(sim.neural_frame(side), None, None)
                self.assertIsNone(driver.move)

    def test_choice_can_decline_or_interrupt_and_support_car_stays_independent(self):
        actor = self.player.challenger()
        sim = Simulation(5, 2)
        sim.reset("kickoff")
        drivers = [Adapter(actor, None) for _ in range(2)]
        for i, driver in enumerate(drivers):
            driver.step(sim.neural_frame(2*i), None, None)
        self.assertEqual(sum(driver.move is not None for driver in drivers), 1)
        lead = next(i for i, d in enumerate(drivers) if d.move)
        driver, frame = drivers[lead], sim.neural_frame(2*lead)
        net = tuple(w.copy() for w in actor.moves.network)
        net[-1][13] = -12
        driver.weights = replace(actor, moves=replace(actor.moves, network=net))
        driver.step(frame, None, None)
        self.assertFalse(driver.move.taken)
        driver.step(frame, None, None)
        self.assertIsNone(driver.move)

    def test_open_play_academy_plan_is_optional_and_can_be_finely_adjusted(self):
        sim, actor = Simulation(17, 1), self.player.challenger()
        sim.reset("midfield")
        f = sim.neural_frame(0)
        plan = Controls(.6, -.32, jump=True)
        from match_moves import Sequence
        x = Adapter(actor, None).prepare(f, None, None)
        def choose(bias):
            net = tuple(w.copy() for w in actor.moves.network)
            net[-1][13], net[-1][1] = bias, .02
            variant = replace(actor, moves=replace(actor.moves, network=net))
            return Sequence().choose(variant, x, f, None, None, academy=plan)
        command, _, move = choose(8.)
        self.assertTrue(move.taken)
        self.assertEqual(move.features[-2], -1.)
        self.assertTrue(command.jump)
        self.assertGreater(command.steer, plan.steer)
        self.assertLess(command.steer, plan.steer+.05)
        independent, _, move = choose(-8.)
        self.assertFalse(move.taken)
        self.assertEqual(independent, sample(actor, x, None)[0])

    def test_real_commands_advance_academy_history_and_rejected_jump_cancels_the_plan(self):
        actor = self.player.challenger()
        # A frozen actor that declines this takeoff and keeps both wheels down.
        policy = tuple(np.zeros_like(w) for w in actor.weights)
        net = tuple(w.copy() for w in actor.moves.network)
        net[-1][13] = -12.
        driver = Adapter(replace(actor, weights=policy, moves=replace(actor.moves, network=net)), None)
        sim = Simulation(5, 1)
        sim.reset("midfield")
        f = sim.neural_frame(0)
        seen = []
        motor = SimpleNamespace(previous=Controls(), leap=None, sequence=None, second_jump=None)

        def offer(*args):
            seen.append(motor.previous)
            motor.previous = Controls(jump=True)
            motor.leap, motor.sequence, motor.second_jump = (0., False), object(), True
            return motor.previous

        driver.academy = SimpleNamespace(motor=motor, drive=offer, key="speed_flip", left=3)
        driver.counts, driver.skills = {}, {}
        action, _ = driver.step(f, None, None)
        self.assertFalse(action.jump)
        self.assertEqual(motor.previous, action)
        self.assertEqual((motor.leap, motor.sequence, motor.second_jump, driver.academy.left),
                         (None, None, None, 0))
        pulse = Controls(throttle=-1.)
        driver.executed(pulse)
        driver.step(f, None, None)
        self.assertEqual(seen, [Controls(), pulse])

    def test_timed_jump_release_and_dodge_can_continue_or_interrupt_while_in_flight(self):
        actor = self.player.challenger()
        driver = Adapter(actor, None)
        sim = Simulation(5, 1)
        sim.reset("midfield")
        f = sim.neural_frame(0)
        motor = SimpleNamespace(previous=Controls(), leap=(0., False), sequence=None)
        # Include the exact release edge and extend this option past the
        # ordinary four-step selection interval.
        buttons = [True, True, False, True, False, False]
        commands = iter(Controls(jump=button) for button in buttons)
        driver.academy = SimpleNamespace(motor=motor, drive=lambda *a: next(commands),
                                         key="diagonal_flip", left=3)
        driver.counts, driver.skills = {}, {}
        for i, pressed in enumerate(buttons[:-1]):
            action, _ = driver.step(f, None, None)
            self.assertEqual(action.jump, pressed)
            self.assertEqual(driver.move.features[-1], int(i > 0))
            self.assertTrue(driver.move.taken)
            self.assertIsNotNone(motor.leap)
        net = tuple(w.copy() for w in actor.moves.network)
        net[-1][13] = -12.
        driver.weights = replace(actor, moves=replace(actor.moves, network=net))
        driver.step(f, None, None)
        self.assertFalse(driver.move.taken)
        self.assertIsNone(motor.leap)
        self.assertEqual(driver.academy.left, 0)

    def test_open_play_training_and_weights_only_resume_keep_the_same_proposals(self):
        sim = Simulation(5, 1)
        sim.reset("midfield")
        f = sim.neural_frame(0)
        driver = Adapter(self.player.challenger(), None)
        x = driver.prepare(f, None, None)
        verified = example()
        for obs, _, _ in verified["paths"][0]:
            obs[0][:] = x
        self.assertEqual(self.player.learner.memory.collect([verified], direct=False), 1)
        driver = Adapter(self.player.challenger(), np.random.default_rng(25))
        path = []
        for tick in range(LENGTH):
            _, record = driver.step(f, None, None)
            path.append((record, .02, tick == LENGTH-1))
        job = Future()
        job.set_result(dict(paths=[path], source="regulation", rival="self", complete=False,
                            counts=dict(decisions=LENGTH, games=0)))
        self.player.learn([], [job], [])
        stats = self.player.report["retention"]
        self.assertEqual(stats["decisions"], LENGTH)
        self.assertGreater(stats["openPlay"], 0)
        data = BytesIO()
        torch.save(self.player.state(), data)
        data.seek(0)
        resumed = Autonomy("cpu", self.report, 12, torch.load(data, weights_only=True))
        a, b = self.player.challenger(), resumed.challenger()
        for u, v in zip(a.moves.arrays(), b.moves.arrays(), strict=True):
            np.testing.assert_array_equal(u, v)
        self.assertEqual(Adapter(a, None).step(f, None, None), Adapter(b, None).step(f, None, None))
