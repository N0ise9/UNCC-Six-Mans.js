"""Verified decisions are shared as examples, never as PPO trajectories."""
from math import pi
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Controls
from match_exchange import Exchange, Exercise, QUALITY, values
from match_free_play import Adapter, play
import match_freedom
from match_live import SHAPES
from simulation import Simulation, rs
from tests.match.test_match_demonstrations import scene
from tests.match.test_match_free_play import motors, zeros


def shooting_start(sim, striker):
    """A rolling approach to a stationary ball, with the other car far away."""
    sim.reset("attack")
    d = 1-2*striker
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0., d*2450., 93.)))
    sim._cars[striker].set_state(rs.CarState(
        pos=rs.Vec(0., d*1030., 17.), vel=rs.Vec(0., d*1350., 0.),
        rot_mat=rs.Angle(yaw=d*pi/2).as_rot_mat()))
    sim._cars[1-striker].set_state(rs.CarState(pos=rs.Vec(2950., 0., 17.)))
    sim._observe()


class Shadow:
    """A different protected proposal and tactic on every decision."""
    def __init__(self):
        self.seats = [SimpleNamespace(key=None)]
        self.tick = 0

    def __call__(self, frames, fresh):
        self.tick += 1
        self.seats[0].key = "car_control" if self.tick % 2 else "pathing"
        self.reference = Controls(-.5, -self.tick/64, boost=bool(self.tick % 2))
        return [self.reference]


class ExchangeTests(TestCase):
    def test_verified_shot_keeps_same_tick_proposal_and_command_with_only_prior_history(self):
        for striker in (0, 1):
            sim = Simulation(192, 1, reference=True)
            shooting_start(sim, striker)
            shadow = Shadow()
            exchange = Exchange(1-striker, shadow)
            # Independently build exactly what the driver could see as it
            # chose each action, before even constructing the rival's command.
            driver = Adapter(zeros(match_freedom.SHAPES), np.random.default_rng(7))
            expected = {}
            for t in range(60):
                frames = [sim.neural_frame(i) for i in range(2)]
                exchange.observe(sim, frames, t, t == 0, [Controls()])
                _, (x, _, _) = driver.step(frames[striker], None, shadow.reference,
                                           key=shadow.seats[0].key)
                issued = [Controls(), Controls()]
                issued[striker] = Controls(1., pitch=(t+1)/64)
                expected[issued[striker]] = x
                # Refinement changes the last physical input, not the
                # supervised label for the decision that began the interval.
                refined = issued.copy()
                refined[striker] = Controls(.5, pitch=-.5)
                goal = sim.step_neural(*issued, refine=lambda *_: refined)
                executed = tuple(Controls(*values(car.get_controls())) for car in sim._cars)
                after = [sim.frame(i) for i in range(2)]
                exchange.step(t, frames, after, issued, False, executed=executed)
                driver.executed(executed[striker])
                if after[striker].touched:
                    self.assertEqual(exchange.finish()["lessons"], [])
                if goal:
                    break
            self.assertTrue(goal)
            result = exchange.finish()
            self.assertFalse(result["discoveries"])
            self.assertGreaterEqual(len(result["lessons"]), 2)
            for x, command, weight in result["lessons"]:
                self.assertEqual(weight, QUALITY["shot"])
                self.assertEqual(x.dtype, np.float32)
                np.testing.assert_array_equal(x, expected[command])
            match_freedom._lesson_batch(result["lessons"])

    def test_only_verified_distinct_learner_actions_are_discoveries(self):
        sim = Simulation(17, 1)
        sim.reset("attack")
        for action, touches, keep in ((Controls(1.), (0,), False),
                                      (Controls(1., .08), (0,), False),
                                      (Controls(1., .4), (0, 1), False),
                                      (Controls(1., .4), (0,), True),
                                      (Controls(1., jump=True), (0,), True)):
            exchange = Exchange(0, None)
            before = scene(0, 5080.)
            after = scene(1, 5220., 1800., touches=touches, scores=(1, 0))
            exchange.observe(sim, before, 0, True, [Controls(1.)])
            exchange.step(0, before, after, [action, Controls()], False)
            result = exchange.finish()
            self.assertFalse(result["lessons"])
            self.assertEqual(bool(result["discoveries"]), keep)
            if keep:
                example, = result["discoveries"]
                self.assertEqual((example[0], example[2], example[4]), (before[0], "shot", action))

    def test_training_rival_shot_emits_examples_but_only_learner_ppo_paths(self):
        foundation = zeros(SHAPES)
        actor = zeros(match_freedom.SHAPES)
        rival = Controls(1.)
        def reset(sim, start):
            if start == "kickoff":
                sim.reset(start)
            else:
                shooting_start(sim, 0)
        exercise = Exercise("midfield", "varied", "Nexto")
        # Script only the third-party team's commands. RocketSim, the
        # reference motors, shot verification and exchange all run normally.
        with motors(1), patch("match_free_play.reset", reset), \
                patch("match_opponents.opponent", return_value=lambda *_: [rival]) as factory:
            result = play(Path(), foundation, actor, 1, 1, exercise, 214, 3, True)
        self.assertEqual(tuple(factory.call_args.args[-1]), (0,))
        self.assertEqual(result["counts"]["goalsAgainst"], 1)
        path, = result["paths"]
        self.assertEqual(len(path), result["counts"]["decisions"])
        self.assertTrue(result["lessons"])
        self.assertTrue(all(cmd == rival and weight == QUALITY["shot"]
                            for _, cmd, weight in result["lessons"]))
        self.assertEqual((result["source"], result["rival"], result["mode"]), ("varied", "Nexto", 1))

    def test_retry_restores_prior_physics_without_replaying_commands(self):
        sim = Simulation(17, 1)
        sim.reset("midfield")
        sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(2000., 1000., 93.)))
        sim._cars[0].set_state(rs.CarState(
            pos=rs.Vec(-1500., -2200., 17.), vel=rs.Vec(0., 700., 0.),
            rot_mat=rs.Angle(yaw=pi/2).as_rot_mat()))
        sim._cars[1].set_state(rs.CarState(pos=rs.Vec(1500., 3200., 17.)))
        sim._observe()
        exchange = Exchange(0, None)
        commands = [Controls(1.), Controls()]
        for t in range(19):
            frames = [sim.neural_frame(i) for i in range(2)]
            exchange.observe(sim, frames, t, t == 0, commands[:1])
            sim.step_neural(*commands)
            exchange.step(t, frames, [sim.frame(i) for i in range(2)], commands, t == 18)
        retry, = exchange.finish()["mistakes"]
        self.assertGreater(sim.frame(0).me.pos[1], -1200.)
        exercise = Exercise(retry, "retry", "protected")
        with motors(1):
            game = play(Path(), zeros(SHAPES), zeros(match_freedom.SHAPES), 1, 0, exercise, 232, 1, True)
        x = game["paths"][0][0][0][0]
        self.assertAlmostEqual(x[1], -2200./5200.)
        np.testing.assert_array_equal(x[-17:-9], 0.)
        self.assertFalse(game["lessons"])

    def test_held_out_games_never_construct_an_exchange_or_emit_examples(self):
        foundation = zeros(SHAPES)
        actor = zeros(match_freedom.SHAPES)
        with patch("match_free_play.Exchange") as capture:
            for rival in ("protected", "standard", "Nexto"):
                exercise = Exercise("midfield", "varied", rival, foundation)
                with self.assertRaises(ValueError):
                    play(Path(), foundation, actor, 1, 0, exercise, 433, 1, False)
            for candidate in (None, actor):
                with motors(1):
                    game = play(Path(), foundation, candidate, 1, 0, "midfield", 433, 1, False)
                self.assertEqual(set(game), {"paths", "counts"})
                self.assertEqual(game["paths"], [])
            capture.assert_not_called()
