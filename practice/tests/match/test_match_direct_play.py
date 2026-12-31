"""Absolute control parity across training, bootstrap, deterministic play and tests."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Controls
from match_attack_probe import Case
from match_exchange import Exercise, values
import match_free_play as game
import match_freedom
import match_learner_probe as probe
from match_live import SHAPES
from match_policy import BASE_WIDTH, INDEX, N, WIDTH
from match_rotation import Rotation, SIGNALS
from simulation import Simulation
from tests.match.test_match_free_play import motors, zeros


def direct():
    return match_freedom.Direct(zeros(match_freedom.SHAPES))


class DirectPlay(TestCase):
    def test_absolute_commands_ignore_proposal_and_hold_through_brake_pulses(self):
        sim = Simulation(233, 2)
        sim.reset("kickoff")
        frame = sim.neural_frame(0)
        weights = direct()
        weights.weights[-1][:5] = (-.4, 9., -9., 9., -9.)
        weights.weights[-1][10:13] = 12.
        driver = game.Adapter(weights, None)
        with patch("match_free_play.spawn_role", return_value=1) as rank, \
                patch("match_policy.kickoff_role", side_effect=AssertionError):
            action, record = driver.step(frame, None, None)
        self.assertIsNone(record)
        self.assertTrue(-.5 < action.throttle < -.3)
        self.assertEqual(values(action)[1:], (1., -1., 1., -1., True, True, True))
        pulse = Controls(-1., .2, boost=True)
        driver.executed(pulse)
        for i in range(1, 8):
            self.assertEqual(driver.refine(replace(frame, time=i/120), None), action)
        driver.rng = np.random.default_rng(11)
        _, (x, _, _) = driver.step(replace(frame, time=8/120), None, Controls(1.), key="kickoff")
        rank.assert_called_once_with(frame)
        self.assertEqual(x[26], .5)  # observed spawn rank, even after moving
        self.assertFalse(x[BASE_WIDTH-N:BASE_WIDTH].any())
        self.assertFalse(x[-8:].any())
        np.testing.assert_allclose(x[-17:-9], values(pulse))
        self.assertEqual(x[-9], bool(frame.flip_available))

    def test_bootstrap_is_same_causal_state_as_absolute_driver_with_no_teacher_token(self):
        rng = np.random.default_rng(443)
        for start in ("kickoff", "midfield"):
            sim = Simulation(23, 2)
            sim.reset(start)
            rotation = Rotation()
            assisted = game.Adapter(zeros(match_freedom.SHAPES), rng)
            free = game.Adapter(direct(), rng)
            for tick in range(4):
                f = sim.neural_frame(2)
                role = rotation.observe(sim.neural_frame(0), False, Counter())[0].get(f.me.id)
                ref = Controls(.8, -.33, jump=tick == 2, handbrake=tick == 1)
                _, (old, _, _) = assisted.step(f, role, ref, key="pathing")
                _, (current, _, _) = free.step(f, role, None)
                x, label, weight = game.bootstrap(old)
                np.testing.assert_array_equal(x, current)
                np.testing.assert_allclose(values(label), values(ref))
                self.assertEqual(weight, 1.)
                self.assertTrue(old[-8:].any())
                if tick:
                    self.assertEqual(old[BASE_WIDTH-N+INDEX["pathing"]], 1.)
                if not f.kickoff:
                    self.assertTrue(x[WIDTH:WIDTH+SIGNALS].any())
                assisted.executed(ref)
                free.executed(ref)
                sim.step_neural(Controls(), Controls(), ref, Controls())

    def test_self_play_needs_no_teacher_and_emits_only_our_exploration_paths(self):
        for side in (0, 1):
            frozen = direct()
            observed = []
            sample = match_freedom.sample
            def track(weights, x, rng):
                observed.append((weights is frozen, rng is None))
                return sample(weights, x, rng)
            exercise = Exercise("kickoff", "varied", "self", frozen, bootstrap=True)
            with patch.object(game, "MatchTeam", side_effect=AssertionError), \
                    patch.object(game, "Exchange", side_effect=AssertionError), \
                    patch.object(game, "spawn_role", wraps=game.spawn_role) as ranks, \
                    patch.object(match_freedom, "sample", track):
                result = game.play(Path(), None, direct(), 2, side, exercise, 12, 1, True)
            self.assertEqual(set(result), {"paths", "counts", "mode", "source", "rival"})
            self.assertEqual(Counter(observed), {(True, True): 30, (False, False): 30})
            self.assertEqual(ranks.call_count, 4)  # once per seat, both sides
            self.assertEqual(sorted(float(p[0][0].x[26]) for p in result["paths"]), [0., .5])
            times = {float(record.x[29]) for path in result["paths"] for record, _, _ in path}
            self.assertEqual(len(times), 1)
            self.assertGreater(times.pop(), 1/300.)
            self.assertEqual([len(p) for p in result["paths"]], [15, 15])
            self.assertEqual(result["counts"]["decisions"], 30)
            self.assertEqual(result["counts"]["changed"], 0)
            self.assertAlmostEqual(result["counts"]["reward"], sum(
                r for path in result["paths"] for _, r, _ in path)/2)
            for path in result["paths"]:
                self.assertTrue(path[-1][-1])
                for (x, _, _), _, _ in path:
                    self.assertFalse(x[-8:].any())
            match_freedom._batch(result["paths"], direct=True)
        with self.assertRaises(ValueError):
            bad = Exercise("midfield", "varied", "self", zeros(match_freedom.SHAPES))
            game.play(Path(), None, direct(), 1, 0, bad, 10, 1, True)

    def test_only_opted_in_assisted_training_returns_bootstrap_examples(self):
        base = zeros(SHAPES)
        exercise = Exercise("midfield", "varied", "protected", bootstrap=True)
        with motors(1):
            history = game.play(Path(), base, zeros(match_freedom.SHAPES), 1, 0, exercise, 19, 1, True)
        self.assertEqual(len(history["bootstrap"]), 15)
        for ((obs, _, _), _, _), (x, command, _) in zip(history["paths"][0], history["bootstrap"], strict=True):
            np.testing.assert_allclose(values(command), obs[-8:])
            self.assertFalse(x[-8:].any())
        with motors(1):
            no = game.play(Path(), base, zeros(match_freedom.SHAPES), 1, 0,
                           replace(exercise, bootstrap=False), 19, 1, True)
        self.assertNotIn("bootstrap", no)
        self.assertEqual(no["counts"], history["counts"])
        with motors(1), patch.object(game, "MatchTeam", wraps=game.MatchTeam) as opponents:
            judged = game.play(Path(), base, direct(), 1, 0, "midfield", 19, 1, False)
        opponents.assert_called_once()  # protected opponent only
        self.assertEqual(judged["paths"], [])
        self.assertNotIn("bootstrap", judged)

    def test_nexto_probe_runs_absolute_driver_without_reference_or_exploration(self):
        actor = direct()
        actor.weights[-1][11] = 12.
        def stationary(*args):
            return lambda frames, reset: [Controls() for _ in frames]
        with patch.object(probe, "NextoTeam", stationary), patch.object(probe, "MatchTeam", side_effect=AssertionError), \
                patch.object(match_freedom, "sample", wraps=match_freedom.sample) as sample:
            us, rival = probe.play(Case(2, 1, 55, "midfield", 1), None, actor)
        self.assertGreater(us["boosting"], 0)
        self.assertEqual(rival["boosting"], 0)
        self.assertEqual(len(sample.call_args_list), 30)
        for call in sample.call_args_list:
            self.assertIsNone(call.args[2])
            self.assertFalse(call.args[1][-8:].any())
        self.assertNotIn("vsProposal", probe._report(us))
