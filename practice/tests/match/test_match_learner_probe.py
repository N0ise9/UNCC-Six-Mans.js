"""Deterministic comparisons without a live policy, LAN host or Nexto files."""
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Controls
from match_attack_probe import Case
from match_freedom import SHAPES
import match_learner_probe as probe
from simulation import rs


class Straight:
    def __init__(self, *_):
        self.seats = []

    def __call__(self, frames, reset):
        self.seats = [SimpleNamespace(key="pathing") for _ in frames]
        return [Controls(throttle=-.35) for _ in frames]

    def correct(self, frames, side, commands):
        commands[side::2] = self(frames[side::2], False)


class LearnerProbe(TestCase):
    def test_no_fallback_or_unmatched_snapshot(self):
        with patch.object(probe, "load", return_value=(8, "standard")), patch.object(probe, "sleep"), \
                patch.object(probe, "lineup") as lineup:
            for reply in ((8, "standard", None, "standard", 0, 8), (7, "ref", "actor", "learner", 4, 3)):
                lineup.return_value = reply
                with self.assertRaises(RuntimeError):
                    probe.drivers(probe.HOME)
            lineup.assert_called_with(probe.HOME, 8, "standard", mode="learner", publication={})
            def frozen(*args, publication, **kw):
                publication.update(generation=8, driver=7)
                return 7, "ref", "actor", "learner", 4, 3
            lineup.side_effect = frozen
            self.assertEqual(probe.drivers(probe.HOME)[0]["generation"], 7)

    def test_one_bundle_and_identical_cases_on_both_colors(self):
        calls = []
        def play(case, weights, actor, *, home):
            calls.append((case, weights, actor))
            row = Counter(ticks=120, motorTicks=15, windows=1)
            return row+Counter(goalsFor=int(bool(actor))), row

        cases = probe.scenarios(1, [1, 3], 210, 1, "open")
        with patch.object(probe, "load", return_value=(9, "current")) as load, \
                patch.object(probe, "lineup", return_value=(9, "base", "delta", "learner", 2, 7)), \
                patch.object(probe, "play", play):
            result = probe.benchmark(iter(cases))
        load.assert_called_once()
        for variant in (("base", "delta"), ("base", None), ("current", None)):
            self.assertEqual([c for c, *args in calls if tuple(args) == variant], list(cases))
        self.assertEqual(result["controlUpdates"], 2)
        for key in ("protected", "standard"):
            self.assertEqual(result["all"]["learnerVs"][key]["better"], len(cases))
            self.assertEqual(result["3v3"][key]["norm"]["windows"], len(cases)//2)

    def test_actual_controls_reach_rocketsim_and_feedback_includes_brake_pulses(self):
        def setup(sim, start):
            sim.reset(start)
            sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, 0, 93)))
            for i, car in enumerate(sim._cars):
                car.set_state(rs.CarState(pos=rs.Vec(-1900, (-1)**i*1700, 17),
                    vel=rs.Vec(1500, 0, 0), is_on_ground=True, wheels_with_contact=(True,)*4, boost=75))
            sim._observe()

        executed = []
        class Tracking(probe.Adapter):
            def executed(self, command):
                executed.append(command)
                super().executed(command)

        weights = [np.zeros(shape, np.float32) for shape in SHAPES]
        with patch.object(probe, "MatchTeam", Straight), patch.object(probe, "NextoTeam", Straight), \
                patch.object(probe, "reset", setup), patch.object(probe, "Adapter", Tracking):
            for side in (0, 1):
                case = Case(1, side, 130, "midfield", 1)
                protected, _ = probe.play(case, ())
                weights[-1][11] = 0.
                executed.clear()
                same, _ = probe.play(case, (), weights)
                self.assertEqual(same["changed"], 0)
                self.assertEqual(same["speed"], protected["speed"])
                self.assertEqual(len(executed), 15)
                self.assertIn(executed[0].throttle, (-1., 0.))
                weights[-1][11] = 8.  # Toggle boost at every 15 Hz decision.
                executed.clear()
                learner, rival = probe.play(case, (), weights)
                self.assertEqual(learner["ticks"], 120)
                self.assertEqual(learner["boostChanges"], 15)
                self.assertEqual(learner["boosting"], 120)
                self.assertTrue(all(c.boost for c in executed))
                self.assertGreater(learner["speed"], protected["speed"])
                self.assertEqual(rival["boosting"], 0)
