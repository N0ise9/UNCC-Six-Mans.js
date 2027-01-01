"""Calibration and replay checks for the autonomous driving diagnostics."""
from collections import Counter
import json
from math import atan2, pi
from unittest import TestCase
from unittest.mock import patch

import torch

import league_competency as suite
from arena import Controls
from competitive_checks import freeze
from match_freedom import DirectLearner
from match_moves import SPAWNS, STEPS, Strategy
from match_retention import Retention
from simulation import Simulation


class Pursuit:
    """Test-only feasibility control. No inference, boost or hidden state."""
    def __init__(self, lead, rng):
        self.lead = lead

    def step(self, frame, assignment, proposal):
        dx = frame.ball[0]-frame.me.pos[0]
        dy = frame.ball[1]-frame.me.pos[1] + self.lead*frame.velocity[1]
        angle = (atan2(dy, dx)-frame.me.yaw+pi) % (2*pi)-pi
        self.controls = Controls(throttle=1., steer=max(-1., min(1., 4*angle)))
        return self.controls, None

    def midpoint(self, frame):
        return self.controls

    def executed(self, actual):
        pass


class Turnaround(Pursuit):
    """Feasibility witness only. These commands never enter the learner."""
    def __init__(self, setup, rng):
        self.setup = setup
        self.tick = 0

    def step(self, frame, assignment, proposal):
        step, slide, throttle, first, start, drift, behind, lead, boost = self.setup
        dx = frame.ball[0]-frame.me.pos[0]
        dy = frame.ball[1]-frame.me.pos[1]+frame.velocity[1]*lead
        error = (atan2(dy-behind, dx)-frame.me.yaw+pi) % (2*pi)-pi
        side = 1 if frame.ball[0] < 0 else -1
        t = self.tick
        self.tick += 1
        self.controls = Controls(throttle=throttle if t < step else 1.,
            steer=first*side if t < step else max(-1., min(1., 4*error)),
            handbrake=start <= t < start+slide or (t > start+slide and abs(error) > 1.8 and drift),
            boost=t >= boost and abs(error) < .65)
        return self.controls, None


class Competency(TestCase):
    def test_fast_recoveries_are_physically_reachable_on_both_sides(self):
        # One driving line per mirrored pair. Fixed steering parameters
        # make this a repeatable reachability test without a search at runtime.
        lines = (
            (5, 6, 1., -1., 6, False, 146.73914, .71222, 13),
            (1, 3, 1., 1., 3, True, 520.65, .555, 3),
            (2, 1, -1., -1., 7, False, 177.68449, .53221, 12),
            (9, 3, 1., -1., 2, False, 98.68, 1.017, 3),
            (3, 2, -1., 0., 2, True, 454.4612, .50573, 3),
            (2, 4, -1., -1., 5, False, 232.87471, .37045, 13),
            (6, 1, 0., 1., 6, False, 108.32804, .84734, 16),
            (5, 6, -1., 1., 5, True, 488.67, .65, 12),
            (2, 4, -1., 1., 6, True, 287.83751, .55125, 12),
        )
        cases = [c for c in suite._cases() if c.kind == "recovery"]
        with patch.object(suite, "Adapter", Turnaround):
            for i, case in enumerate(cases):
                sim = Simulation(123, 1, reference=True)
                result = suite._play(sim, lines[i//2], case, pace=True)
                self.assertEqual(result, dict(recovery=True, quickRecovery=True), case)

    def test_cases_reflect_positions_headings_and_velocity_as_a_pair(self):
        cases = list(suite._cases())
        self.assertEqual(Counter(c.kind for c in cases),
                         dict(left=60, right=60, recovery=18, defense=24))
        for a, b in zip(cases[::2], cases[1::2], strict=True):
            self.assertAlmostEqual(a.x, -b.x)
            self.assertAlmostEqual(a.ball_x, -b.ball_x)
            self.assertAlmostEqual(a.ball_y, b.ball_y)
            self.assertAlmostEqual(a.yaw+b.yaw, pi)
            self.assertEqual((a.y, a.speed, a.ball_vy), (b.y, b.speed, b.ball_vy))
        self.assertGreater(cases[0].ball_x, 0)
        self.assertEqual(cases[0].kind, "left")

    def test_passive_driving_cannot_succeed_and_every_unanswered_shot_scores(self):
        sim = Simulation(123, 1, reference=True)
        idle = Controls()
        for case in suite._cases():
            for command in (idle, Controls(1.), Controls(1., boost=True), Controls(-1.)):
                suite._start(sim, case)
                self.assertFalse(sim.frame(0).kickoff)
                if case.kind == "defense":
                    self.assertFalse(suite._safe(sim.neural_frame(0)))
                for _ in range(4*suite.MOTOR_HZ):
                    goal = sim.step_neural(command, idle)
                    frame = sim.frame(0)
                    self.assertFalse(frame.touched, (case, command))
                    if case.kind == "defense":
                        self.assertFalse(suite._covers(frame), (case, command))
                    if goal:
                        break
                self.assertEqual(frame.scores[1], int(case.kind == "defense"), (case, command))

    def test_active_turns_can_pass_and_cover_is_distinct_from_a_save(self):
        sim = Simulation(123, 1, reference=True)
        cases = list(suite._cases())
        recovery = next(c for c in cases if c.kind == "recovery" and c.ball_vy == -200)
        shot = next(c for c in cases if c.kind == "defense")
        with patch.object(suite, "Adapter", Pursuit):
            for case in (cases[0], cases[1], recovery):
                self.assertEqual(suite._play(sim, 0., case), {case.kind: True})
            self.assertEqual(suite._play(sim, .4, shot), dict(positioning=True, defense=True))
            self.assertEqual(suite._play(sim, .6, shot), dict(positioning=True, defense=False))

    def test_short_coverage_window_at_midpoint_counts_before_contact(self):
        sim = Simulation(123, 1, reference=True)
        shot = next(c for c in suite._cases() if c.kind == "defense" and c.x == -1050)
        qualifies = []
        covers = suite._covers

        def measure(frame):
            if covers(frame):
                qualifies.append(round(frame.time*120))
                return True
            return False

        with patch.object(suite, "Adapter", Pursuit), patch.object(suite, "_covers", measure):
            result = suite._play(sim, .46, shot)
        self.assertEqual(result, dict(positioning=True, defense=True))
        # This crossing is visible between two main decisions only.
        self.assertEqual(qualifies, [180])

    def test_cover_ignores_first_half_contact_and_later_midpoints(self):
        sim = Simulation(123, 1, reference=True)
        shot = next(c for c in suite._cases() if c.kind == "defense")
        midpoints = []

        class Monitor(Pursuit):
            def midpoint(self, frame):
                midpoints.append(frame)
                return super().midpoint(frame)

        def after_contact(frame):
            return frame.touched or any(f.touched for f in midpoints)

        with patch.object(suite, "Adapter", Monitor), patch.object(suite, "_covers", after_contact):
            result = suite._play(sim, .4, shot)
        self.assertTrue(any(f.touched for f in midpoints[:-1]))
        self.assertEqual(result, dict(positioning=False, defense=True))

    def test_replays_same_frozen_packet_with_live_midpoints_and_no_exploration(self):
        learner = DirectLearner("cpu")
        learner.strategy = Strategy("cpu")
        learner.launches = torch.zeros(len(SPAWNS), STEPS, 8).numpy()
        learner.launches[:, 0, 0] = 1.
        learner.memory = Retention()
        learner.precision = True
        packet = freeze(learner, 45)
        cases = list(suite._cases())
        sample = [cases[0], cases[1], next(c for c in cases if c.kind == "recovery"), cases[-1]]
        calls = []
        original = suite.Adapter.midpoint

        def midpoint(adapter, frame):
            self.assertIsNone(adapter.rng)
            self.assertIsNotNone(adapter.senses)
            calls.append(frame.time)
            return original(adapter, frame)

        with patch.object(suite, "_cases", return_value=sample), patch.object(suite.Adapter, "midpoint", midpoint):
            first = suite.evaluate(packet)
            self.assertEqual(first, suite.evaluate(packet))
        self.assertGreater(len(calls), 0)
        self.assertAlmostEqual(calls[0], 4/120)
        self.assertEqual(first["update"], 45)
        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)
        for key in ("left", "right", "recovery", "positioning", "defense"):
            self.assertEqual(first[key]["total"], 1)
        with self.assertRaises(ValueError):
            suite.evaluate(dict(packet, update=True))
