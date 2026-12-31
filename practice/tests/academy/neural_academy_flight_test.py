"""Aerial practice must steer across moving passes and execute the requested skill."""
from random import Random
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_flight import FLIGHTS, demonstrate
from academy_flight_aim import FlightAim, plan_flights
from academy_mechanics import Instruction, _upgrade, controls
from academy_suite import curriculum
from arena import Controls
from tests.academy.neural_academy_approach_test import FINAL, untrained
from neural_attacks import reset
from simulation import Simulation


class FlightTests(TestCase):
    @classmethod
    def setUpClass(cls):
        guide = Instruction(7, 2., 1)
        cls.demos = {key: [guide.demonstrate(a) for _, a in starts(key, 2, 91911, 36)]
                     for key in FLIGHTS}

    def test_require_distinct_qualified_examples_of_the_right_maneuver(self):
        p = untrained()
        old = {k: v for k, v in p.state_dict().items() if not k.startswith("flight_aim.")}
        p.load_state_dict(_upgrade(old))
        for i, key in enumerate(FLIGHTS):
            good = next(row for row in self.demos[key] if row["success"] and row["error"] < 2.)
            weak = [dict(good, **change) for change in (
                dict(success=False), dict(proposals=2), dict(error=2.01), dict(seconds=7.),
                dict(stability=.49), dict(efficiency=.49))]
            weak.append({k: v for k, v in good.items() if k != "flightAim"})
            weak.extend(self.demos[FLIGHTS[i-1]])
            p.flight_aim.fit(key, weak, curriculum(key), FINAL)
            self.assertEqual(int(p.flight_aim.examples[i]), 0)
            p.flight_aim.fit(key, [good]*36, curriculum(key), FINAL)
            p.flight_aim.fit(key, [good], curriculum(key), FINAL)
            self.assertEqual(int(p.flight_aim.examples[i]), 1)
            self.assertIsNone(plan_flights(p, good["states"][:1]))

    @skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fit_on_gpu_and_cpu(self):
        cpu, gpu = FlightAim(), FlightAim().cuda()
        for key, demos in self.demos.items():
            for rows in (demos[:24], demos[16:]):
                for learner in (cpu, gpu):
                    learner.fit(key, rows, curriculum(key), FINAL)
        self.assertGreaterEqual(int(cpu.examples.min()), 24)
        for name, buf in gpu.state_dict().items():
            self.assertTrue(buf.is_cuda)
            torch.testing.assert_close(buf.cpu(), cpu.state_dict()[name], atol=0., rtol=0.)

    def test_frozen_controls_on_unseen_moving_balls(self):
        learner = untrained()
        for key, rows in self.demos.items():
            learner.flight_aim.fit(key, rows, curriculum(key), FINAL)
        saved = untrained()
        saved.load_state_dict(learner.state_dict())
        with patch("academy_episode._Proposal", side_effect=AssertionError("Exam used an instructor")), \
             patch("academy_flight.demonstrate", side_effect=AssertionError("Exam used demonstrations")):
            for key in FLIGHTS:
                args = [a for level in (1, 4, 7) for _, a in starts(key, level, 99111, 9)]
                rows = episodes_batch(args, Decisions(saved, args), diagnose=True)
                report = measures(curriculum(key), FINAL, rows)[0]
                self.assertGreaterEqual(report["passed"], len(rows)-1, (key, report))
                self.assertFalse(any("flightAim" in row for row in rows))
                single = episode(*args[0], controls(saved))
                np.testing.assert_array_equal(single["actions"], rows[0]["actions"])
        for k, buf in saved.flight_aim.state_dict().items():
            self.assertTrue(torch.equal(buf, learner.flight_aim.state_dict()[k]))

    def test_wall_shots_replan_for_visible_challengers_before_the_strike(self):
        key = "wall_shot"
        model = untrained()
        model.flight_aim.fit(key, self.demos[key], curriculum(key), FINAL)
        fields = [a for _, a in starts(key, 1, 2026122651, 54)]
        args = [fields[i] for i in (11, 35)]
        # Only the forecast changes. Both assessments play against the
        # same defenders, and the instructor is unavailable throughout.
        with patch("academy_flight.demonstrate", side_effect=AssertionError("Used instructor")):
            with patch("academy_flight._open_lane", return_value=True):
                empty = episodes_batch(args, Decisions(model, args), diagnose=True)
            rows = episodes_batch(args, Decisions(model, args), diagnose=True)
        self.assertEqual(measures(curriculum(key), FINAL, rows)[0]["passed"], len(args))
        for old, new in zip(empty, rows, strict=True):
            self.assertFalse(old["success"])
            self.assertIn("Another car touched the shot", [reason for _, reason in old["checks"].values()])
            first = np.flatnonzero(new["states"][:, 8])[0]
            self.assertFalse(np.array_equal(old["actions"][:first], new["actions"][:first]))
            self.assertTrue(new["actions"][:first, 5].any())
            self.assertGreater(len(new["states"]), first+10)

    def test_covered_bounce_can_use_a_diagonal_dodge_before_impact(self):
        key = "wall_shot"
        model = untrained()
        model.flight_aim.fit(key, self.demos[key], curriculum(key), FINAL)
        fields = [a for _, a in starts(key, 1, 2026122667, 108)]
        args = [fields[i] for i in (3, 55, 61)]
        with patch("academy_flight.demonstrate", side_effect=AssertionError("Used instructor")):
            rows = episodes_batch(args, Decisions(model, args))
        self.assertEqual(measures(curriculum(key), FINAL, rows)[0]["passed"], len(args))
        for row in rows:
            hit, = np.flatnonzero(row["states"][:, 8])
            takeoff, dodge = np.flatnonzero(row["actions"][:hit, 5])
            self.assertGreater(dodge, takeoff+1)
            self.assertFalse(row["states"][dodge, 35])
            self.assertEqual(row["actions"][dodge, 2], 0.)
            self.assertEqual(abs(row["actions"][dodge, 3]-1.), 1.)

    def test_long_wall_crosses_beat_the_covering_defender_in_live_physics(self):
        key = "wall_shot"
        skill = curriculum(key)
        model = untrained()
        model.flight_aim.fit(key, self.demos[key], skill, FINAL)
        # These stale low bounces previously let the covering opponent
        # touch the ball before the shot crossed, despite good initial aim.
        crosses = [a for _, a in starts(key, 7, 2026122517, 108)]
        args = [crosses[i] for i in (14, 15, 25, 60, 87)]
        with patch("academy_flight.demonstrate", side_effect=AssertionError("Used instructor")):
            rows = episodes_batch(args, Decisions(model, args))
        self.assertEqual(measures(skill, FINAL, rows)[0]["passed"], len(args))
        for row in rows:
            touch, = np.flatnonzero(row["states"][:, 8])
            self.assertTrue(row["actions"][:touch, 5].any())
            self.assertFalse(row["states"][touch, 35])
            self.assertGreater(len(row["states"]), touch+10)

    def test_both_teams_finish_in_physics_and_blind_boost_fails(self):
        sim = Simulation(42)
        for key in FLIGHTS:
            for slot in (0, 1):
                for seed in (1, 9, 15):
                    for active in (True, False):
                        sim.fresh_cars()
                        task = reset(sim, 1, slot, key, Random(seed), 1., academy=True)
                        frame = sim.neural_frame(slot)
                        plan = demonstrate(key, frame, 0) if active else [Controls(1., boost=True)]*25
                        moves = [Controls(), Controls()]
                        for tick in range(75):
                            moves[slot] = plan[tick] if tick < len(plan) else Controls()
                            done = sim.step_neural(*moves)
                            after = sim.neural_frame(slot)
                            _, won = task.step(sim, frame, after, moves[slot], done)
                            if task.closed:
                                break
                            frame = after
                        self.assertEqual(won, active, (key, slot, seed))
                        if won and key == "fast_aerial":
                            self.assertIsNotNone(task.double)
                            self.assertIsNone(task.flip)
                            self.assertGreater(after.me.pos[2], 545)
                            self.assertGreater(after.velocity[1]*after.me.direction, 450)
                        elif won:
                            self.assertEqual(after.scores[slot], 1)
                            if key == "wall_shot":
                                self.assertTrue(task.wall and task.turned_in)
                                self.assertIsNotNone(task.jump)
                            else:
                                self.assertGreater(abs(task.roll), .55)
