"""The backboard instructor must follow a real rebound under the crossbar."""
from dataclasses import replace
from random import Random
from unittest import TestCase

import numpy as np

from academy_ball import Outcome
from academy_episode import _start, episodes_batch
from academy_execution import Execution
from arena import Controls
from neural_air import demonstration, reset
from neural_trials import ground_flight
from simulation import Simulation


class BoardTests(TestCase):
    def test_pursuit_can_fail_before_the_last_setup_touch(self):
        for setup, skill in ((2, "triple_touch"), (3, "quad_touch")):
            sim, drill, _ = _start(skill, 1, 5, .5)
            task, frame = drill.task, sim.frame(0)
            task.approach.aligned, task.closed = True, True
            for count, boost, expected in ((1, 2.5, (1, 0, 1)), (setup, 3., (2, 1, 2))):
                with self.subTest(skill=skill, count=count):
                    task.count, task.follow = count, boost
                    evidence = Execution(skill)
                    evidence.observe(sim, drill, None, None, [frame], [frame], Controls(), False)
                    for label, state in zip(("Make exactly", "Read a clean", "Spend at least"),
                                            expected, strict=True):
                        self.assertEqual(next(v[0] for k, v in evidence.rows.items() if k.startswith(label)), state)

    def test_rebound_contact_speed_and_unopposed_flight_are_separate_checks(self):
        # These balls all score within the 6 s replay preview. A late shot,
        # a slow finish and a non-airborne contact are different misses.
        for setup, skill in enumerate(("double_touch", "triple_touch", "quad_touch"), 1):
            sim, drill, _ = _start(skill, 1, 5, .5)
            task = drill.task
            task.count, task.follow, task.rebound = setup, 5., True
            task.approach.aligned = True
            drill.inputs = drill.required_inputs
            for y, speed, grounded, expected in (
                    (4800., 500., False, (2, 2, 2)),
                    (4800., 499., False, (2, 1, 2)),
                    (3300., 750., False, (2, 2, 1)),
                    (4800., 500., True, (1, 0, 0))):
                with self.subTest(skill=skill, y=y, speed=speed, grounded=grounded):
                    initial = sim.frame(0)
                    car = replace(initial.me, pos=(0., y-110., 370.), vel=(0., 1000., 0.), grounded=False)
                    before = replace(initial, me=car, ball=(0., y+100., 410.), velocity=(0., -700., 0.))
                    after = replace(before, me=replace(car, grounded=grounded), ball=(0., y, 400.),
                                    velocity=(0., speed, 0.), time=1/15, touched=True)
                    task.separated, task.closed = True, False
                    evidence = Execution(skill)
                    evidence.observe(sim, drill, None, None, [initial], [before], Controls(), False)
                    _, success = task.step(sim, before, after, Controls(), False)
                    self.assertEqual(success, expected == (2, 2, 2))
                    outcome = Outcome(skill)
                    outcome.observe(before, after, 1, success, None, None, terminal_hit=True)
                    self.assertTrue(outcome.flight.direct)
                    evidence.observe(sim, drill, None, None, [before], [after], Controls(), success)
                    outcome.explain(evidence, success)
                    for label, state in zip(("Finish the rebound", "Send the rebound", "Score directly"),
                                            expected, strict=True):
                        value = next(v[0] for k, v in evidence.rows.items() if k.startswith(label))
                        self.assertEqual(value, state, label)

    def test_unaligned_read_reports_the_bounce_separately_without_credit(self):
        args = [("backboard", 1, 5, .99)]

        def coast(states, indices):
            return np.tile([1, 1, 1, 1, 1, 0, 0, 0], (len(indices), 1))

        ordinary = episodes_batch(args, coast)[0]
        measured = episodes_batch(args, coast, diagnose=True)[0]
        self.assertFalse(measured["success"])
        for field in ("success", "error", "progress", "states", "actions"):
            np.testing.assert_array_equal(measured[field], ordinary[field])
        marks = measured["checks"]
        self.assertEqual(next(v[0] for k, v in marks.items() if "backboard reversal" in k), 2)
        status, reason = next(v for k, v in marks.items() if "intercept line" in k)
        self.assertEqual(status, 1)
        self.assertIn("rebounded cleanly", reason)
        self.assertEqual(next(v[0] for k, v in marks.items() if "Finish the rebound" in k), 0)

    def test_car_deflections_cannot_earn_a_backboard_reversal(self):
        sim, drill, _ = _start("backboard", 1, 5, .99)
        before = replace(sim.frame(0), time=0., ball=(0., 4960., 900.), velocity=(0., 1800., 0.))
        after = replace(before, time=1/15, ball=(0., 4990., 900.), velocity=(0., -1100., 0.))
        for slot in (0, 1):
            frames = [after, sim.frame(1)]
            frames[slot] = replace(frames[slot], touched=True)
            evidence = Execution("backboard")
            evidence.observe(sim, drill, None, None, [before], frames, Controls(), False)
            self.assertEqual(next(v[0] for k, v in evidence.rows.items() if "backboard reversal" in k), 1)
            self.assertEqual(next(v[0] for k, v in evidence.rows.items() if "intercept line" in k), 0)

    def test_read_returns_from_both_boards_and_finish_directly(self):
        sim = Simulation(985, 1)
        for slot in (0, 1):
            for difficulty in (0., 1.):
                finishes = 0
                for seed in range(8):
                    sim.fresh_cars()
                    rng = Random(seed)
                    drill = reset(sim, 1, slot, "backboard", rng, difficulty)
                    before = sim.neural_frame(slot)
                    for command in demonstration("backboard", before, rng):
                        commands = [Controls(), Controls()]
                        commands[slot] = command
                        done = sim.step_neural(*commands)
                        after = sim.neural_frame(slot)
                        _, won = drill.step(sim, before, after, command, done)
                        if won:
                            self.assertTrue(drill.rebound and after.touched)
                            self.assertGreaterEqual(drill.follow, 3.)
                            flight = ground_flight(after, record=True)
                            self.assertTrue(flight.direct, flight.reason)
                            self.assertGreater(flight.path[-1][1]*after.me.direction, 5210.)
                            finishes += 1
                        if done or drill.closed:
                            break
                        before = after
                    if difficulty == 0 and seed == 0:
                        self.assertTrue(won, "The old seed-zero read hit the crossbar")
                self.assertGreaterEqual(finishes, 6, (slot, difficulty))
