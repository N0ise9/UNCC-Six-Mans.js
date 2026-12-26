"""The backboard instructor must follow a real rebound under the crossbar."""
from dataclasses import replace
from random import Random
from unittest import TestCase

import numpy as np

from academy_episode import _start, episodes_batch
from academy_execution import Execution
from arena import Controls
from neural_air import demonstration, reset
from neural_trials import ground_flight
from simulation import Simulation


class BoardTests(TestCase):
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
