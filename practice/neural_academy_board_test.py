"""The backboard instructor must follow a real rebound under the crossbar."""
from random import Random
from unittest import TestCase

from arena import Controls
from neural_air import demonstration, reset
from neural_trials import ground_flight
from simulation import Simulation


class BoardTests(TestCase):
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
