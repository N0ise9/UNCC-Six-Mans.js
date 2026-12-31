"""Physical verification of exported protected kickoffs without a trainer home."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Controls
from match_launch_library import MatchTeam, build
from match_live import SHAPES
from match_skills import _INDEX
from simulation import Simulation
from tests.match.test_match_kickoff import motor, record


SEEDS = (0, 1, 2, 5, 6)


def calibrated():
    # Use real Skills motors and local Academy trajectories instead of
    # relying on any user's checkpoints or a running LAN game.
    rows = motor().rows
    kickoff = rows[_INDEX["kickoff"]]
    for lane, seed in enumerate(SEEDS):
        source = record(seed).rows[_INDEX["kickoff"]]
        for name in ("opening.counts", "opening.poses", "opening.responses"):
            kickoff[name][lane] = source[name][0]
    seats = [motor() for _ in SEEDS]
    for seat in seats:
        seat.rows = rows
    return patch("match_skills.Skills", side_effect=seats)


class LaunchLibrary(TestCase):
    def test_real_motors_produce_replayable_sequences_for_every_spawn_and_color(self):
        reference = tuple(np.zeros(shape, np.float32) for shape in SHAPES)
        with calibrated():
            launches = build(Path(), reference)
        self.assertEqual(launches.shape, (5, 48, 8))
        self.assertEqual(launches.dtype, np.float32)
        self.assertTrue(np.all(np.abs(launches[:, :, :5]) <= 1.))
        self.assertTrue(np.isin(launches[:, :, 5:], (0., 1.)).all())
        spawns = (-2048, -256, 0, 256, 2048)
        for side in (0, 1):
            seen = set()
            for seed in SEEDS:
                with self.subTest(side=side, seed=seed):
                    sim = Simulation(seed, 1)
                    sim.reset("kickoff")
                    car = sim.frame(side).me
                    x = round(car.pos[0]*car.direction)
                    seen.add(x)
                    run = launches[spawns.index(x)]
                    for tick, row in enumerate(run[:45]):
                        action = Controls(*map(float, row[:5]), *map(bool, row[5:]))
                        pair = (Controls(), action) if side else (action, Controls())
                        sim.step_neural(*pair, refine=lambda step, frames: pair)
                        if sim.frame(side).touched:
                            break
                    self.assertEqual(set(sim.opening_hits), {side})
                    self.assertGreater(sim.frame(side).velocity[1]*car.direction, 1700.)
                    self.assertFalse(run[tick+1:].any())
            self.assertEqual(seen, set(spawns))

    def test_rejects_an_idle_or_malformed_motor(self):
        for action in (Controls(), Controls(steer=float("nan")), Controls(pitch=1.1)):
            with self.subTest(action=action), patch.object(MatchTeam, "__call__", return_value=[action]):
                with self.assertRaises(ValueError):
                    build(Path(), ())
