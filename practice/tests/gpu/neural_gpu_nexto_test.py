"""Check CUDA observations against the exact local CPU sparring path."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch

from gpu_nexto import Views
from gpu_observations import PADS
from neural_sparring import NextoTeam, available
from policy import HOME
from simulation import Simulation, rs

NEXTO = HOME / "sparring" / "nexto"


def _batch(size):
    """Encode the same aerials, demos, pad patterns and action histories both ways."""
    cars, balls, pads, actions = [], [], [], []
    expected = []
    for field in range(3):
        sim = Simulation(232 + field, size, reference=True)
        sim.reset(("kickoff", "midfield", "defend")[field])
        if field:
            for i, car in enumerate(sim._cars):
                s = car.get_state()
                s.rot_mat = rs.Angle(yaw=i * .91 - field, pitch=.21 * i, roll=field + .5 * i).as_rot_mat()
                s.ang_vel = rs.Vec(i + .5, field - 1.5, 2. - i)
                s.is_on_ground = False
                s.has_flipped = (i + field) % 2 == 1
                s.is_demoed = i == 1 and field == 2
                car.set_state(s)
            b = sim._arena.ball.get_state()
            b.ang_vel = rs.Vec(-2., .4, field)
            sim._arena.ball.set_state(b)
            sim._observe()
        frame = sim.neural_frame(0)
        timers = [float(j % 4 + 1) if (field + j) % 3 == 0 else 0. for j in range(34)]
        frame = replace(frame, pads=tuple((x, y, j >= 28, timers[j]) for j, (x, y) in enumerate(PADS)))
        pads.append(timers)
        balls.append([*frame.ball, *frame.velocity, *frame.spin])
        roster = []
        for side in (0, 1):
            slots = list(range(side, 2 * size, 2))
            team = NextoTeam(NEXTO, sim, slots)
            for i, slot in enumerate(slots):
                team.previous[i] = team.lookup[(len(actions) * 7 + 4) % len(team.lookup)]
                actions.append(team.previous[i].tolist())
                s = sim._cars[slot].get_state()
                roster.append([
                    *s.pos.as_tuple(), *s.vel.as_tuple(), *s.ang_vel.as_tuple(),
                    *s.rot_mat.forward.as_tuple(), *s.rot_mat.up.as_tuple(),
                    s.boost, s.is_on_ground, s.has_flip_or_jump(), s.is_demoed,
                ])
            expected.append(team._inputs(frame))
        cars.append(roster)
    # Interleave both teams and fields, with nontrivial teammate ordering.
    seats = torch.randperm(6 * size, generator=torch.Generator().manual_seed(84))
    inputs = [torch.tensor(x, dtype=torch.float32) for x in (cars, balls, pads, actions)]
    inputs[-1] = inputs[-1][seats]
    return inputs, seats, [torch.cat(columns)[seats] for columns in zip(*expected)]


@unittest.skipUnless(available(NEXTO), "Verified local Nexto files required")
class NextoObservations(unittest.TestCase):
    def test_full_cpu_builder_for_every_color_and_slot(self):
        for size in (1, 2, 3):
            with self.subTest(size=size):
                inputs, seats, expected = _batch(size)
                view = Views(SimpleNamespace(n=3, c=2 * size, device="cpu"), seats)
                for actual, target in zip(view(*inputs), expected, strict=True):
                    self.assertTrue(actual.is_contiguous())
                    torch.testing.assert_close(actual, target, atol=3e-6, rtol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
    def test_capture_and_replay_read_new_device_state_for_select_seats(self):
        inputs, seats, expected = _batch(3)
        selected = seats[::2]
        inputs[-1] = inputs[-1][::2]
        with torch.cuda.stream(torch.cuda.Stream()):
            view = Views(SimpleNamespace(n=3, c=6, device="cuda"), selected)
            static = [torch.zeros_like(x, device="cuda") for x in inputs]
            view(*static)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                results = view(*static)
            for target, source in zip(static, inputs, strict=True):
                target.copy_(source)
            graph.replay()
            for actual, target in zip(results, expected, strict=True):
                torch.testing.assert_close(actual.cpu(), target[::2], atol=3e-6, rtol=1e-6)
            static[-1].zero_()
            graph.replay()
            self.assertFalse(results[0][..., 24:].any())
