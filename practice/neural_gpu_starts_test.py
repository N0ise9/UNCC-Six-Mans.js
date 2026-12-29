"""Verify the competitive Academy batch import independently of the optimizer."""
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from contested_starts import AREAS, reset
from gpu_fields import Fields, LIBRARY
from gpu_starts import load, prepare
from simulation import Simulation


class Starts(TestCase):
    def test_native_order_matches_rocketsim_for_every_seat_and_mode(self):
        for size in (1, 2, 3):
            for area in AREAS:
                if size == 1 and area == "passing":
                    continue
                seed = (1 << 176) + AREAS.index(area)
                states = prepare(size, area, 7, [seed, seed], [0, 1])
                for side in (0, 1):
                    with self.subTest(area=area, size=size, side=side):
                        sim = Simulation(seed, size)
                        reset(sim, area, side, 7)
                        f = sim.neural_frame(0)
                        expected = [*f.ball, *f.velocity, *f.spin]
                        for team in (0, 1):
                            for index in range(team, size*2, 2):
                                car = sim._cars[index].get_state()
                                rot = car.rot_mat
                                expected.extend((*car.pos.as_tuple(), *car.vel.as_tuple(),
                                                 *car.ang_vel.as_tuple(), *rot.forward.as_tuple(),
                                                 *rot.right.as_tuple(), *rot.up.as_tuple(), car.boost))
                        torch.testing.assert_close(states[side], torch.tensor(expected))

    def test_incomplete_or_invalid_starts_are_rejected(self):
        for args in ((1, "passing", 2, [1], [0]), (2, "dribble", 0, [0], [1]),
                     (3, "aerial", 2, [1, 2], [1]), (3, "kickoff", 7, [True], [0]),
                     (2, "challenge", 4, [], []), (2, "boost", 7, [1], [2]),
                     (2, "driving", 6, [1], [1])):
            with self.assertRaises(ValueError):
                prepare(*args)


@skipUnless(LIBRARY.is_file() and torch.cuda.is_available(), "Requires the optional CUDA simulator")
class DeviceStarts(TestCase):
    def test_device_import_matches_reference_dynamics_and_reports_contact_ticks(self):
        with torch.cuda.stream(torch.cuda.Stream()), Fields(8, 3, 382) as fields:
            if not hasattr(fields.dll, "norm_load_device"):
                self.skipTest("Rebuild optional GPU bridge")
            controls = fields.cars.new_zeros((8, 6, 8))
            controls[..., 0] = controls[..., 6] = 1.
            offsets = set()
            for area in ("kickoff", "defense", "aerial"):
                rows = prepare(3, area, 7, range(8), [0, 1]*4)
                fields.load(rows, 1)
                initial = fields._buffer.clone()
                for _ in range(45):
                    fields.step(controls)
                end = fields._buffer.clone()
                fields.load_device(rows.to(fields.device), 1)
                self.assertFalse(fields.touch_tick.any())
                torch.testing.assert_close(initial, fields._buffer, atol=0., rtol=0.)
                ticks, hits = [], []
                for _ in range(45):
                    fields.step(controls)
                    ticks.append(fields.touch_tick.clone())
                    hits.append(fields.touched.clone())
                torch.testing.assert_close(end, fields._buffer, atol=0., rtol=0.)
                ticks, hits = torch.stack(ticks), torch.stack(hits)
                self.assertTrue(torch.equal(ticks > 0., hits > 0.))
                offsets.update(ticks.unique().tolist())
            self.assertTrue(offsets.issubset(range(9)))
            self.assertGreater(len(offsets), 2)

    def test_device_scenarios_use_both_colors_and_never_construct_a_cpu_field(self):
        with torch.cuda.stream(torch.cuda.Stream()), Fields(32, 3, 62) as fields:
            if not hasattr(fields.dll, "norm_load_device"):
                self.skipTest("Rebuild optional GPU bridge")
            seeds = [101+i//2 for i in range(32)]
            sides = [0, 1]*16
            with patch("gpu_starts._template", side_effect=AssertionError("CPU preparation")):
                for area in AREAS:
                    with self.subTest(area=area):
                        load(fields, area, 7, seeds, sides)
                        self.assertFalse(fields.touch_tick.any())
                        cars = fields.cars.cpu()
                        ball = fields.ball.cpu()
                        self.assertTrue(torch.isfinite(fields._buffer).all())
                        self.assertFalse(fields.scores.any() or fields.pads.any())
                        self.assertTrue(cars[..., 16:18].all())
                        self.assertTrue(((cars[..., 15] >= 0.) & (cars[..., 15] <= 100.)).all())
                        self.assertTrue((torch.pdist(cars[0, :, :2]) > 400.).all())
                        for k in (0, 3, 9):
                            # The same seed for Orange reverses both teams and
                            # all horizontal vectors, including the heading.
                            torch.testing.assert_close(cars[::2, :, k:k+2],
                                                       -cars[1::2, :, k:k+2].roll(3, 1),
                                                       atol=.001, rtol=0.)
                        torch.testing.assert_close(ball[::2, :2], -ball[1::2, :2])
                        torch.testing.assert_close(ball[::2, 3:5], -ball[1::2, 3:5])
                        if area == "kickoff":
                            self.assertGreater(len(cars[:, 0, 0].round().unique()), 3)
                            self.assertFalse(ball[:, 3:].any())
                        else:
                            self.assertEqual(len(ball[::2, :2].unique(dim=0)), 16)
                            if area == "boost":
                                self.assertTrue((cars[::2, 0, 15] < 10.).all())
                            if area == "aerial":
                                self.assertTrue((ball[:, 2] > 300.).all())
                            if area == "passing":
                                self.assertTrue((cars[::2, 1, 0]*ball[::2, 0] < 0.).all())
                            if area == "defense":
                                self.assertTrue((ball[::2, 4] < 0.).all())
                        # The exact same batch after a fresh reset remains reproducible.
                        load(fields, area, 7, seeds, sides)
                        torch.testing.assert_close(cars, fields.cars.cpu(), atol=0., rtol=0.)
                        torch.testing.assert_close(ball, fields.ball.cpu(), atol=0., rtol=0.)

    def test_imported_states_match_all_physical_views(self):
        with torch.cuda.stream(torch.cuda.Stream()), Fields(4, 3, 991) as fields:
            for area in AREAS:
                with self.subTest(area=area):
                    seeds = [(1 << 176) + i for i in range(fields.n)]
                    rows = prepare(3, area, 7, seeds, [0, 1]*2)
                    fields.load(rows, seeds[0])
                    cars = rows[:, 9:].reshape(4, 6, 19)
                    torch.testing.assert_close(fields.ball.cpu(), rows[:, :9], atol=.001, rtol=0)
                    torch.testing.assert_close(fields.cars[..., :12].cpu(), cars[..., :12],
                                               atol=.001, rtol=0)
                    torch.testing.assert_close(fields.cars[..., 12:16].cpu(), cars[..., 15:19])
                    self.assertTrue(fields.cars[..., 16:18].all())
                    self.assertFalse(fields.cars[..., 18].any())
                    for view in (fields.scores, fields.pads, fields.touched, fields.pedal):
                        self.assertFalse(view.any())

    def test_full_reset_clears_contacts_pads_scores_and_graph_history(self):
        with torch.cuda.stream(torch.cuda.Stream()), Fields(4, 3, 555) as fields:
            args = fields, "kickoff", 7, range(4), [0, 1]*2
            controls = fields.ball.new_zeros((4, 6, 8))
            fields.step(controls)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=fields.stream):
                fields.step(controls)
            load(*args)
            initial = fields._buffer.clone()
            graph.replay()
            idle = fields._buffer.clone()
            # A kickoff stays centered until the first real touch.
            self.assertTrue(fields.ball[:, 3:].eq(0).all())
            controls[..., 0] = controls[..., 6] = 1.
            for _ in range(48):
                graph.replay()
                if fields.touched.any():
                    break
            self.assertTrue(fields.touched.any() and fields.pedal.any() and fields.pads.any())
            load(fields, "defense", 7, range(4), [0, 1]*2)
            self.assertFalse(fields.touched.any() or fields.pedal.any() or fields.pads.any())
            controls.zero_()
            for _ in range(46):
                graph.replay()
            self.assertEqual(fields.scores.tolist(), [[0., 1.], [1., 0.]]*2)
            controls[..., 5] = 1.
            graph.replay()
            load(*args)
            torch.testing.assert_close(initial, fields._buffer, atol=0., rtol=0.)
            controls.zero_()
            graph.replay()
            torch.testing.assert_close(idle, fields._buffer, atol=0., rtol=0.)

    def test_bad_import_rejected_before_simulator_changes(self):
        with torch.cuda.stream(torch.cuda.Stream()), Fields(2, 1, 724) as f:
            initial = f._buffer.clone()
            with self.assertRaises(ValueError):
                load(f, "kickoff", 7, [1], [0])
            for invalid in (torch.zeros(2, 9), torch.full((2, 47), float("nan")),
                            torch.ones(2, 47, device=f.device)):
                with self.assertRaises(ValueError):
                    f.load(invalid, 0)
            torch.testing.assert_close(f._buffer, initial)
