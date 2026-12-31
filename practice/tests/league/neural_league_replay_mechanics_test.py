"""Replay timing tests. No game files or running trainer required."""
from unittest import TestCase, skipUnless

import torch

from league_replay_mechanics import align


def sample(n=12, size=1):
    rows = torch.zeros(n, 16+42*size)
    rows[:, 0] = torch.arange(n)/30
    rows[:, 1:3] = size
    rows[:, 9] = 93.
    cars = rows[:, 16:].view(n, size*2, 21)
    cars[..., 1] = torch.arange(size*2)*650+700
    cars[..., 2] = 17.
    cars[..., 9] = 1.
    cars[3:6, 0, 16] = 1.
    cars[3:, 0, 2] = 26.
    cars[3:, 0, 5] = 300.
    cars[6:, 0, 2] = 70.
    cars[8:, 0, 20] = 1.
    cars[8:, 0, 3] = 650.
    return rows, cars


def targets(cars):
    out = cars.new_full((*cars.shape[:2], 8), torch.nan)
    out[..., :2] = cars[..., 14:16]
    out[..., 5:] = cars[..., 16:19]
    flags = cars[..., 19:21]
    rise = ((flags[1:] == 1) & (flags[:-1] == 0)).any(-1)
    out[1:, :, 5].masked_fill_(rise, 1.)
    return out


class MechanicsTests(TestCase):
    def test_shift_confirmed_launch_and_dodge_once_without_changing_inputs(self):
        rows, cars = sample()
        cars[3:, 1, 16] = 1.  # other seat's early flag, identical body packets
        y = targets(cars)
        old = rows.clone()
        aligned = align(rows, cars, y)
        self.assertEqual(aligned[:, 0, 5].tolist(), [0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0])
        self.assertTrue(torch.equal(rows, old))
        expected = targets(cars)
        torch.testing.assert_close(y, expected, equal_nan=True)
        expected[:, 0, 5] = aligned[:, 0, 5]
        torch.testing.assert_close(aligned, expected, equal_nan=True)

    def test_double_jump_needs_a_clean_release(self):
        rows, cars = sample()
        cars[8:, 0, 19:21] = torch.tensor([1., 0.])
        cars[8:, 0, 3] = 0.
        cars[8:, 0, 5] += 255.
        self.assertEqual(align(rows, cars, targets(cars))[7:10, 0, 5].tolist(), [1, 0, 0])
        cars[6, 0, 16] = 1.
        self.assertEqual(align(rows, cars, targets(cars))[7:10, 0, 5].tolist(), [0, 1, 0])

    def test_do_not_lengthen_a_hold_at_a_cut_or_missing_release(self):
        for column, value in ((2, 2), (16+16, torch.nan), (16+20, 1)):
            rows, cars = sample()
            rows[6, column] = value
            y = targets(cars)
            torch.testing.assert_close(align(rows, cars, y)[:7], y[:7], equal_nan=True)

    def test_no_resets_missing_controls_contact_or_repeat_shift(self):
        for column, value in ((2, 2), (4, 1), (6, 1), (0, .5), (0, 2/30), (16+5, 0),
                              (16+16, torch.nan), (8, 700), (37+1, 755)):
            with self.subTest(column=column):
                rows, cars = sample()
                rows[3, column] = value
                y = targets(cars)
                torch.testing.assert_close(align(rows, cars, y)[:6], y[:6], equal_nan=True)
        rows, cars = sample()
        cars[2, 0, 16] = torch.nan
        cars[7, 0, 16] = torch.nan
        y = targets(cars)
        torch.testing.assert_close(align(rows, cars, y), y, equal_nan=True)

    def test_preserve_early_edge_and_conflicting_or_weak_dodge(self):
        for col, value in ((3, 200), (19, 1), (20, torch.nan), (2, 20)):
            rows, cars = sample()
            cars[3, 0, :13] = cars[2, 0, :13]
            cars[8:, 0, col] = value
            y = targets(cars)
            torch.testing.assert_close(align(rows, cars, y), y, equal_nan=True)

    def test_padding_and_short_tails(self):
        for size in (1, 2, 3):
            rows, cars = sample(size=size)
            for n in (0, 1, 2, 3, 4, 6, 9, 12):
                y = targets(cars)[:n]
                expected = align(rows[:n], cars[:n], y)
                if n:
                    padded = torch.cat((rows[:n], rows[n-1:n].expand(40, -1)))
                    raw = padded[:, 16:].view(len(padded), size*2, 21)
                    actual = align(padded, raw, targets(raw))
                    torch.testing.assert_close(actual[:n], expected, equal_nan=True)

    @skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_graph_reuses_fresh_labels_and_ignores_duplicate_timestamps(self):
        rows, cars = sample(256, size=3)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            data, y = rows.cuda(), targets(cars).cuda()
            raw = data[:, 16:].view(len(data), 6, 21)
            align(data, raw, y)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = align(data, raw, y)
            for n in (12, 3, 8, 9, 6):
                padded = torch.cat((rows[:n], rows[n-1:n].expand(len(rows)-n, -1)))
                data.copy_(padded)
                y.copy_(targets(padded[:, 16:].view(len(rows), 6, 21)))
                graph.replay()
                expected = align(rows[:n], cars[:n], targets(cars[:n]))
                torch.testing.assert_close(result[:n].cpu(), expected, equal_nan=True)
