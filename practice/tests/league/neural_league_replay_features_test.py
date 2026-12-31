import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import gpu_observations as field
import league_replay_features as replay
from league_precision import device_midpoint
from league_senses import DeviceSenses
from neural_features import _controls


def game(size=3, n=25):
    rng = np.random.default_rng(173)
    rows = np.zeros((n, 16+42*size), np.float32)
    rows[:, 0] = np.arange(n)/30
    rows[:, 1] = size
    rows[:, 2] = np.arange(n) >= n//2
    rows[:, 3] = 300-rows[:, 0]
    rows[:3, 6] = 1.
    rows[:, 9] = 93.
    rows[:, 10:13] = rng.uniform(-200, 200, (n, 3))
    raw = rows[:, 16:].reshape(n, 2*size, 21)
    raw[..., :2] = rng.uniform(-1000., 1000., (n, 2*size, 2))
    raw[..., 2] = 17
    raw[..., 3:5] = rng.uniform(-1000., 1000., (n, 2*size, 2))
    raw[..., 9] = 1.
    raw[..., 13] = np.linspace(60., 15., n)[:, None]
    raw[..., 14:16] = rng.uniform(-1., 1., (n, 2*size, 2))
    raw[..., 16:19] = rng.integers(0, 2, (n, 2*size, 3))
    return rows, raw


def serial(rows, size):
    reset, main = replay._timing(rows)
    reset = torch.from_numpy(reset)
    rows = torch.from_numpy(rows)
    d, _, layout, *_ = field._constants(rows.device, 2*size)
    cars, ball, prev, touched, pads, _ = replay._physics(rows, reset, d, layout)
    h = field.History(cars[:1])
    senses = DeviceSenses(cars[:1])
    result = []
    for i in range(len(rows)):
        s = slice(i, i+1)
        if reset[i]:
            h.reset(reset[s])
            senses.reset(reset[s])
            opening = field.spawn_role(cars[s])
        if i in main:
            x = field.observe(cars[s], ball[s], pads[s], prev[s], scores=rows[s, 4:6],
                              remaining=rows[s, 3], touched=touched[s], kickoff=rows[s, 6],
                              opening=opening, history=h)
            # The serial live encoder knows the previous car's complete
            # action. These recordings have no measured aerial controls.
            x[..., field.BASE_WIDTH+field.V3_WIDTH+10] = 0.
            senses.write(x, cars[s], ball[s])
            result.append(x)
        else:
            f = SimpleNamespace(cars=cars[s], ball=ball[s], touched=touched[s])
            result.append(device_midpoint(x, f, prev[s], d))
    return torch.cat(result)


class ReplayFeaturesTest(unittest.TestCase):
    def test_reuse_uploaded_rows_and_reject_incompatible_buffers(self):
        rows, _ = game(3)
        data = torch.from_numpy(rows.copy())
        expected = replay.encode(rows, "cpu")
        torch.testing.assert_close(replay.encode(rows, "cpu", rows=data), expected)
        for invalid in (data.double(), data[:-1], data[:, :-1]):
            with self.assertRaises(ValueError):
                replay.encode(rows, "cpu", rows=invalid)

    def test_unsupported_graph_or_low_memory_keeps_eager_encoder(self):
        class Cars:
            shape = (300, 4)
            device = torch.device("cuda:0")

            def __len__(self):
                return self.shape[0]

        with (
            patch.object(replay, "_GRAPHS", {}),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.cuda, "mem_get_info") as info,
            patch.object(replay, "_ObservationGraph", side_effect=RuntimeError("unsupported")) as build,
        ):
            info.return_value = (2 * 2**30, 16 * 2**30)
            self.assertIsNone(replay._renderer(Cars(), None, None))
            build.assert_not_called()
            info.return_value = (8 * 2**30, 16 * 2**30)
            self.assertIsNone(replay._renderer(Cars(), None, None))
            self.assertIsNone(replay._renderer(Cars(), None, None))
            build.assert_called_once()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_graph_reuses_buffers_without_crossing_games_chunks_or_segments(self):
        if torch.cuda.mem_get_info()[0] < 3 * 2**30:
            self.skipTest("Insufficient spare GPU memory for graph capture")
        with patch.object(replay, "_GRAPHS", {}), patch.object(replay, "_GRAPH_CHUNK", 128):
            for size in (1, 2, 3):
                for n in (769, 579):
                    with self.subTest(size=size, n=n):
                        rows, raw = game(size, n)
                        raw[1::5, :, 14:] = np.nan
                        uploaded = torch.from_numpy(rows).to("cuda")
                        with patch.object(replay, "_renderer", return_value=None):
                            direct = replay.encode(rows, "cuda", rows=uploaded)
                        actual = replay.encode(rows, "cuda", rows=uploaded)
                        torch.testing.assert_close(actual, direct, atol=2e-5, rtol=2e-5)
                        self.assertIsNotNone(replay._GRAPHS[(actual.device, 2*size)])
                        # Current labels and later states must never change any
                        # earlier input, even when the graph reuses storage.
                        raw[343, :, 14:] = np.nan
                        raw[344:, :, :6] *= -1
                        again = replay.encode(rows, "cuda")
                        torch.testing.assert_close(again[:344], actual[:344], atol=2e-5, rtol=2e-5)
            self.assertEqual(len(replay._GRAPHS), 3)

    def test_parallel_matches_live_encoder_across_chunks_and_restarts(self):
        for size in (1, 2, 3):
            with self.subTest(size=size), patch.object(replay, "_CHUNK", 4):
                rows, _ = game(size, 39)
                x = replay.encode(rows, "cpu")
                self.assertEqual(x.shape, (39, 2*size, field.INPUTS))
                self.assertEqual(x.dtype, torch.float32)
                torch.testing.assert_close(x, serial(rows, size), atol=2e-5, rtol=2e-5)

    def test_no_access_to_current_controls_or_future_states(self):
        rows, raw = game()
        baseline = replay.encode(rows, "cpu")
        for i in (6, 7, 12):
            old = rows.copy()
            raw[i, :, 14:] = np.nan
            rows[i+1:, 7:] *= -1
            torch.testing.assert_close(replay.encode(rows, "cpu")[:i+1], baseline[:i+1])
            torch.testing.assert_close(replay.encode(rows[:i+1], "cpu"), baseline[:i+1])
            rows[:] = old

    def test_last_command_and_segment_boundaries(self):
        rows, raw = game(1)
        raw[..., 16:19] = np.nan
        raw[0, 0, 14:19] = [-.5, .9, 0, 1, 1]
        rows[6:, 0] += 1.
        x = replay.encode(rows, "cpu")
        self.assertTrue(x.isfinite().all())
        torch.testing.assert_close(x[1, 0, -17:-9], torch.tensor([-.5, .9, 0, 0, 0, 0, 1, 1]))
        for i in (0, 6, 12):
            self.assertFalse(x[i, :, -17:-9].any())
            self.assertFalse(x[i, :, 193].any())
            self.assertFalse(x[i, :, 113:119].any())
        torch.testing.assert_close(x[12:], replay.encode(rows[12:], "cpu"))
        self.assertEqual(x[:6, 0, 193].tolist(), [0, 1, 0, 1, 0, 1])

    def test_control_masks_follow_observed_axes_independently_of_buttons(self):
        rows, raw = game(1)
        raw[..., 14:] = np.nan
        raw[1, 0, 14:19] = (0., np.nan, 0., 1., np.nan)
        raw[1, 1, 14:19] = (np.nan, -1., np.nan, 0., 1.)
        raw[2:4, 0, 20] = (0., 1.)  # rising dodge implies only a jump
        start = field.BASE_WIDTH+field.V3_WIDTH
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            x = replay.encode(rows, device).cpu()
            recent = x[..., start:start+12]
            expected = x.new_tensor([_controls(dict(throttle=0., jump=False, boost=True)),
                                     _controls(dict(steer=-1., boost=False, handbrake=True))])
            torch.testing.assert_close(recent[2, :, :11], expected)
            torch.testing.assert_close(recent[3], recent[2])  # midpoint holds tactical history
            torch.testing.assert_close(recent[2, :, 11], torch.tensor([-2/15, 0.]))
            torch.testing.assert_close(recent[4, 0, :11], x.new_tensor(_controls(dict(jump=True))))
            self.assertFalse(recent[[0, 1, 6, 12]].any())
            self.assertFalse(x[2, :, -15:-12].any())

    def test_orientation_boost_pickup_and_spent_flip(self):
        rows, raw = game(1)
        raw[:, 0, :2] = field.PADS[-1]
        raw[:, 0, 6:10] = [0, 0, 1, 1]
        raw[1:, 0, 13] = 100.
        raw[2:5, 0, 2] = 250.
        raw[:, 0, 16] = 0.
        raw[2:4, 0, 20] = 1.
        d, _, layout, *_ = field._constants(torch.device("cpu"), 2)
        reset, _ = replay._timing(rows)
        cars, _, prev, _, pads, _ = replay._physics(torch.from_numpy(rows), torch.from_numpy(reset), d, layout)
        self.assertEqual(cars[1, 0, 9:12].tolist(), [0., 1., 0.])
        self.assertEqual(cars[:6, 0, 17].tolist(), [1., 1., 1., 0., 0., 1.])
        self.assertEqual(prev[:6, 0, 5].tolist(), [0., 0., 0., 1., 0., 0.])
        self.assertEqual(pads[0, -1], 0)
        self.assertEqual(pads[1, -1], 10.)
        self.assertLess(pads[2, -1], 10.)
        self.assertEqual(pads[12, -1], 0.)

    def test_empty_single_and_invalid(self):
        rows, raw = game(2)
        self.assertEqual(replay.encode(rows[:0], "cpu").shape, (0, 4, field.INPUTS))
        self.assertTrue(replay.encode(rows[:1], "cpu").isfinite().all())
        raw[2, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            replay.encode(rows, "cpu")
        with self.assertRaises(ValueError):
            replay.encode(rows[:, :-1], "cpu")


if __name__ == "__main__":
    unittest.main()
