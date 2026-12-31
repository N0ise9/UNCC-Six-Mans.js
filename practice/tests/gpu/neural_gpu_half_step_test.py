"""Four-tick precision controls preserve the eight-tick physics contract."""
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from gpu_fields import Fields, LIBRARY, _load
from gpu_starts import prepare


@skipUnless(LIBRARY.is_file() and torch.cuda.is_available() and hasattr(_load(), "norm_half_step"),
            "Requires the split-step CUDA simulator")
class HalfStepTests(TestCase):
    def test_captured_pairs_match_full_steps_and_retain_contact_timing(self):
        with torch.cuda.stream(torch.cuda.Stream()), Fields(8, 3, 382) as full, Fields(8, 3, 382) as pair:
            controls = pair.cars.new_zeros((8, 6, 8))
            midpoint = torch.zeros_like(pair.touch_tick)
            def run():
                pair.half_step(controls, False)
                midpoint.copy_(pair.touch_tick)
                pair.half_step(controls, True)
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=pair.stream):
                run()
            contacts = set()
            for area in ("kickoff", "defense", "aerial"):
                starts = prepare(3, area, 7, range(8), [0, 1]*4).to(pair.device)
                full.load_device(starts, 1)
                pair.load_device(starts, 1)
                controls[..., 0] = controls[..., 6] = 1.
                for i in range(55):
                    if i == 45:
                        # Carry the fractional brake remainder across the midpoint.
                        controls[..., 0] = -.307
                        controls[..., 6] = 0.
                    full.step(controls)
                    graph.replay()
                    self.assertTrue(torch.equal(pair._buffer, full._buffer))
                    self.assertTrue(torch.equal(pair.touch_tick, full.touch_tick))
                    self.assertTrue(torch.equal(midpoint, full.touch_tick.masked_fill(full.touch_tick > 4, 0.)))
                    contacts.update(full.touch_tick.unique().tolist())
            self.assertTrue(contacts.intersection({1, 2, 3, 4}))
            self.assertTrue(contacts.intersection({5, 6, 7, 8}))

    def test_second_command_uses_measured_midpoint_and_can_change_trajectory(self):
        with torch.cuda.stream(torch.cuda.Stream()), Fields(4, 1, 22) as pair, Fields(4, 1, 22) as full:
            controls = pair.cars.new_zeros((4, 2, 8))
            controls[..., 0] = 1.
            initial = pair.cars.clone()
            full.step(controls)
            pair.half_step(controls, second=False)
            self.assertFalse(torch.equal(initial, pair.cars))
            self.assertFalse(torch.equal(full.cars, pair.cars))
            self.assertTrue((pair.pedal == 1).all())
            controls[..., 5] = pair.cars[..., 16]
            pair.half_step(controls, second=True)
            self.assertTrue((pair.cars[..., 5] > full.cars[..., 5]+250.).all())
            self.assertTrue((pair.cars[..., 2] > full.cars[..., 2]+5.).all())
            # The wheels can still be in suspension range four ticks into a jump.
            pair.step(controls)
            self.assertFalse(pair.cars[..., 16].any())

    def test_pair_order_and_input_errors_do_not_advance_the_clock(self):
        with torch.cuda.stream(torch.cuda.Stream()), Fields(1, 1, 27) as fields:
            controls = fields.cars.new_zeros((1, 2, 8))
            with self.assertRaises(ValueError):
                fields.half_step(controls, True)
            fields.half_step(controls, False)
            before = fields._buffer.clone()
            with self.assertRaises(ValueError):
                fields.half_step(controls, False)
            with self.assertRaises(ValueError):
                fields.half_step(controls[:, :, :7], True)
            with self.assertRaises(RuntimeError):
                fields.step(controls)
            with self.assertRaises(RuntimeError):
                fields.reset(None, None)
            self.assertTrue(torch.equal(fields._buffer, before))
            fields.half_step(controls, True)
            fields.step(controls)

    @skipUnless(LIBRARY.with_name("norm_gpu.dll").is_file(), "No older CUDA simulator installed")
    def test_original_library_still_supplies_ordinary_rollouts(self):
        with torch.cuda.stream(torch.cuda.Stream()), Fields(2, 2, 64) as pair:
            with patch("gpu_fields.LIBRARY", LIBRARY.with_name("norm_gpu.dll")), Fields(2, 2, 64) as old:
                controls = pair.cars.new_zeros((2, 4, 8))
                controls[..., 0] = controls[..., 6] = 1.
                if not hasattr(old.dll, "norm_half_step"):
                    with self.assertRaisesRegex(RuntimeError, "Rebuild"):
                        old.half_step(controls, False)
                for _ in range(48):
                    old.step(controls)
                    pair.half_step(controls, False)
                    pair.half_step(controls, True)
                    self.assertTrue(torch.equal(old._buffer, pair._buffer))
                    if old.touch_tick is not None:
                        self.assertTrue(torch.equal(old.touch_tick, pair.touch_tick))
