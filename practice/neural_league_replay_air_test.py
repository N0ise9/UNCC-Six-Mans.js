"""Check airborne estimates against independent controls, never replay self-labels."""
from unittest import TestCase, skipUnless

import numpy as np
import torch

from gpu_fields import Fields, LIBRARY, _load
from league_replay_air import infer


def _coast():
    # Two free-flight cars, one distinct update spanning eight physics ticks.
    rows = np.zeros((3, 58), dtype=np.float32)
    rows[:, 0] = np.arange(3)/30
    rows[:, 1:3] = 1
    rows[:, 9] = 92.
    raw = rows[:, 16:].reshape(3, 2, 21)
    raw[:, :, 1] = [-1000., 1000.]
    raw[:, :, 2] = 800.
    raw[:, :, 3] = 900.
    raw[:, :, 9] = 1.
    raw[-1, :, 0] = 60.
    raw[-1, :, 2] -= 650*36/120**2
    raw[-1, :, 5] = -650/15
    return rows


class AirLabelTests(TestCase):
    def test_only_one_estimate_per_unique_packet(self):
        labels = infer(_coast(), "cpu")
        self.assertEqual(labels.shape, (3, 2, 3))
        self.assertTrue((labels[0] == 0).all())
        self.assertTrue(labels[1:].isnan().all())

    def test_no_bridge_or_credit_for_contacts_teleports_and_dodges(self):
        for index, column, value in [(2, 2, 2), (2, 4, 1), (2, 0, .2), (1, 6, 1),
                                     (2, 16, 2300.), (1, 36, 1), (1, 35, 1),
                                     (1, 26, 5.), (2, 25, .8)]:
            rows = _coast()
            rows[index, column] = value
            if column == 6:
                rows[2, 6] = 1
            self.assertTrue(infer(rows, "cpu")[:, 0].isnan().all(), (index, column))
        for wall, value in [(16, 3900.), (17, -4800.), (18, 100.)]:
            rows = _coast()
            rows[:, wall] = value
            self.assertTrue(infer(rows, "cpu")[:, 0].isnan().all())
        for index in [1, 2]:
            rows = _coast()
            rows[index, 7:10] = rows[index, 16:19]
            self.assertTrue(infer(rows, "cpu")[:, 0].isnan().all())
            rows = _coast()
            rows[index, 37:40] = rows[index, 16:19]
            self.assertTrue(infer(rows, "cpu").isnan().all())

    def test_empty_and_singleton_never_label(self):
        for n in (0, 1):
            labels = infer(_coast()[:n], "cpu")
            self.assertEqual(labels.shape, (n, 2, 3))
            self.assertTrue(labels.isnan().all())
        with self.assertRaises(ValueError):
            infer(np.zeros((3, 59)), "cpu")


def _cases(seed, ticks, n=256):
    with torch.cuda.stream(torch.cuda.Stream()), Fields(n, 1, seed) as sim:
        rng = torch.Generator(device=sim.device).manual_seed(seed)

        def uniform(dim):
            return torch.rand((n, 2, dim), generator=rng, device=sim.device)*2-1

        starts = sim.cars.new_zeros((n, 47))
        starts[:, 2] = 100.
        car = starts[:, 9:].view(n, 2, 19)
        car[:, 0, :3] = car.new_tensor([500., -900., 980.])
        car[:, 1, :3] = car.new_tensor([-700., 1400., 700.])
        car[..., 3:6] = uniform(3)*750
        car[..., 6:9] = uniform(3)*2.6
        q = uniform(4)
        q[..., 3] = q[..., 3].abs()+.6
        x, y, z, w = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
        car[..., 9:12] = torch.stack((1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)), -1)
        car[..., 12:15] = torch.stack((2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)), -1)
        car[..., 15:18] = torch.stack((2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)), -1)
        car[..., 18] = 60.
        sim.load_device(starts, seed)
        controls = starts.new_zeros(n, 2, 8)
        controls[..., :5] = uniform(5)
        controls[..., 6] = (uniform(1) > 0).squeeze(-1)
        rows = starts.new_zeros(n, 2, 58)
        rows[:, :, 0] = torch.arange(2, device=sim.device)*ticks/120
        rows[:, :, 1] = 1
        rows[:, :, 2] = torch.arange(n, device=sim.device)[:, None]

        def read(i):
            rows[:, i, 7:16] = sim.ball
            raw = rows[:, i, 16:].view(n, 2, 21)
            raw[..., :6] = sim.cars[..., :6]
            raw[..., 10:13] = sim.cars[..., 6:9]
            raw[..., 13] = sim.cars[..., 15]
            f = sim.cars[..., 9:12]
            u = sim.cars[..., 12:15]
            r = torch.cross(u, f, dim=-1)
            xx, yx, zx = f.unbind(-1)
            xy, yy, zy = r.unbind(-1)
            xz, yz, zz = u.unbind(-1)
            w = ((1+xx+yy+zz).sqrt())*.5
            raw[..., 6:9] = torch.stack((zy-yz, xz-zx, yx-xy), -1)/(4*w[..., None])
            raw[..., 9] = w
            if i:
                raw[..., 6:10].neg_()  # Same physical pose, opposite quaternion sign.

        # load_device initializes wheel contacts as grounded. Clear this
        # transient before measuring a known airborne control interval.
        sim.step(torch.zeros_like(controls))
        read(0)
        if ticks >= 8:
            sim.step(controls)
        if ticks != 8:
            sim.half_step(controls, False)
        read(1)
        if ticks != 8:
            sim.half_step(controls, True)
        return rows.view(-1, 58).cpu().numpy(), controls[..., 2:5].cpu()


@skipUnless(LIBRARY.is_file() and torch.cuda.is_available() and hasattr(_load(), "norm_half_step"),
            "Requires the split-step CUDA simulator")
class AirControlValidationTests(TestCase):
    def test_arbitrary_attitudes_and_analog_commands(self):
        for ticks in (4, 8, 12):
            rows, truth = _cases(4520+ticks, ticks)
            estimate = infer(rows, "cuda").cpu()
            self.assertTrue(estimate[1::2].isnan().all())
            estimate = estimate[::2]
            self.assertGreater(estimate.isfinite().float().mean().item(), .8)
            errors = (estimate-truth).abs().reshape(-1, 3)
            self.assertTrue((errors.nanmean(dim=0) < .025).all())
            self.assertTrue((torch.nanquantile(errors, .95, dim=0) < .06).all())
