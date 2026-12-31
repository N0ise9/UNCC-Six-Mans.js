"""Physical mirrors must agree with the league's actual feature encoder."""
from collections import Counter
from math import pi
from types import SimpleNamespace
from unittest import TestCase

import torch

from arena import Car, Controls, Frame
from gpu_observations import History, PADS, observe
from league_precision import device_midpoint
from league_senses import DeviceSenses
from league_symmetry import reflect, symmetry_loss
from match_context import Context
from match_forecast import forecast
from match_free_play import _observation
from match_freedom import INPUTS, OUTPUTS
from match_policy import BASE_WIDTH, WIDTH, goal_lane
from match_rotation import Rotation
from tests.gpu.neural_gpu_observations_test import car_state


def scenes(size, n=12):
    """Asymmetric cars, angle rates and cooldowns in both world views."""
    rng = torch.Generator().manual_seed(62+size)

    def rand(*dims):
        return torch.rand(n, *dims, generator=rng)

    c = 2*size
    cars = torch.zeros(n, c, 19)
    cars[..., :2] = (rand(c, 2)-.5)*7000
    cars[..., 2] = 17.
    cars[::3, 0, 2] = 510.
    cars[..., 3:9] = (rand(c, 6)-.5)*torch.tensor([2800., 2800., 600., 5., 5., 5.])
    orientation = torch.linalg.qr(rand(c, 3, 3)-.5)[0]
    cars[..., 9:12], cars[..., 12:15] = orientation[..., 0], orientation[..., 2]
    cars[..., 15] = rand(c)*80
    cars[..., 16:18] = 1.
    cars[::3, 0, 16] = 0.
    cars[::4, -1, 18] = 1.
    previous = torch.cat((2*rand(c, 5)-1., (rand(c, 3) > .7).float()), -1)
    pads = rand(34).square()*3
    pads[::2] = 0.
    ball = (rand(9)-.5)*torch.tensor([5400, 7000, 0, 1900, 3400, 1500, 4, 4, 4])
    ball[:, 2] = rand(1)[:, 0]*550 + 93
    sides = torch.tensor([1.]*size+[-1.]*size)[None]
    mirrors = [PADS.index((-x, y)) for x, y in PADS]

    def pair(row, invert):
        flipped = row.clone()
        flipped[..., invert] *= -1
        return torch.cat((row, flipped))

    cars = pair(cars, [0, 3, 7, 8, 9, 12])
    previous = pair(previous, [1, 3, 4])
    ball = pair(ball, [0, 3, 7, 8])
    pads = torch.cat((pads, pads[:, mirrors]))
    history = History(cars)
    senses = DeviceSenses(cars)
    touched = (rand(c) > .8).repeat(2, 1)
    f = SimpleNamespace(cars=cars, ball=ball, touched=touched)
    for step in range(9):
        x = observe(cars, ball, pads, previous, history=history, touched=touched)
        senses.write(x, cars, ball)
        cars[..., :3] += cars[..., 3:6]/30.
        ball[..., :3] += ball[..., 3:6]/30.
        ball[..., 3:] *= .99
        if step in (0, 8):
            yield x.chunk(2)
            yield device_midpoint(x, f, previous, sides).chunk(2)
        cars[..., :3] += cars[..., 3:6]/30.
        ball[..., :3] += ball[..., 3:6]/30.


class LeagueSymmetry(TestCase):
    def test_feature_permutation_matches_real_reflected_physics(self):
        for size in (1, 2, 3):
            for original, flipped in scenes(size):
                torch.testing.assert_close(reflect(original), flipped, atol=2e-5, rtol=1e-5)

    def test_involution_and_bounds(self):
        x = torch.arange(INPUTS, dtype=torch.float32)[None]
        torch.testing.assert_close(reflect(reflect(x)), x)
        with self.assertRaises(ValueError):
            reflect(x[:, :-1])

    def test_unavailable_large_pad_cannot_outbid_small_pickup_on_either_side(self):
        positions = [(2600, 1300), (1450, -3450), (-1600, -4900),
                     (800, 3700), (-900, 2450), (2000, 1900)]
        pads = tuple((x, y, i >= 28, 9. if i >= 28 else 0.) for i, (x, y) in enumerate(PADS))
        rows = []
        for d in (1, -1):
            team = [Car(i, i//3, (x*d, y, 17), (0, -500 if i == 0 else 0, 0),
                        -pi/2 if i == 0 else pi/2, 1.) for i, (x, y) in enumerate(positions)]
            f = Frame(0., team[0], tuple(team[1:]), (d*3100., -4200., 93.), (0., 0., 0.),
                      flip_available=True, pads=pads, remaining=300., spin=(0., 0., 0.))
            first = forecast(f)
            roles, _ = Rotation().observe(first, goal_lane(first, 1), Counter())
            cpu = _observation(f, Context(), roles[0], None, None, None, Controls(), None)
            self.assertEqual(cpu[WIDTH-7], -1.)  # Small pad on the selected route.
            row = observe(torch.tensor([[car_state(c) for c in team]]),
                          torch.tensor([[*f.ball, *f.velocity, *f.spin]]),
                          torch.tensor([[p[3] for p in pads]]), torch.zeros(1, 6, 8))[0, 0]
            torch.testing.assert_close(row[WIDTH-12:WIDTH], torch.from_numpy(cpu[WIDTH-12:WIDTH]))
            rows.append(row)
        torch.testing.assert_close(reflect(rows[0]), rows[1])

    def test_agreement_and_bias_correction_without_critic_or_noise_labels(self):
        model = torch.nn.Linear(INPUTS, OUTPUTS)
        x = torch.zeros(8, INPUTS)
        x[:, 11] = 1.
        x[:, 15] = torch.linspace(-1., 1., len(x))
        with torch.no_grad():
            model.weight.zero_()
            model.bias.zero_()
            model.weight[1, 15] = .7
            model.weight[0, 11] = .3
            model.weight[5:10, 15] = 1.
            model.weight[-1, 15] = 1.
        self.assertAlmostEqual(symmetry_loss(model, x).item(), 0., places=12)
        with torch.no_grad():
            model.bias[1] = .2
            model.weight[10, 15] = 1.
        loss = symmetry_loss(model, x)
        self.assertGreater(loss.item(), 0.)
        torch.testing.assert_close(loss, symmetry_loss(model, reflect(x)))
        loss.backward()
        self.assertGreater(model.bias.grad[1], 0.)
        self.assertGreater(model.weight.grad[10, 15], 0.)
        self.assertFalse(model.weight.grad[5:10].any())
        self.assertFalse(model.weight.grad[-1].any())

    def test_no_loss_for_kickoffs_demolitions_or_empty_batches(self):
        model = torch.nn.Linear(INPUTS, OUTPUTS)
        x = torch.zeros(8, INPUTS)
        x[:4, 13] = 1.
        x[4:, BASE_WIDTH+36] = 1.
        for rows in (x, x[:0]):
            loss = symmetry_loss(model, rows)
            self.assertEqual(loss.item(), 0.)
            loss.backward()
            self.assertFalse(model.bias.grad.any())
