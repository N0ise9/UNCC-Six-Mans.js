"""Verify physical identities, reset masks, NumPy parity and forecast fitting."""
from unittest import TestCase, skipUnless

import numpy as np
import torch

from league_branches import Branches
from league_design_cpu import ENTITIES
from league_design_sim import Step
from league_replay_features import encode
from league_world_cars import Cars, metrics, objective
from league_world_cars_cpu import SHAPES, origins, predict
from league_world_data import replay, sim
from match_policy import BASE_WIDTH
from tests.league.neural_league_world_data_test import recorded, rollout


def timeline(mode):
    frames, cars, batch = recorded(mode=mode)
    ids = np.arange(2*mode)
    cars[..., 0] = 300*ids-700
    cars[..., 1] = 700*ids-1600
    cars[..., 3] = 70*ids+50
    cars[..., 0] += frames[:, :1]*cars[..., 3]
    batch.x = encode(frames, "cpu").flatten(0, 1)
    return frames, cars, batch


def simulated():
    _, _, batch = timeline(2)
    rows = rollout(n=31, seats=16)
    for t, row in enumerate(rows):
        x = batch.x[8*t:8*t+4].repeat(4, 1)
        # The four arenas diverge after the start. Deliberately reverse the
        # arrival order without changing which physical seat is being tracked.
        if t:
            x[:, ENTITIES[3:5]] = x[:, ENTITIES[4:2:-1].copy()]
            x[::4, 2] += torch.arange(4)*.1
        rows[t] = row._replace(x=x)
    return rows


class CarForecasts(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.random.default_generator.manual_seed(4322)

    def test_replays_preserve_slot_identity_on_both_teams_and_midpoints(self):
        for mode in (1, 2, 3):
            frames, cars, batch = timeline(mode)
            count = mode*2
            capture = {}
            result = replay(batch, frames, 0, capture=capture, limit=1024)
            labels = capture["cars"]
            starts, present = origins(result.x.numpy())
            self.assertEqual(tuple(labels.shape), (len(result.x), 5, 3, 3))
            np.testing.assert_equal(present.sum(1), count-1)
            for row in range(2*count):
                sign = 1 if row % count < mode else -1
                for slot, p in enumerate(starts[row]):
                    if not present[row, slot]:
                        self.assertTrue(labels[row, slot].isnan().all())
                        continue
                    car = np.argmin(np.abs(cars[0, :, 1]*sign-p[1]))
                    self.assertNotEqual(car, row % count)
                    self.assertEqual(slot < 2, car//mode == (row % count)//mode)
                    target = cars[np.array([12, 30, 60])+row//count, car, :3]*[sign, sign, 1]
                    np.testing.assert_allclose(p+labels[row, slot].numpy(), target, atol=.001)
            frames[20:, 4] += 1.
            replay(batch, frames, 0, capture=capture)
            self.assertTrue(capture["cars"][0, :, 1:].isnan().all())
            self.assertTrue(capture["cars"][0, 2, 0].isfinite().all())

    def test_ambiguous_duplicate_and_inactive_slots_are_never_guessed(self):
        frames, cars, batch = timeline(3)
        poses = batch.x[:, BASE_WIDTH+38:BASE_WIDTH+133].view(-1, 5, 19)
        poses[0, 0] = poses[0, 1]
        poses[0, 2, 17] = 1.
        poses[0, 3, 18] = 0.
        capture = {}
        replay(batch, frames, 0, capture=capture, limit=1024)
        self.assertTrue(capture["cars"][0, :4].isnan().all())
        self.assertTrue(capture["cars"][0, 4].isfinite().all())
        frames[:, 2] = np.arange(len(frames))
        replay(batch, frames, 0, capture=capture)
        self.assertEqual(capture["cars"].shape, (0, 5, 3, 3))

    def test_sim_preserves_native_actors_across_order_changes_and_resets(self):
        rows = simulated()
        branch = Branches(2, (3,), (10,), ("air",), (True,))
        rows[10].terminal[8] = True
        capture = {}
        result = sim(rows, 2, branch, capture=capture)
        self.assertEqual(len(result.x), 4)
        starts, present = origins(result.x.numpy())
        self.assertTrue((present.sum(1) == 3).all())
        # First blue player, in the orange actor's coordinates.
        slot = int(np.argmin(abs(starts[0, :, 1]-1600.)))
        np.testing.assert_allclose(capture["cars"][:, slot, 0],
                                   [[-20., 0., 205.*i] for i in range(4)], atol=.001)
        self.assertTrue(capture["cars"][2, :, 1:].isnan().all())
        self.assertTrue(capture["cars"][3, slot].isfinite().all())
        rows[0].active[0] = False
        result = sim(rows, 2, capture=capture)
        self.assertEqual(len(result.x), len(capture["cars"]))
        self.assertEqual(len(result.x), 12)
        sim(rows[:4], 2, capture=capture)
        self.assertEqual(capture["cars"].shape, (0, 5, 3, 3))

    def test_numpy_mirror_handles_unknown_inputs_and_uses_observed_velocity(self):
        frames, _, batch = timeline(3)
        rows = replay(batch, frames, 0)
        x, prefix = rows.x[:24], rows.actions[:24]
        hidden = torch.randn(len(x), 512)
        prefix[::2, :, :5] = torch.nan
        model = Cars()
        weights = model.state_dict()
        self.assertEqual({k: tuple(v.shape) for k, v in weights.items()}, SHAPES)
        expected = model(x, hidden, prefix)
        actual = predict(weights, x.numpy(), hidden.numpy(), prefix.numpy())
        for a, b in zip(actual, expected, strict=True):
            self.assertEqual(a.dtype, np.float32)
            np.testing.assert_allclose(a, b.detach().numpy(), atol=.001)
        # Positive uncertainty, and a physical baseline that uses no commands.
        self.assertTrue((expected[1] > 0.).all())
        speed = x[0, ENTITIES[1:, 26:29]]*2300.
        torch.testing.assert_close(expected[2][0, :, 1], speed)
        torch.testing.assert_close(expected[2][6, :, 1], speed*(31./30.))
        self.assertFalse(torch.equal(expected[0], model(x, hidden, torch.ones_like(prefix))[0]))

    def test_loss_learns_position_and_typical_error_without_missing_labels(self):
        labels = torch.full((2, 5, 3, 3), torch.nan)
        labels[0, 1, 0] = torch.tensor([30., 40., 0.])
        delta = torch.zeros_like(labels, requires_grad=True)
        error = torch.full_like(labels[..., 0], 32., requires_grad=True)
        base = torch.zeros_like(labels)
        output = delta, error, base
        self.assertEqual(metrics(output, labels).tolist(), [[1., 50., 32., 50.], [0.]*4, [0.]*4])
        loss = objective(output, labels)
        loss.backward()
        self.assertEqual(delta.grad.count_nonzero(), 2)
        self.assertEqual(error.grad.count_nonzero(), 1)
        self.assertLess(error.grad[0, 1, 0], 0.)
        self.assertTrue(torch.isfinite(delta.grad).all())
        self.assertEqual(objective(output, labels.fill_(torch.nan)).item(), 0.)

    def test_predictor_can_fit_a_repeatable_turn_and_reduce_estimated_error(self):
        frames, cars, batch = timeline(3)
        # Give each player a repeatable turn out of the observed straight path.
        cars[12:, :, 1] += 120.
        capture = {}
        sample = replay(batch, frames, 0, capture=capture, limit=1024)
        labels = capture["cars"][:6]
        x, commands = sample.x[:6], sample.actions[:6]
        hidden = torch.zeros(6, 512)
        model = Cars()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        original = metrics(model(x, hidden, commands), labels)
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(x, hidden, commands), labels)
            loss.backward()
            optimizer.step()
        after = metrics(model(x, hidden, commands), labels)
        self.assertLess(after[:, 1].sum(), .5*after[:, 3].sum())
        self.assertLess(after[:, 2].sum(), .5*original[:, 2].sum())

    @skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_gpu_labels_match_cpu(self):
        rows = simulated()
        gpu_rows = [Step(*(v.cuda() for v in row)) for row in rows]
        a, b = {}, {}
        sim(rows, 2, capture=a)
        sim(gpu_rows, 2, capture=b)
        torch.testing.assert_close(a["cars"], b["cars"].cpu(), equal_nan=True)
