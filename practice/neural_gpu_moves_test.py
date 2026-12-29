"""CPU reference parity for the frozen selector inside GPU matches."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from arena import Car, Frame
from gpu_actor import Actor
from gpu_match import COMPETITIVE, Matches, Sparring, competitive_stats, lineup
from gpu_moves import Library, approach, restore
from match_free_play import _values
from match_freedom import Direct, INPUTS
from match_moves import Sequence, SPAWNS, STATE, STEPS, Strategy
from match_retention import LENGTH, _approach


def scene(size=2):
    return SimpleNamespace(n=4, c=2*size, device="cpu",
                           cars=torch.zeros(4, 2*size, 19), ball=torch.zeros(4, 9),
                           scores=torch.zeros(4, 2), touched=torch.zeros(4, 2*size),
                           pads=torch.zeros(4, 34))


def fixture():
    launches = torch.zeros(len(SPAWNS), STEPS, 8)
    launches[:, :8, 0] = 1.
    launches[:, :8, 1] = torch.linspace(-.8, .8, len(SPAWNS))[:, None]
    launches[:, 1:3, 5] = launches[:, 4, 5] = 1
    launches[:, :7, 6] = 1.
    starts = torch.zeros(1, STATE)
    starts[0, 6] = starts[0, 11] = starts[0, 12] = 1.
    starts[0, 15] = .35
    actions = torch.zeros(1, LENGTH, 8)
    actions[0, :, 0] = .8
    actions[0, :, 1] = torch.arange(LENGTH) / LENGTH
    actions[0, 2, 5] = 1.
    weights = [p.detach().clone() for p in Strategy("cpu").model.parameters()]
    weights[-1][:5] = torch.tensor([-.6, .3, .8, .15, -.5])
    return [launches, starts, actions, *weights]


class Movement(unittest.TestCase):
    def test_league_balances_colors_and_excludes_both_opponents_from_learning(self):
        for size in (1, 2, 3):
            fixed, external = lineup(128, 2*size, "league", 777)
            self.assertFalse((fixed & external).any())
            for other in (external, fixed):
                self.assertTrue((other.sum(0) == 16).all())
                self.assertEqual(int((other.sum(1) == size).sum()), 32)
            self.assertEqual(int((~(fixed | external)).sum()), 192*size)
            self.assertEqual(int((~(fixed | external).any(1)).sum()), 64)
            self.assertTrue(lineup(4, 2*size, "nexto", 0)[1].sum(1).eq(size).all())
        with self.assertRaises(ValueError):
            lineup(1, 6, "league", 0)

    def test_opponent_history_clears_only_on_its_field_and_overrides_launch(self):
        f = scene(1)
        spar = Sparring.__new__(Sparring)
        spar.seats = torch.tensor([0, 3, 4, 7])
        spar.fields = spar.seats // f.c
        spar.previous = torch.zeros(4, 8)
        spar.view = lambda *args: args[-1]
        spar.rival = SimpleNamespace(pick=lambda previous: 1. - previous)
        controls = torch.zeros(4, 2, 8)
        controls[..., 0] = -.4
        spar.drive(f, controls)
        self.assertTrue(controls.view(-1, 8)[spar.seats].eq(1).all())
        self.assertTrue(controls.view(-1, 8)[[1, 2, 5, 6], 0].eq(-.4).all())
        spar.reset(torch.tensor([True, False, False, True]))
        self.assertEqual(spar.previous.sum(1).tolist(), [0, 8, 8, 0])

    def test_competitive_stats_count_only_learners_first_contact_and_actual_results(self):
        versus = torch.tensor([[True, False], [False, True], [False, False]])
        done = torch.tensor([True, False, True])
        contacts = torch.tensor([[True, False], [True, True], [False, True]])
        winner = torch.tensor([[-1, 1], [0, 0], [-1, 1]])
        delta = torch.tensor([[0, 1], [0, 0], [0, 1]])
        counts = dict(zip(COMPETITIVE, competitive_stats(
            versus, done, winner, delta, contacts, torch.ones(3, dtype=torch.bool)), strict=True))
        self.assertEqual({k:int(v) for k,v in counts.items()},
                         dict(Games=1, Wins=0, Losses=1, GoalsFor=0, GoalsAgainst=1,
                              TouchesFor=2, TouchesAgainst=1, FirstContactFor=1,
                              FirstContactAgainst=0, SameInterval=1))

    def test_all_approach_features_match_reference(self):
        rows = torch.randn((24, STATE), generator=torch.Generator().manual_seed(553))*.2
        for seat in (58, 71, 84):
            rows[:, seat] = 1.
            rows[:, seat+11] = 0.
            rows[:, seat+1:seat+4] *= .35
        rows[0, 6:8] = 0
        rows[1, 0:2] = torch.tensor([-1., 1.])
        expected = np.array([_approach(row.numpy()) for row in rows])
        np.testing.assert_allclose(approach(rows).numpy(), expected, atol=1e-5)

    def test_kickoff_commands_including_double_jumps_match_cpu(self):
        tensors = fixture()
        f = scene(1)
        policy = Actor(0, "cpu", None)
        driver = Direct(policy.driver.export().weights, restore(tensors))
        for line in SPAWNS:
            cpu, gpu = Sequence(), Library(tensors, f)
            x = torch.zeros(f.n, f.c, INPUTS)
            x[..., 0] = line / 4100.
            x[..., 13] = 1.
            x[:, 1, 26] = .5
            car = Car(0, 0, (line, -3800., 17.), (0., 0., 0.), 1.57, 33.)
            frame = Frame(0., car, (), (0., 0., 93.), (0., 0., 0.), (0, 0), False, True)
            raw = policy.actions(x)
            for i in range(10):
                action, _, move = cpu.choose(driver, x[0, 0].numpy(), frame, 0, None)
                actual, taken = gpu.select(x, raw, f.cars[..., 18])
                self.assertEqual(bool(taken[0, 0]), move is not None and move.taken)
                self.assertFalse(taken[:, 1].any())
                np.testing.assert_allclose(actual[0, 0], _values(action), atol=1e-6)
            gpu.reset(torch.tensor([True, False, False, False]))
            _, taken = gpu.select(x, raw, f.cars[..., 18])
            self.assertEqual(taken[:, 0].tolist(), [True, False, False, False])

    def test_retained_move_interrupts_after_contact_or_demolition(self):
        f = scene(1)
        tensors = fixture()
        library = Library(tensors, f)
        x = torch.zeros(f.n, f.c, INPUTS)
        x[..., :STATE] = tensors[1]
        raw = torch.zeros(f.n, f.c, 8)
        _, taken = library.select(x, raw, f.cars[..., 18])
        self.assertTrue(taken.all())
        x[0, :, 14] = 1.
        f.cars[1, :, 18] = 1.
        x[2, :, 26] = .5
        _, taken = library.select(x, raw, f.cars[..., 18])
        self.assertEqual(taken[:, 0].tolist(), [False, False, False, True])

    def test_mixed_lineups_mask_fixed_cars_and_count_learning_teams(self):
        f = scene(2)
        f.cars[..., 9] = f.cars[..., 14] = f.cars[..., 16] = 1.
        f.ball[:, 2] = 93.
        actor = Actor(1, "cpu", None)
        actor.anchor(actor.model.state_dict())
        games = Matches(f, actor, 0, rival="mixed")
        self.assertEqual(games.learners.numel(), 12)
        self.assertEqual(games.fixed.sum(0).tolist(), [1, 1, 1, 1])
        self.assertFalse(games.training_rows(games.fixed).any())
        self.assertEqual(games.against.tolist(), [[False, True], [False, False],
                                                 [True, False], [False, False]])


if __name__ == "__main__":
    unittest.main()
