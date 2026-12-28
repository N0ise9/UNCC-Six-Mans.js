"""Regression checks for the post-Academy selector and its observation stream."""
from collections import Counter
from dataclasses import replace
from math import dist
import unittest

import numpy as np
import torch

from match_context import Context, INTERCEPTS, measure
from match_learn import export, frozen, network, restore, update
from match_policy import BASE_WIDTH, HIDDEN, N, choose, predict, read
from neural_features import PLAY, PLAYERS, V2_WIDTH, V4_WIDTH, V5_WIDTH
from neural_intercept import intercepts
from simulation import Simulation


def scene():
    sim = Simulation(67289, 3)
    sim.reset("midfield")
    return sim.neural_frame(0)


class Awareness(unittest.TestCase):
    def test_every_pad_and_every_car(self):
        f = scene()
        original = read(f).state
        self.assertEqual(len(f.pads), 34)
        self.assertEqual(len(f.others), 5)
        self.assertEqual(original.shape, (805,))
        for i, pad in enumerate(f.pads):
            pads = list(f.pads)
            pads[i] = (*pad[:3], 3.)
            self.assertFalse(np.array_equal(original, read(replace(f, pads=tuple(pads))).state))
        for i, car in enumerate(f.others):
            for changes in (dict(roll=1.), dict(pitch=.2), dict(angular=(0., 1., 2.))):
                others = list(f.others)
                others[i] = replace(car, **changes)
                self.assertFalse(np.array_equal(original, read(replace(f, others=tuple(others))).state))
        spin = read(replace(f, spin=(3., 1., -3.))).state
        np.testing.assert_array_equal(original[:BASE_WIDTH], spin[:BASE_WIDTH])
        self.assertFalse(np.array_equal(original, spin))

    def test_history_is_causal_and_objective_free(self):
        f = scene()
        history, sparse = Context(), Context()
        for i in range(226):
            frame = replace(f, time=i/15)
            row = history.observe(frame)
            if i < 225:
                sparse.prime(frame)
        np.testing.assert_array_equal(row, sparse.observe(frame))
        self.assertTrue(row[PLAY][::12].all())
        self.assertTrue(row[PLAYERS][::8].all())
        state = read(frame, context=row).state
        self.assertFalse(np.array_equal(state, read(frame).state))
        row[V4_WIDTH:V5_WIDTH] = 1
        np.testing.assert_array_equal(state, read(frame, context=row).state)
        # A goal clears ball exchanges, preserving individual tendencies.
        history.new_play()
        start = history.observe(f)
        self.assertFalse(start[PLAY].any())
        self.assertTrue(start[PLAYERS][::8].all())
        self.assertFalse(Context().observe(f)[PLAYERS].any())
        totals = Counter()
        measure(totals, row, 38.)
        self.assertEqual(totals["historySeconds"], 15.)
        self.assertEqual([totals[k] for k in ("projected", "playerHistory", "allPads")], [1, 1, 1])

    def test_eta_sort_reorders_all_per_car_blocks_together(self):
        f = scene()
        allies = [c for c in f.others if c.team == f.me.team]
        rivals = [c for c in f.others if c.team != f.me.team]
        row = Context().observe(f)
        hits = intercepts(f)
        nearest = lambda c: dist(c.pos, f.me.pos)
        first = lambda c: (hits[c.id].time, dist(c.pos, f.ball), c.id)
        raw_order = sorted(allies, key=nearest)+sorted(rivals, key=nearest)
        for i, c in enumerate(raw_order):
            row[PLAYERS.start+i*8] = c.id
            row[V4_WIDTH-5+i] = c.id
        untouched = row.copy()
        state = read(f, context=row).state[BASE_WIDTH:]
        self.assertEqual(len(state), len(row)-32)
        order = sorted(allies, key=first)+sorted(rivals, key=first)
        self.assertNotEqual(order, raw_order)
        for i, c in enumerate(order):
            self.assertEqual(state[V4_WIDTH-5+i], c.id)
            self.assertEqual(state[PLAYERS.start-32+i*8], c.id)
            self.assertAlmostEqual(state[38+i*19+15], c.boost/100, places=5)
            self.assertAlmostEqual(state[V2_WIDTH+i*4+2], hits[c.id].time/3, places=5)
            self.assertAlmostEqual(state[INTERCEPTS-32+(i+1)*8+1], hits[c.id].time/3, places=5)
        np.testing.assert_array_equal(untouched, row)
        self.assertTrue(np.isfinite(state).all())

    def test_legacy_restore_keeps_decisions_and_adam_moments(self):
        torch.manual_seed(78)
        old = torch.nn.Sequential(torch.nn.Linear(BASE_WIDTH, HIDDEN), torch.nn.Tanh(),
                                  torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.Tanh(),
                                  torch.nn.Linear(HIDDEN, N+1))
        opt = torch.optim.AdamW(old.parameters(), lr=.00045)
        old(torch.ones((2, BASE_WIDTH))).mean().backward()
        opt.step()
        saved = dict(format=1, model=frozen(old), optimizer=opt.state_dict())
        new = network()
        upgraded = torch.optim.AdamW(new.parameters())
        restore(new, upgraded, saved)
        self.assertTrue(torch.equal(opt.state[old[0].weight]["exp_avg"],
                                    upgraded.state[new[0].weight]["exp_avg"]))
        self.assertNotIn(new.field.weight, upgraded.state)
        before, after = export(saved["model"]), export(frozen(new))
        self.assertEqual((len(before), len(after)), (6, 13))
        f = scene()
        obs = read(f)
        self.assertEqual(choose(before, obs), choose(after, obs))
        changed = read(replace(f, spin=(2., 1., -2.)))
        np.testing.assert_array_equal(predict(after, obs)[0], predict(after, changed)[0])
        rng = np.random.default_rng(42)
        rows = [[o.state, o.bias, *choose(after, o, rng), r, 5] for o, r in
                ((obs, -1.), (changed, .8), (obs, .12))]
        update(new, upgraded, [rows], [], epochs=1)
        self.assertEqual(upgraded.state[new[0].weight]["step"].item(), 2)
        self.assertEqual(upgraded.state[new.field.weight]["step"].item(), 1)
        trained = export(frozen(new))
        logits, value = predict(trained, changed)
        self.assertFalse(np.array_equal(logits, predict(trained, obs)[0]))
        expected = new(torch.from_numpy(changed.state)).detach().numpy()
        np.testing.assert_allclose(logits, expected[:N]+changed.bias, rtol=1e-5, atol=1e-5)
        self.assertAlmostEqual(value, expected[N], places=5)
        self.assertEqual(choose(before, obs), choose(export(saved["model"]), obs))


if __name__ == "__main__":
    unittest.main()
