"""Field observation, delayed supervision and driver parity checks."""
from dataclasses import replace
from math import pi
from unittest import TestCase

import numpy as np
import torch

from arena import Car
from neural_field import PAD_COUNT, TIMES, contact_targets
from neural_features import FIELD, INPUTS, POSITION, ROUTES, V7_WIDTH, WIDTH, observe
from neural_live import logits
from neural_model import Agent, NeuralTeam
from neural_ppo import objective
from tests.neural.neural_routes_test import approach
from simulation import Simulation


class FieldTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_nearest_and_along_route_do_not_overwrite_each_other(self):
        f = approach()
        frame = replace(f, pads=((0, -2340, False, 0.), *f.pads))
        row = observe(frame)
        self.assertEqual(row.shape, (WIDTH,))
        self.assertLess(row[POSITION][20], 0)
        self.assertGreater(row[ROUTES][0], 0)
        self.assertEqual(row[POSITION][25], 1)
        self.assertEqual(row[ROUTES][5], -1)
        self.assertFalse(observe(replace(frame, kickoff=True))[ROUTES].any())
        team = NeuralTeam(Agent().eval())
        rows, _ = team.prepare([frame], True)
        np.testing.assert_array_equal(rows[0], np.tile(row, 2))

    def test_all_pads_visible_in_both_colors_and_distant_cooldowns_matter(self):
        sim = Simulation(122, 3, reference=True)
        sim.reset("attack")
        f = sim.neural_frame(0)
        self.assertEqual(len(f.pads), PAD_COUNT)
        pads = observe(f)[FIELD][1:1+4*PAD_COUNT].reshape(-1, 4)
        self.assertEqual(np.count_nonzero(pads[:, 2]), PAD_COUNT)
        self.assertEqual(np.count_nonzero(pads[:, 2] > 0), 6)
        shuffled = replace(f, pads=f.pads[::-1])
        np.testing.assert_array_equal(observe(shuffled)[FIELD], observe(f)[FIELD])
        changed = replace(f, pads=tuple((x, y, big, 2.5) for x, y, big, _ in f.pads))
        np.testing.assert_array_equal(observe(changed)[FIELD][4:1+4*PAD_COUNT:4], .25)
        mirrored = replace(f, me=replace(f.me, team=1),
                           pads=tuple((-x, -y, big, cooldown) for x, y, big, cooldown in f.pads))
        np.testing.assert_array_equal(observe(mirrored)[FIELD][1:1+4*PAD_COUNT].reshape(-1, 4), pads)

    def test_flight_and_car_intercepts_mask_missing_players(self):
        f = approach()
        rival = Car(7, 1, (0, 3000, 17), (0, -900, 0), -pi/2, 40)
        frame = replace(f, others=(rival,), prediction=((.4, (450, 1200, 480)),))
        result = observe(frame)[FIELD]
        start = 1 + 4*PAD_COUNT
        self.assertAlmostEqual(result[start+1], 450/4096)
        start += len(TIMES)*7
        cars = result[start:start+48].reshape(6, 8)
        np.testing.assert_array_equal(cars[:, 0], [1, 0, 0, 1, 0, 0])
        gone = replace(frame, others=(replace(rival, demolished=True),))
        self.assertFalse(observe(gone)[FIELD][start+24:start+32].any())

    def test_contacts_stop_at_boundaries_and_rollout_tails(self):
        events = [[0, 0], [0, 3], [0, 0], [1, -1], [-1, 0], [0, 0], [2, 4], [0, 0]]
        expected = [[0, 3], [1, 3], [1, -1], [1, -1], [-1, 4], [2, 4], [2, 4], [-1, -1]]
        np.testing.assert_array_equal(contact_targets(events, 3).reshape(-1, 2), expected)
        self.assertEqual(contact_targets([[0]]*29 + [[2]])[0], 2)
        self.assertEqual(contact_targets([[0]]*30 + [[2]])[0], 0)

    def test_supervision_is_not_an_input_and_unknowns_do_not_train_prediction(self):
        model = Agent()
        x = torch.randn(6, INPUTS)
        y = torch.zeros(6, 8, dtype=torch.int64)
        weights = torch.tensor([.1, .1, .1, .1, .04])
        for labels in ([-1]*6, [0, 1, 2, 3, 4, -1]):
            model.zero_grad()
            loss, _ = objective(model, x, y, torch.zeros(6), torch.ones(6), torch.ones(6),
                                y, None, None, weights, contact_targets=torch.tensor(labels))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(bool(model.future.weight.grad[24:].abs().sum()), labels[0] == 0)
        with torch.no_grad():
            model.future.weight[24:].normal_(std=.1)
            model.actor.weight[:, 143:].normal_(std=.1)
            actual = model.action_logits(x)
            weights = {k: v.numpy() for k, v in model.state_dict().items()}
            live = torch.from_numpy(np.stack([logits(weights, r) for r in x.numpy()]))
            torch.testing.assert_close(actual, live)
            x[:, V7_WIDTH:WIDTH] = 0.
            self.assertFalse(torch.equal(actual, model.action_logits(x)))
