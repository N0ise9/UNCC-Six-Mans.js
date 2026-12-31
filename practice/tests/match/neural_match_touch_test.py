"""Upgrade and training isolation for the contact ranking layer."""
from unittest import TestCase

import numpy as np
import torch

from match_choices import choices
from match_learn import export, frozen, network, restore, update
from match_policy import choose
from match_touch import WIDTH
from tests.match.neural_match_training_test import frame


class FirstTouch(TestCase):
    def test_preserves_motion_checkpoint_and_optimizer(self):
        old = network()
        del old.touch
        opt = torch.optim.AdamW(old.parameters())
        obs, _, _ = choices(frame())
        x = torch.from_numpy(obs.state)
        old(x).sum().backward()
        opt.step()
        saved = dict(format=7, model=frozen(old), optimizer=opt.state_dict())
        m = network()
        fresh = torch.optim.AdamW(m.parameters())
        restore(m, fresh, saved)
        self.assertEqual(len(export(saved["model"])), 13)
        self.assertEqual(len(export(frozen(m))), 14)
        self.assertTrue(torch.equal(old(x), m(x)))
        self.assertTrue(torch.equal(opt.state[old[0].weight]["exp_avg"], fresh.state[m[0].weight]["exp_avg"]))
        self.assertNotIn(m.touch.weight, fresh.state)
        self.assertEqual(m.touch.weight.count_nonzero().item(), 0)
        self.assertEqual(len(saved["optimizer"]["param_groups"][0]["params"]), 13)

    def test_only_labeled_contacts_update_ranking_layer(self):
        m = network()
        opt = torch.optim.AdamW(m.parameters())
        obs, _, _ = choices(frame())
        def batch():
            return [[[obs.state, obs.bias, *choose(export(frozen(m)), obs), .22, 5]]]
        self.assertEqual(update(m, opt, batch(), [])["contactExamples"], 0)
        self.assertNotIn(m.touch.weight, opt.state)
        a, b = np.eye(WIDTH, dtype=np.float32)[:2]
        result = update(m, opt, batch(), [], contacts=[(a, 1.), (b, 0.)])
        self.assertEqual(result["contactExamples"], 2)
        self.assertGreater(m.touch.weight[0, 0], 0)
        self.assertLess(m.touch.weight[0, 1], 0)
        self.assertEqual(m.touch.weight.count_nonzero().item(), 2)
