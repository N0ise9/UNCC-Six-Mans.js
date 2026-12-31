"""Coverage and alignment of actor, replay and counterfactual supervision."""
from random import getstate
from unittest import TestCase

import torch

from league_execution import lineups
from league_large_lessons import LargeStudent
from league_planner import _origin_weights, _quality_loss
from league_world import FULL, Samples, World, _stage
from league_world_data import _origins, sim
from tests.league.neural_league_world_cars_test import simulated
from tests.league.neural_league_world_data_test import rollout
from tests.league.neural_league_world_test import examples


def tagged(first, count):
    marker = torch.arange(first, first+count).float()
    batch = Samples(*(marker[:, None]+i for i in range(5)))
    return batch, marker[:, None]+5


class Coverage(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.random.default_generator.manual_seed(4127)

    def test_real_regulation_sizes_are_balanced_over_both_cadences(self):
        state = getstate(), torch.get_rng_state()
        rows = rollout(n=96, seats=576)
        for size in (1, 2, 3):
            competitive = lineups(576//(2*size), size, "cpu")[1].flatten()
            seen = 0
            for phase in range(0, 48, 3):
                ticks, seats = _origins(66, 576, 1024, "cpu", phase=phase)
                self.assertEqual(len(seats.unique()), 576)
                self.assertLess(abs(int(competitive[seats].sum())-1024/6), 10)
                data, labels = tagged(0, 1024)
                pending = _stage(None, data, labels, True, False, competitive[seats], phase)
                picked = pending.batch.x.flatten().long()
                self.assertEqual(len(ticks[picked].unique()), 66)
                self.assertEqual(int(competitive[seats[picked]].sum()), pending.competitive)
                seen += pending.competitive
            self.assertLess(abs(seen/(16*256)-1/6), .025)
            # The exact same origin must supply the observation, memory and
            # command after permuting the seats, including after wraparound.
            actual = sim(rows, size, phase=phase)
            key = (ticks*576+seats).float()
            torch.testing.assert_close(actual.x[:, 21], key)
            torch.testing.assert_close(actual.past[:, 0, 0], key)
            torch.testing.assert_close(actual.actions[:, 0, 0], (key/1000.).clamp_max(1.))
        self.assertEqual(getstate(), state[0])
        self.assertTrue(torch.equal(torch.get_rng_state(), state[1]))

    def test_cut_filters_competitive_flag_and_interaction_labels_with_driver(self):
        rows = simulated()
        rows[2].terminal[0] = True
        flags = torch.arange(16) % 2 == 1
        labels = {}
        batch = sim(rows, 2, limit=12, capture=labels, competitive=flags, phase=7)
        ids = batch.past[:, 0, 0].long()
        self.assertTrue(len(ids) and (ids >= 4).all())
        torch.testing.assert_close(labels["competitive"], flags[ids])
        self.assertTrue(all(len(a) == len(ids) for a in labels.values()))
        with self.assertRaises(ValueError):
            sim(rows, 2, capture={}, competitive=flags[:4])

    def test_staged_mixture_keeps_human_chunks_and_counterfactuals_intact(self):
        pending = None
        for i in range(2):
            data, events = tagged(i*512, 512)
            pending = _stage(pending, data, events, False, False, None, i)
        forced, labels = tagged(1024, 512)
        sample = _stage(pending, forced, labels, True, True, None, 2)
        self.assertEqual((sample.seen, sample.replay, len(sample.batch.x)), (1024, 128, 256))
        for i, view in enumerate((*sample.batch, sample.interactions)):
            torch.testing.assert_close(view, sample.batch.x+i)
        ids = sample.batch.x.flatten()
        self.assertEqual((ids < 512).sum(), 64)
        self.assertEqual(((ids >= 512) & (ids < 1024)).sum(), 64)
        groups = ids[128:].view(-1, 4)
        self.assertTrue((groups[:, 0] % 4 == 0).all() and (groups.diff(dim=1) == 1).all())
        self.assertTrue(groups[-1, -1] >= 1520)
        # If labels are absent, the model gets unknowns, never invented zeros.
        mixed = _stage(pending, forced, None, True, False, None, 4)
        self.assertTrue(mixed.interactions[128:].isnan().all())

    def test_only_training_data_transfers_and_counts_survive_without_examples(self):
        student = LargeStudent("cpu")
        original = World("cpu").state()
        original.pop("exposure")
        w = World("cpu", original)
        w.counts["updates"] = FULL
        self.assertEqual(w.exposure["replayToDriver"], 0)
        w.learn(student, examples(16))
        flags = torch.arange(16) % 4 == 0
        w.learn(student, examples(16), simulation=True, competitive=flags)
        pending = w.pending
        w.validate(student, examples(12))
        w.learn(student, examples(8), simulation=True, grouped=True, forecast_only=True)
        self.assertIs(w.pending, pending)
        self.assertTrue(torch.isfinite(w.supervision(student)))
        self.assertEqual(w.report()["exposure"], dict(
            version=1, regulationSamples=16, competitiveSamples=4, mixedTransfers=1,
            regulationToDriver=16, competitiveToDriver=4, replayToDriver=16, alternativeToDriver=0))
        w.pending = None
        self.assertIsNone(w.supervision(student))
        self.assertIsNone(w.pending_interactions)
        # A replay prefix which isn't a multiple of four cannot be part
        # of the suffix's counterfactual losses.
        w.learn(student, Samples(*(t[:11] for t in examples(12))))
        w.learn(student, examples(8), simulation=True, grouped=True)
        w.supervision(student).backward()
        self.assertGreater(student.model.input.weight.grad.norm(), 0.)
        self.assertIsNone(student.model.actor.weight.grad)
        self.assertEqual(w.exposure["alternativeToDriver"], 8)
        self.assertEqual(w.exposure["replayToDriver"], 27)
        checkpoint = w.state()
        resumed = World("cpu", checkpoint)
        self.assertEqual(resumed.exposure, w.exposure)
        self.assertIsNone(resumed.pending)
        with self.assertRaises(ValueError):
            World("cpu", dict(checkpoint, exposure=dict(w.exposure, competitiveToDriver=99)))

    def test_tactical_ranking_boost_bounded_and_constant_within_each_origin(self):
        like = torch.ones(1)
        def weights(n, m):
            return _origin_weights([(None, None, [True]*n, 1), (None, None, [False]*m, 2)], like)
        self.assertEqual(weights(1, 80)[0], 3.)
        self.assertTrue((weights(1, 1) == 1.).all())
        self.assertTrue((weights(0, 12) == 1.).all())
        w = weights(2, 12)
        self.assertAlmostEqual(float(w[:2].sum()/w.sum()), .25)
        raw = torch.zeros(len(w)*3, 2, requires_grad=True)
        target = torch.tensor([.1, -.1, .3]).repeat(len(w))
        _quality_loss(raw, target, w).backward()
        self.assertTrue(raw.grad.abs().sum() > 0)
        torch.testing.assert_close(raw.grad[:3], 2.*raw.grad[-3:])

    def test_representative_tactical_3v3_is_not_swamped_by_more_available_duels(self):
        windows = [(None, None, [True]*n+[False]*10, mode) for mode, n in ((1, 4), (2, 2), (3, 1))]
        weights = _origin_weights(windows, torch.ones(1))
        self.assertTrue(1. < weights[0] < weights[14] < weights[26] <= 3.)
        self.assertEqual(int((weights == 1.).sum()), 30)
        self.assertTrue(torch.all(weights >= 1.))
        self.assertLess(abs(float(weights.sum())-40.), .001)
