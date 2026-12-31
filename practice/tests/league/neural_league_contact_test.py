"""First-impact supervision and held-out measurements, independent of the driver."""
from types import SimpleNamespace
from unittest import TestCase

import torch

import league_impact
from league_world_data import HORIZONS, replay, sim
from tests.league.neural_league_world_cars_test import simulated, timeline


class ContactTests(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.random.default_generator.manual_seed(142)

    def test_first_replay_hit_inside_prefix_has_native_time_velocity_and_team_frame(self):
        frames, cars, batch = timeline(2)
        frames[:, 0] *= .75  # 40 Hz replay
        for first in (4, 8):  # 100 ms and exactly the 200 ms command boundary
            frames[:, 10:13] = 0.
            cars[..., 0] = 1700.
            frames[first:, 10:13] = (900., -1200., 600.)
            cars[first, 3, :3] = (0., 100., 210.)
            frames[12:, 10:13] = (-1100., 800., 400.)
            cars[12, 0, :3] = (0., -100., 210.)
            capture = {}
            sample = replay(batch, frames, 0, capture=capture)
            target = capture["impact"][:4]
            self.assertEqual(target[..., 0].tolist(), [[k]*3 for k in (3, 3, 2, 1)])
            self.assertEqual(sample.touch[:4].tolist(), [[k]*3 for k in (1, 2, 3, 3)])
            elapsed = torch.tensor(HORIZONS)*target[..., 1]
            torch.testing.assert_close(elapsed, torch.full((4, 3), first/40.))
            expected = torch.tensor([[900., -1200., 600.]]*2+[[-900., 1200., 600.]]*2)
            torch.testing.assert_close(target[..., 2:]*6000., expected[:, None].expand(-1, 3, -1))
            # Changing a future touch changes the label, never the inputs.
            cars[first, 2, :3] = (0., -80., 190.)
            contested = replay(batch, frames, 0, capture=capture)
            for old, new in zip(sample[:3], contested[:3], strict=True):
                torch.testing.assert_close(old, new, equal_nan=True)
            self.assertTrue((capture["impact"][:4, :, 0] == -1).all())
            self.assertTrue(capture["impact"][:4, :, 1:].isnan().all())

    def test_replay_cuts_and_bounces_never_credit_a_redirect(self):
        frames, cars, batch = timeline(1)
        frames[:, 9] = 100.
        frames[:3, 12] = -750.
        frames[3:, 12] = 420.
        cars[3, 1, :3] = (0., 100., 30.)
        capture = {}
        replay(batch, frames, 0, capture=capture)
        self.assertEqual(capture["impact"][0, :, 0].tolist(), [-1., -1., -1.])
        # An unambiguous touch observed before a scoreboard change stays
        # usable only for horizons which do not cross the reset.
        frames[:, 9] = 300.
        cars[3, 1, :3] = (0., 100., 210.)
        frames[20:, 4] += 1.
        replay(batch, frames, 0, capture=capture)
        row = capture["impact"][0]
        self.assertEqual(row[:, 0].tolist(), [3., -1., -1.])
        self.assertTrue(row[1:, 1:].isnan().all())
        frames[:, 2] = range(len(frames))
        replay(batch, frames, 0, capture=capture)
        self.assertEqual(capture["impact"].shape, (0, 3, 5))

    def test_simultaneous_contacts_cuts_and_other_arenas_are_isolated(self):
        rows = simulated()
        for r in rows:
            r.x[:, 13:15] = 0.
        rows[0].x[1, 14] = 1.  # Already visible when deciding
        rows[1].x[3, 14] = 1.
        rows[1].x[0, 18:21] = torch.tensor([-.2, .3, .15])
        rows[7].x[0, 14] = 1.
        rows[2].x[[5, 6], 14] = 1.
        rows[3].x[5, 14] = 1.
        rows[6].x[9, 14] = 1.
        rows[6].terminal[9] = True
        capture = {}
        sample = sim(rows, 2, capture=capture)
        y = capture["impact"]
        self.assertEqual(y[:4, :, 0].tolist(), [[k]*3 for k in (3, 3, 2, 1)])
        self.assertEqual(sample.touch[0].tolist(), [0, 1, 1])
        torch.testing.assert_close(y[3, :, 1]*torch.tensor(HORIZONS), torch.full((3,), 1/15))
        torch.testing.assert_close(y[3, 0, 2:]*6000., torch.tensor([1200., -1800., 900.]))
        self.assertTrue((y[4:8, :, 0] == -1).all())
        self.assertEqual(y[9, :, 0].tolist(), [1., -1., -1.])
        self.assertAlmostEqual(float(y[9, 0, 1]), 1.)
        self.assertTrue((y[12:, :, 0] == 0).all())
        self.assertTrue(y[..., 1:][y[..., 0] <= 0].isnan().all())
        sim(rows[:4], 2, capture=capture)
        self.assertEqual(capture["impact"].shape, (0, 3, 5))

    def test_unknowns_and_no_hit_have_distinct_gradients_and_pairs_survive_a_cut(self):
        labels = torch.full((4, 3, 5), torch.nan)
        labels[..., 0] = -1
        labels[0, 0] = torch.tensor([1., .25, .4, 0., 0.])
        labels[1, 0, 0] = 0
        target = torch.full((4, 3, 13), torch.nan)
        target[:2, 0] = 0.
        target[0, 0, 7] = .15
        event = torch.zeros((4, 3, 8), requires_grad=True)
        motion = torch.zeros_like(target, requires_grad=True)
        for grouped in (False, True):
            loss = league_impact.loss(event, motion, target, labels, grouped)
            a, b = torch.autograd.grad(loss, (event, motion))
            self.assertTrue(a.isfinite().all() and b.isfinite().all())
            self.assertFalse(a[2:].any() or b[2:].any() or a[:, 1:].any() or b[:, 1:].any())
            self.assertLess(a[0, 0, 4], 0.)
            self.assertLess(a[0, 0, 5], 0.)
            self.assertLess(a[1, 0, 0], 0.)
            self.assertFalse(a[1, 0, 4:].any())
            self.assertLess(b[0, 0, 7], 0.)
            self.assertEqual(bool(b[1, 0, 7] > 0.), grouped)
        labels[..., 0] = -1.
        self.assertEqual(league_impact.loss(event, motion, target, labels, True), 0.)

    def test_held_out_metrics_use_hit_counts_and_physical_units(self):
        batch = SimpleNamespace(motion=torch.zeros(3, 3, 13))
        labels = torch.full((3, 3, 5), torch.nan)
        labels[..., 0] = -1
        labels[0, :, 0] = 1
        labels[0, :, 1] = .1/torch.tensor(HORIZONS)
        labels[0, :, 2:] = torch.tensor([.3, .4, 0.])
        labels[1, :, 0] = 0
        perfect = torch.zeros((3, 3, 8))
        perfect[0, :, 1] = perfect[1, :, 0] = 70.
        perfect[0, :, 4:] = labels[0, :, 1:]
        wrong = batch.motion.clone()
        wrong[0, :, 7:9] = torch.tensor([.06, .08])
        wrong[1:] = torch.nan
        scores = league_impact.Tests()
        models = ((batch.motion, None), (wrong, None))
        events = (perfect, torch.zeros_like(perfect))
        scores.observe(batch, labels, models, events)
        self.assertEqual(scores.report()["matched"], [])
        for horizon in scores.report()["replay"]:
            self.assertEqual((horizon["samples"], horizon["hits"]), (2, 1))
            for key, expected in (("path", 600.), ("timing", 100.), ("velocity", 3000.), ("touch", .75)):
                self.assertAlmostEqual(horizon[key], 0., places=4)
                self.assertAlmostEqual(horizon[key+"Base"], expected, places=3)
        labels[0, :, 0] = -1
        scores.observe(batch, labels, models, events, matched=True)
        self.assertIsNone(scores.report()["matched"][0]["timing"])
        self.assertEqual(scores.report()["replay"][0]["hits"], 1)
        self.assertEqual(league_impact.Tests(scores.state()).report(), scores.report())

    def test_learnable_contacts_and_post_impact_paths_from_controls_only(self):
        model = league_impact.Impact()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        x = torch.zeros(4, 21)
        action = torch.zeros(4, 128)
        action[:2, :4], action[2:, :4] = 1., -1.
        states = torch.zeros(4, 3, 192)
        states[:, :, :3] = torch.eye(3)
        labels = torch.zeros(4, 3, 5)
        labels[:2, :, 0], labels[2:, :, 0] = 1., 3.
        labels[..., 1] = .15/torch.tensor(HORIZONS)
        labels[..., 2] = .3*action[:, :1]
        target = torch.zeros(4, 3, 13)
        target[..., 7] = labels[..., 2]*(torch.tensor(HORIZONS)-.15)
        target[..., 10] = labels[..., 2]
        scores = []
        for _ in range(60):
            trace = {}
            correction = model(x, states, action, trace)
            if not scores:
                self.assertFalse(correction.any())
            motion = torch.zeros_like(target)
            motion[..., 7:10] = correction[..., :3]*torch.tensor(HORIZONS)[:, None]
            motion[..., 10:13] = correction[..., 3:]
            loss = league_impact.loss(trace["contact"], motion, target, labels, True)
            scores.append(float(loss.detach()))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        self.assertLess(scores[-1], .1*scores[0])
        self.assertTrue(torch.equal(trace["contact"][..., :4].argmax(-1), labels[..., 0]))
        self.assertLess(float((motion-target).detach().abs().max()), .05)
