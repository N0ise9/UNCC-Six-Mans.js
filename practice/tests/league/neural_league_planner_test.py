"""Learned alternatives are audited on disjoint starts and never drive the game."""
from copy import deepcopy
from pathlib import Path
from base64 import b64decode
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch

import league_planner_cpu as cpu
import league_shadow as shadow
import league_shadow_lan as lan
import league_shadow_check as checks
from league_large_lessons import LargeStudent
from league_large_play import Handover, LeaguePractice
from league_memory import SHAPE
from league_planner import Planner, _quality_loss
from league_world import World
from league_world_data import replay
from match_freedom import INPUTS
from tests.league.neural_league_branches_test import source, populate
from tests.league.neural_league_world_cars_test import timeline


class LearnedPlanner(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.random.default_generator.manual_seed(4923)
        self.student = LargeStudent("cpu")
        self.world = World("cpu")
        self.p = self.world.planner
        raw, _, batch = timeline(3)
        capture = {}
        data = replay(batch, raw, 0, capture=capture, limit=120)
        self.data = data._replace(past=torch.zeros(len(data.x), *SHAPE))
        self.labels = capture["cars"]
        self.x = self.data.x[:8]
        self.h = self.student.model(self.x, self.data.past[:8])[1].detach()
        self.a = torch.zeros(8, 8)

    def test_labels_forecast_only_and_checkpoint_migration(self):
        old = self.world.state()
        old.pop("planner")
        old.pop("previousShadow")
        old["shadow"].update(origins=17, changed=12, won=3, tied=4, lost=5)
        original = torch.get_rng_state()
        w = World("cpu", old)
        self.assertEqual(w.shadow["origins"], 0)
        self.assertEqual(w.previous_shadow, old["shadow"])
        w.learn(self.student, self.data, cars=self.labels)
        frozen = deepcopy(w.planner.model.state_dict())
        w.validate(self.student, self.data, cars=self.labels)
        self.assertTrue(torch.equal(original, torch.get_rng_state()))
        self.assertFalse(any(p.grad is not None for p in self.student.model.parameters()))
        for name, layer in w.planner.model.state_dict().items():
            torch.testing.assert_close(layer, frozen[name], atol=0., rtol=0.)
        report = w.planner.report()
        self.assertGreater(report["calibration"][0]["others"], 0)
        self.assertGreater(report["calibration"][0]["ballError"], 0.)
        self.assertEqual(report["updates"], 0)
        self.assertEqual(report["forecastUpdates"], 1)
        w.record_shadow(dict(origins=3, changed=2, won=1, tied=1, lost=0))
        restored = World("cpu", w.state())
        self.assertEqual(w.report(), restored.report())
        self.assertTrue(restored.planner.optimizer.state)
        self.assertFalse(restored.planner.recent)

    def test_learned_candidates_replace_static_controls_without_mutation(self):
        self.world.learn(self.student, self.data, cars=self.labels)
        driver = self.a.clone()
        self.a[0, 0] = driver[0, 0] = 1.
        predictor = shadow.predictor(self.world, self.x, self.h)
        rows = shadow.frames(self.x.numpy(), self.a.numpy(), 1, 180, predictor)
        for row in rows:
            self.assertEqual(row["choice"], 0)
            self.assertFalse(row["learned"]["ready"])
            self.assertEqual(sum(o["kind"] == "learned" for o in row["options"]), 3)
            self.assertEqual(len(row["options"]), 8)
            for o in row["options"]:
                self.assertEqual(o["score"], 0.)
                self.assertEqual(len(o["forecast"]["others"]), 5)
                self.assertEqual(sum(v["ally"] for v in o["forecast"]["others"]), 2)
        options = self.p.propose(self.x, self.h, self.a)
        self.assertEqual(options.shape, (8, 3, 6, 8))
        self.assertTrue(((options[..., 5:] == 0.) | (options[..., 5:] == 1.)).all())
        self.assertTrue(torch.equal(self.a, driver))

    def test_measured_outcomes_teach_ranking_and_risk_changes_the_pick(self):
        p, model = self.p, self.world.models[0]
        x, h, a = self.x, self.h, self.a
        u = torch.zeros(len(x), 3, 6, 8)
        u[:, 0, :, 0], u[:, 1, :, 0], u[:, 2, :, 1] = 1., -1., 1.
        returns = torch.tensor([[1., 1.1, .9, 1.]]).repeat(len(x), 1)
        for _ in range(65):
            p.fit_pairs(model, (x, h, a, u, returns))
        self.assertEqual(len(p.recent), 32)
        self.assertTrue(p.ready)
        self.assertTrue(all(q.grad is None for q in model.parameters()))
        sx, sh, sa = (t.repeat_interleave(3, 0) for t in (x, h, a))
        cmd = u.flatten(0, 1)
        gain, sigma, *_ = p.model.forecast(sx, sh, sa, cmd, model(sx, sh, cmd))
        self.assertTrue((sigma > 0.).all())
        gains = gain.reshape(-1, 3).mean(0)
        self.assertGreater(gains[0], .05)
        self.assertLess(gains[1], -.05)

        def forecast(seq):
            gain, std = np.zeros(seq.shape[:2]), np.ones(seq.shape[:2])
            gain[:, 1], gain[:, 2], std[:, 2] = .15, .1, .02
            return (np.zeros((8, 8, 3, 13)), np.zeros((8, 8, 3, 4)), gain, std,
                    np.zeros((8, 8, 3, 2)), np.zeros((8, 8, 5, 3, 3)), np.zeros((8, 8, 5, 3)))
        forecast.counts = p.counts()
        self.assertTrue((shadow.compare(x.numpy(), a.numpy(), forecast)[0] == 2).all())

    def test_legacy_ranker_preserves_weights_adam_and_observer_scores(self):
        pairs = (self.x, self.h, self.a, torch.zeros(8, 3, 6, 8), torch.randn(8, 4))
        self.p.fit_pairs(self.world.models[0], pairs)
        old = deepcopy(self.p.state())
        key = "quality.0.weight"
        index = list(dict(self.p.model.named_parameters())).index(key)
        moments = old["optimizer"]["state"][index]
        for data, name in ((old["model"], key), (moments, "exp_avg"), (moments, "exp_avg_sq")):
            data[name] = data[name][:, :cpu.OLD_WIDTH].clone()
        weights = {k: v.numpy() for k, v in old["model"].items()}
        lan._validate_planner(weights)
        loaded = Planner("cpu", old)
        weight = loaded.model.quality[0].weight
        state = loaded.optimizer.state[weight]
        for before, after in ((old["model"][key], weight), (moments["exp_avg"], state["exp_avg"]),
                              (moments["exp_avg_sq"], state["exp_avg_sq"])):
            self.assertTrue(torch.equal(before, after[:, :cpu.OLD_WIDTH]))
            self.assertEqual(after[:, cpu.OLD_WIDTH:].count_nonzero(), 0)
        commands = pairs[3][:, 0]
        with torch.no_grad():
            prediction = self.world.models[0](self.x, self.h, commands)
            now = loaded.model.forecast(self.x, self.h, self.a, commands, prediction)
        old_forecast = cpu.forecast(weights, *(v.numpy() for v in (self.x, self.h, self.a,
                                                                    commands, *prediction)))
        for a, b in zip(now, old_forecast, strict=True):
            np.testing.assert_allclose(a.numpy(), b, atol=.002, rtol=1e-5)
        loaded.fit_pairs(self.world.models[0], pairs)
        self.assertGreater(weight[:, cpu.OLD_WIDTH:].count_nonzero(), 0)

    def test_stationary_defender_side_changes_pick_despite_one_large_outlier(self):
        # Two symmetric near-post defenders. Every old input (including
        # player displacements) is identical for each sequence on both sides.
        x = torch.zeros_like(self.x[:2])
        x[:, cpu.POSITIONS[2, 0]] = torch.tensor([.25, -.25])
        x[:, cpu.POSITIONS[0, 0]] = 1.  # absent ally must be masked
        valid = torch.zeros(2, 5, dtype=torch.bool)
        valid[:, 2] = True
        motion = torch.zeros(2, 3, 13)
        delta = torch.zeros(2, 5, 3, 3)
        context = self.p.model.geometry(x, motion, delta, valid)
        self.assertTrue(torch.equal(context[:, :3], torch.zeros(2, 3)))
        self.assertTrue(torch.equal(context[:, 15:18], torch.zeros(2, 3)))
        np.testing.assert_allclose(context.numpy(), cpu._geometry(x.numpy(), motion.numpy(),
                                                                  delta.numpy(), valid.numpy()))
        features = torch.zeros(2, 3, cpu.OLD_WIDTH+cpu.GEOMETRY)
        features[:, :, cpu.OLD_WIDTH:] = context[:, None]
        features[:, :, 41:41+48:8] = torch.tensor([[1.], [-1.], [0.]])
        target = torch.tensor([[.08, -.08, 0.], [-.08, .08, 0.]]).repeat(32, 1)
        target[0, 1] = 5.
        for _ in range(160):
            raw = self.p.model.quality(features).reshape(6, 2)
            self.p._step(_quality_loss(raw.repeat(32, 1), target.flatten()/cpu.GAIN_SCALE))
        score = (raw[:, 0]-.25*(.5*raw[:, 1]).exp()).reshape(2, 3)
        self.assertEqual(score.argmax(1).tolist(), [0, 1])
        self.assertTrue((score.max(1).values > 0.).all())

    @torch.no_grad()
    def test_lan_and_gpu_path_agree_including_other_car_positions(self):
        self.world.learn(self.student, self.data, cars=self.labels)
        self.world.blender.model[-1].weight.normal_(std=.15)
        self.p.groups, self.p.updates = 502, 50
        home = Path(self.enterContext(TemporaryDirectory()))
        self.assertTrue(lan.publish(home, self.student, self.world))
        path = home/"match"/lan.FILE
        updates, _, _, weights, counts, baseline, blender = lan._load(path)
        self.assertTrue(baseline and blender)
        self.assertEqual(counts, self.p.counts())
        x, h, a = self.x[:1], self.h[:1], self.a[:1]
        predictor = shadow.predictor(self.world, x, h, capture=True)
        generated = cpu.generate(weights, x.numpy(), h.numpy())
        np.testing.assert_allclose(generated, predictor.commands, atol=2e-6)
        _, seq = shadow.alternatives(x.numpy(), a.numpy(), generated)
        motion, logits, *targets = predictor(seq)
        estimates = cpu.forecast(weights, *(v.repeat(8, 1).numpy() for v in (x, h, a)),
                                 seq[0], motion[0], logits[0])
        for estimate, expected in zip(estimates, targets, strict=True):
            np.testing.assert_allclose(estimate, expected[0], atol=.002, rtol=1e-5)
        command = SimpleNamespace(throttle=0., steer=0., pitch=0., yaw=0., roll=0., jump=False,
                                  boost=False, handbrake=False)
        with patch.object(cpu, "other_cars", wraps=cpu.other_cars) as car_model:
            result = lan.Observer(home/"match").frame(x[0].numpy(), self.data.past[0].numpy(), command, 1)
            car_model.assert_called_once()
        expected, = shadow.frames(x.numpy(), a.numpy(), 1, updates, predictor)
        self.assertEqual(result["choice"], expected["choice"])
        for trace in (expected, result):
            raw = b64decode(trace["network"], validate=True)
            self.assertEqual(len(raw), 3453)
            self.assertNotIn(128, raw)
        np.testing.assert_allclose(np.frombuffer(b64decode(expected["network"]), np.int8),
                                   np.frombuffer(b64decode(result["network"]), np.int8), atol=1)
        for left, right in zip(result["options"], expected["options"], strict=True):
            np.testing.assert_allclose(left["ball"], right["ball"], atol=1)
            np.testing.assert_allclose(left["blend"], right["blend"], atol=2e-5)
            self.assertAlmostEqual(sum(left["blend"]), 1., places=4)
            np.testing.assert_allclose(left["impact"]["touch"], right["impact"]["touch"], atol=2e-5)
            np.testing.assert_allclose(left["impact"]["velocity"], right["impact"]["velocity"], atol=1)
            self.assertEqual(left["impact"]["ms"], right["impact"]["ms"])
            self.assertEqual(left["forecast"]["others"], right["forecast"]["others"])
            self.assertAlmostEqual(left["forecast"]["gain"], right["forecast"]["gain"], places=4)
        with np.load(path, allow_pickle=False) as archive:
            content = dict(archive)
        # Version 2 observers include the planner but predate the blend.
        legacy = {k: v for k, v in content.items() if not k.startswith(("baseline.", "blender."))}
        legacy["header"] = content["header"].copy()
        legacy["header"][0] = 2
        np.savez(path, **legacy)
        old_updates, _, _, _, old_counts = lan._load(path)
        self.assertEqual((old_updates, old_counts), (updates, counts))
        old = lan.Observer(home/"match").frame(x[0].numpy(), self.data.past[0].numpy(), command, 1)
        self.assertEqual(old["learned"], counts)
        self.assertTrue(all("blend" not in option for option in old["options"]))
        content.pop("planner.generate.0.weight")
        np.savez(path, **content)
        with self.assertRaises(ValueError):
            lan._load(path)

    @skipUnless(torch.cuda.is_available(), "Requires GPU simulator")
    def test_real_physics_proposals_fit_without_touching_the_driver(self):
        student, world = LargeStudent("cuda"), World("cuda")
        sim = LeaguePractice()
        self.addCleanup(sim.close)
        frames, cars = source(2)
        populate(cars, "air")
        handover = Handover(frames, 465, student.bias.device, "alternatives", None)
        handover.collect(torch.zeros(4*len(frames), *SHAPE, device="cuda"),
                         torch.zeros(4*len(frames), INPUTS, device="cuda"), 0)
        before = student.model.input.weight.detach().clone()
        rng = torch.cuda.get_rng_state()
        group = checks.train_pairs(sim.handovers, student, handover, 728, world.planner.propose)
        world.planner.fit_pairs(world.models[0], group)
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertTrue(torch.equal(before, student.model.input.weight))
        self.assertFalse(student.ppo.state)
        self.assertEqual(world.planner.groups, len(handover.prepared[1].actors))
        self.assertEqual(world.planner.updates, 1)
        self.assertFalse(world.planner.ready)
        self.assertTrue(world.planner.optimizer.state)
