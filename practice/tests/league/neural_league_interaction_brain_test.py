"""Interaction forecasts share the watched play, world frame and visible seats."""
from base64 import b64decode
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

import league_shadow as shadow
import league_shadow_lan as lan
from league_large import Policy
from league_memory import SHAPE
from league_world import World
from match_policy import BASE_WIDTH
from tests.league.neural_league_world_cars_test import timeline


def _trace():
    trace = {"interaction.updates": 110}
    for name, shape in shadow.INTERACTION_ACTIVITY:
        trace["interaction."+name] = np.zeros((2*shadow.PLAYS, *shape), np.float32)
    return trace


class InteractionTrace(TestCase):
    def test_proposal_slot_order_missing_cars_rounding_and_world_axes(self):
        trace = _trace()
        seats = np.array([[True, False, False, True, False], [False, False, True, False, False]])
        choice = np.array([2, 5])
        a, b = 2, shadow.PLAYS+5
        trace["interaction.odds"][a] = [.1, .2, .3, 0., 0., .4, 0.]
        trace["interaction.odds"][b] = [.25, .65, 0., 0., .1, 0., 0.]
        trace["interaction.paths"][a, 5, 1] = [4100., -1010.5, 800.]
        trace["interaction.events"][b, 3, 1, 3] = 100.
        original = trace["interaction.paths"].copy()
        for sign in ((1, 1, 1), (-1, -1, 1)):
            rows = [{}, {}]
            shadow._interactions(rows, trace, choice, sign, seats)
            x, y = [r["interactions"] for r in rows]
            self.assertEqual([f["p"] for f in x["futures"]], [.1, .2, .3, .4])
            self.assertEqual([p[-1] for p in x["players"]], [.2, .3, .4])
            self.assertEqual(x["futures"][3]["path"][1], [4100*sign[0], -1010*sign[1], 800])
            self.assertEqual(y["players"], [[.5]*5+[.65], [.5, .5, .5, 1., .5, .1]])
            raw = b64decode(x["network"], validate=True)
            self.assertEqual(len(raw), 2304)
            self.assertNotIn(128, raw)
            self.assertEqual(raw[-7-63+5*9+3], 64)  # 4100 game units encoded at field scale
            self.assertTrue(np.array_equal(original, trace["interaction.paths"]))
            tensors = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in trace.items()}
            actual = [{}, {}]
            shadow._interactions(actual, tensors, choice, sign, seats)
            self.assertEqual(actual, rows)

    def test_invalid_or_inconsistent_channels_are_rejected(self):
        for key, value in (("odds", [0., 0., 0., 0., 0., 0., 1.]), ("odds", [0.]*7),
                           ("odds", [-.1, 1.1, 0., 0., 0., 0., 0.]), ("paths", 51000.),
                           ("events", np.nan), ("team", np.inf)):
            with self.subTest(key=key, value=value):
                trace = _trace()
                trace["interaction.odds"][:, 0] = 1.
                trace["interaction."+key][:] = value
                with self.assertRaises(ValueError):
                    shadow._interactions([{}, {}], trace, np.zeros(2, int), (1, 1, 1), np.zeros((2, 5), bool))


class InteractionObserver(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.home/"match"/lan.FILE
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(428)
            self.student = SimpleNamespace(model=Policy().eval())
            self.world = World("cpu")
        self.world.counts["updates"] = 513
        self.world.planner.forecast_updates = 306
        self.world.planner.groups = 302
        self.world.planner.updates = 91
        self.world.interactions.updates = 267
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(28)
            model = self.world.interactions.model
            model.paths.weight.normal_(std=.02)  # exercise a nontrivial mixed forecast
            model.trust.copy_(torch.tensor([.2, .4, .6]))
        self.assertTrue(lan.publish(self.home, self.student, self.world))

    @torch.no_grad()
    def test_real_forecasts_match_on_lan_and_training_for_sparse_and_full_teams(self):
        observer = lan.Observer(self.path.parent)
        command = SimpleNamespace(throttle=0., steer=0., pitch=0., yaw=0., roll=0.,
                                  jump=False, boost=False, handbrake=False)
        for mode in (1, 2, 3):
            _, _, batch = timeline(mode)
            x = batch.x[[0, mode]].clone()
            if mode == 3:
                x[1, BASE_WIDTH+38+17] = 1.  # active watch, one ally demolished
            past = torch.zeros(2, *SHAPE)
            hidden = self.student.model(x, past)[1]
            for side in (0, 1):
                rows = shadow.frames(x.numpy(), np.zeros((2, 8), np.float32), side,
                                     self.world.counts["updates"],
                                     shadow.predictor(self.world, x, hidden, capture=True))
                expected = rows[side]
                actual = observer.frame(x[side].numpy(), past[side].numpy(), command, side)
                self.assertEqual(actual["choice"], expected["choice"])
                js = json.loads(json.dumps(actual, allow_nan=False))["interactions"]
                target = expected["interactions"]
                self.assertEqual(js["updates"], 267)
                self.assertEqual(len(js["players"]), 2*mode-int(mode == 3 and side == 1))
                self.assertEqual(len(js["futures"]), 1+len(js["players"]))
                self.assertAlmostEqual(sum(f["p"] for f in js["futures"]), 1., places=4)
                self.assertEqual([f["p"] for f in js["futures"][1:]], [p[-1] for p in js["players"]])
                np.testing.assert_allclose(js["players"], target["players"], atol=2e-5)
                for f, g in zip(js["futures"], target["futures"], strict=True):
                    self.assertAlmostEqual(f["p"], g["p"], places=4)
                    np.testing.assert_allclose(f["path"], g["path"], atol=1)
                left, right = [np.frombuffer(b64decode(d["network"], validate=True), np.int8)
                               for d in (js, target)]
                self.assertEqual(len(left), 2304)
                np.testing.assert_allclose(left.astype(int), right.astype(int), atol=1)
                for l, r in zip(actual["options"], expected["options"], strict=True):
                    np.testing.assert_allclose(l["ball"], r["ball"], atol=1)

    def test_versioned_numeric_archive_and_legacy_fallback(self):
        self.assertLess(self.path.stat().st_size, lan._MAX_BYTES)
        *_, weights, count = lan._load(self.path)
        self.assertEqual(count, 267)
        self.assertTrue(weights and all(not v.flags.writeable for v in weights.values()))
        with np.load(self.path, allow_pickle=False) as z:
            content = dict(z)
        key = "interactions."+next(iter(weights))
        head = content["header"]
        self.assertEqual(head.tolist(), [4, 3, 513, 91, 302, 267])
        for name, value in ((key, None), (key, np.array([np.inf], np.float32)),
                            ("interactions.trust", np.array([0., 1., 1.1], np.float32)),
                            (key, np.full_like(content[key], np.nan)), ("header", head[:-1]),
                            ("header", np.array([3, *head[1:-1]])), ("header", np.array([*head[:-1], 0]))):
            invalid = content.copy()
            if value is None:
                del invalid[name]
            else:
                invalid[name] = value
            np.savez(self.path, allow_pickle=False, **invalid)
            with self.assertRaises(ValueError):
                lan._load(self.path)
        self.world.interactions.updates = 0
        self.assertTrue(lan.publish(self.home, self.student, self.world))
        self.assertEqual(len(lan._load(self.path)), 7)
