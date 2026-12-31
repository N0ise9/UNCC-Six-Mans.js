from types import SimpleNamespace
from unittest import TestCase
import numpy as np
import torch

from league_large_accuracy import LargeAccuracy
from league_launch import Launch
from league_retries import collect, loss, RECENT
from league_stability import Stability
from match_freedom import INPUTS
from match_moves import SPAWNS, STEPS, STATE, Sequence
from match_exchange import values
from tests.league.neural_league_stability_test import panel


class Recovery(TestCase):
    def batch(self):
        # Two seats, three linked starts at different times.
        y = torch.zeros(30, 8)
        for i, b in enumerate((0, 1, 2)):
            y[4+6*i:8+6*i:2, 5+b] = 1.
        old = torch.zeros(30, 3)
        old[:2] = torch.nan
        old[2:] = y[:-2, 5:]
        x = torch.zeros(30, INPUTS)
        x[:, 10:12] = 1.
        x[:, -12:-9] = old.nan_to_num()
        x[:, RECENT+5:RECENT+8] = 2*old.nan_to_num()-1.
        x[:, 0] = torch.arange(30)
        return SimpleNamespace(x=x, history=x[:, :1, None].clone(), actions=y, play=old)

    def test_no_leaks_and_only_as_many_positives_as_verified_negatives_allow(self):
        batch = self.batch()
        before = batch.x.clone()
        x, history, key, target = sample = collect(batch, 2)
        self.assertEqual(target.sum(), 3)
        self.assertEqual(len(x), 9)
        self.assertEqual(list(x[target, 0].tolist()), [6, 12, 18])
        self.assertTrue((x[:, 0] == history[:, 0, 0]).all())
        self.assertFalse(x[torch.arange(len(key)), key-12].any())
        self.assertTrue((x[torch.arange(len(key)), key+RECENT+5] == -1).all())
        torch.testing.assert_close(batch.x, before)
        output = torch.zeros(len(x), 14, requires_grad=True)
        loss(SimpleNamespace(model=lambda *_: (output, None), bias=torch.zeros(3)), sample).backward()
        grad = output.grad[torch.arange(len(key)), key+10]
        self.assertTrue((grad[target] < 0).all() and (grad[~target] > 0).all())

    def test_airborne_jump_dry_boost_and_discontinuity_never_produce_positives(self):
        b = self.batch()
        b.x[6, 11] = b.x[12, 10] = 0.
        b.play[18, 2] = torch.nan
        self.assertIsNone(collect(b, 2))

    def test_midpoint_cannot_replace_the_older_main_tick(self):
        b = self.batch()
        b.x[18, 193] = 1.
        x, _, key, target = collect(b, 2)
        self.assertEqual(x[(key == 2) & target, RECENT+7].item(), 1.)

    def test_old_validation_never_counts_as_new_forecast_samples(self):
        a = LargeAccuracy()
        old = [1.]*a.windows
        a.rows.append(old)
        self.assertNotIn("channels", a.result()["planning"])
        a.rows.append(old+[4, 1, .5]*47+[0, 0, 0])
        record = a.result()["planning"]
        self.assertEqual(record["channelGames"], 1)
        self.assertEqual(len(record["channels"]), 48)
        self.assertEqual(record["channels"][36]["brier"], .125)
        self.assertEqual(record["channels"][30]["base"], .1875)
        self.assertIsNone(record["channels"][47]["brier"])

    def test_bounded_plateau_recovery_after_single_noisy_control(self):
        c = Stability()
        c.scale = .6
        for i in range(13):
            game = panel()
            if i in (3, 9):
                game["planning"]["timing"]["boost"]["matched"] = 726
            c.observe(i*100, game)
        self.assertGreater(c.scale, .6)
        self.assertLessEqual(c.scale, .7)


class Kickoffs(TestCase):
    def setUp(self):
        r = np.random.default_rng(444)
        launches = np.zeros((5, STEPS, 8), np.float32)
        launches[:, :3, 0] = 1.
        launches[:, 1, 5] = 1.
        launches[:, 2, 6] = 1.
        net = tuple(r.normal(0., .02, shape).astype(np.float32)
                    for shape in ((32, STATE+11), (32,), (14,32), (14,)))
        self.library = SimpleNamespace(launches=launches, network=net, direct_spawns=0)
        self.moves = (launches, [], [], *net)

    def test_matches_cpu_proposal_and_stops_at_missing_command(self):
        f = SimpleNamespace(kickoff=True, me=SimpleNamespace(demolished=False, direction=1,
                            vel=(0.,0.,0.), pos=(0.,-4608.,17.)))
        x = torch.zeros(1, 2, INPUTS)
        x[..., 13] = 1.
        ref = SimpleNamespace(moves=self.library)
        for line in SPAWNS:
            x[..., 0] = line/4100.
            f.me.pos = (line, -4608., 17.)
            seq = Sequence()
            launch = Launch(self.moves, 0, torch.ones(1, 2, dtype=torch.bool), 1)
            for i in range(5):
                controls, assisted = launch.command(x, torch.zeros(1, 2), torch.zeros(1, 2, 8))
                if i < 3:
                    expected = seq.choose(ref, x[0,0].numpy(), f, 0, None)[0]
                    np.testing.assert_allclose(controls[0,0], values(expected), atol=1.e-6)
                self.assertEqual(assisted.tolist(), [[i < 3, False]])
                launch.advance(torch.tensor([False]))

    def test_no_ppo_override_or_cleared_spawn_and_restart_changes_team(self):
        sides = torch.tensor([[False,False], [True, False], [True,True]])
        x = torch.zeros(3, 4, INPUTS)
        x[..., 13] = 1.
        r = torch.tensor([[0,1,0,1]]*3)
        launch = Launch(self.moves, 4, sides, 2)
        raw = torch.ones(3, 4, 8)
        action, taken = launch.command(x, r, raw)
        self.assertFalse(taken.any())
        torch.testing.assert_close(action, raw)
        launch.set_allowed(0)
        launch.advance(torch.ones(3, dtype=torch.bool))
        _, taken = launch.command(x, r, raw)
        self.assertEqual(taken.nonzero().tolist(), [[2,2]])
        x[..., 13] = 0.
        self.assertFalse(launch.command(x, r, raw)[1].any())
