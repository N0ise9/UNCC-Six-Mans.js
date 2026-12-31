"""League scoring, frozen opponents, and continuity across optimizer windows."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from competitive_checks import freeze
from gpu_fields import LIBRARY
from gpu_league import League, Reward, Rivals, roster, summary
from league_brain import watch
from match_freedom import DirectLearner, INPUTS
from match_moves import SPAWNS, STEPS, Strategy
from league_rewards import GOAL, CONCEDE, RESULT, KEYS
from match_retention import Retention
from neural_sparring import available
from policy import HOME


def model(device="cpu", sign=1.):
    driver = DirectLearner(device)
    driver.strategy = Strategy(device)
    driver.memory = Retention()
    driver.launches = torch.zeros(len(SPAWNS), STEPS, 8).numpy()
    driver.launches[..., 1] = sign
    with torch.no_grad():
        driver.model[-1].bias[0] = sign
    return driver


def fields(n=1):
    return SimpleNamespace(n=n, c=4, device="cpu", cars=torch.zeros(n, 4, 19),
                           scores=torch.zeros(n, 2), ball=torch.zeros(n, 9), touched=torch.zeros(n, 4))


class LeagueRules(TestCase):
    def test_memory_offers_use_the_normal_gate_and_never_override_kickoff(self):
        from gpu_league import Games, Library, _moves, _pad
        from league_play_memory import PlayMemory, SLOTS
        from tests.league.neural_league_play_memory_test import play, run
        from unittest.mock import Mock
        game = Games.__new__(Games)
        current = model()
        game.f, game.size, game.mix = fields(2), 2, {}
        game.fixed = Mock()
        game.play_version = game.memory_version = -1
        lib = game.library = Library(_moves(current), game.f)
        lib.starts, lib.actions = _pad((lib.starts, lib.actions))
        lib.starts = torch.cat((torch.zeros(SLOTS, lib.starts.shape[-1]), lib.starts))
        lib.actions = torch.cat((torch.zeros(SLOTS, 8, 8), lib.actions))
        # Isolate the proposal network and exercise both sides of its gate.
        lib.network = [w.clone() for w in lib.network]
        archive = PlayMemory(0)
        b = play(("save",))
        run(archive, b, 1)
        game.refresh(current, None, 0, {}, archive)
        x = b.x[4, 0].expand(2, 4, -1).clone()
        x[:, 1, 27] = 0.
        x[:, 2, 13] = 1.
        x[:, 3, 26] = .5
        raw = torch.zeros(2, 4, 8)
        ptr = lib.actions.data_ptr()
        for gate in (-100., 100.):
            lib.reset(torch.ones(2, dtype=torch.bool))
            lib.network[-1][13] = gate
            out, chosen, _ = lib.select(x, raw, game.f.cars[..., 18], training=True)
            self.assertTrue((lib.proposal[:, 0] == 0).all())
            self.assertTrue((lib.proposal[:, 1:] == -1).all())
            self.assertTrue((chosen[:, 0] == (gate > 0)).all())
            if gate < 0:
                torch.testing.assert_close(out, raw)
        self.assertTrue((lib.row[:, 0] == 0).all())
        game.memory_version = -1
        game.refresh(current, None, 0, {}, archive)
        self.assertTrue((lib.row[:, 0] == 0).all())
        archive.rows[2][0] = None
        archive.version[2] += 1
        game.refresh(current, None, 0, {}, archive)
        self.assertTrue((lib.row[:, 0] == -1).all())
        self.assertEqual(lib.actions.data_ptr(), ptr)

    def test_exact_allocation_and_no_rival_gradient_seats(self):
        for size in [1, 2, 3]:
            category, side, learner, frozen, external = roster(120, size, 561)
            self.assertEqual(category.bincount().tolist(), [48, 36, 30, 6])
            self.assertEqual((learner | frozen | external).sum(), 240*size)
            self.assertEqual(learner.sum(), 168*size)
            self.assertFalse((learner & (frozen | external)).any())
            self.assertFalse((frozen & external).any())
            for mask in [learner, frozen, external]:
                teams = mask.reshape(120, 2, size)
                self.assertTrue((teams == teams[..., :1]).all())
            for i in range(4):
                selected = side[category == i]
                self.assertEqual(len(selected), selected[:, 0].sum()*2)
        with self.assertRaises(ValueError):
            roster(42, 3, 1)

    def test_no_self_wins_and_keep_both_sides_goals(self):
        stats = summary([[10, 3, 4, 3, 35, 26, 90, 91, 2]]*4)
        self.assertEqual(stats["self"], dict(games=10, goals=61, touches=181, draws=3, overtimes=2))
        self.assertEqual(stats["champion"]["wins"], 3)
        self.assertEqual(stats["nexto"]["losses"], 4)

    def test_team_reward_ignores_isolated_or_contested_touches(self):
        f = fields()
        r = Reward(f)
        no = torch.zeros(1, dtype=torch.bool)
        x = torch.zeros(1, 4, 28)
        def pay():
            return r.step(f, f.scores, f.scores, no, no, x)
        self.assertFalse(torch.stack([pay() for _ in range(6)]).any())
        f.cars[0, :2, 0] = 2000.
        self.assertFalse(pay().any())
        f.cars[0, 2:, 3] = 2000.
        self.assertFalse(pay().any())
        f.cars[0, 2:, 3] = 0.
        self.assertFalse(torch.stack([pay() for _ in range(12)]).any())
        f.touched[0, 2] = 1.
        f.ball[0, 3] = f.cars[0, 2, 3] = 250.
        payment = pay()
        f.touched.zero_()
        # A stationary pickup of the ball has no shared cost.
        payment += pay()+pay()
        self.assertFalse(payment.any())
        for _ in range(10):
            f.ball[0, 0] += 250./15
            f.cars[0, 2, 0] += 250./15
            payment += pay()
        f.cars[0, 2:, 3] = 2000.
        payment += pay()
        # Opponents share one debit for the actual carry.
        self.assertGreater(payment[0, 2], 0.)
        self.assertEqual(payment[0, 3], 0.)
        torch.testing.assert_close(payment[0, :2], (-payment[0, 2]/2).expand(2))
        goals = torch.tensor([[0., 1.]])
        result = torch.tensor([[-1., 1.]])
        torch.testing.assert_close(r.step(f, goals, result, ~no, ~no, x),
                                   torch.tensor([[-CONCEDE-RESULT]*2+[GOAL+RESULT]*2]))

    def test_frozen_actor_and_movements_change_only_on_new_match(self):
        f = fields(2)
        seats = torch.tensor([[False, False, True, True], [True, True, False, False]])
        h = torch.tensor([False, True])
        a, b = model(), model(sign=-1.)
        snapshots = (freeze(a, 0), freeze(b, 3))
        rivals = Rivals(f, seats, h, snapshots, a.bias)
        labels = torch.tensor([1, 3])
        self.assertTrue(rivals.profile_ready(0, labels))
        x = torch.zeros(2, 4, INPUTS)
        run = torch.ones(2, dtype=torch.bool)
        def actions():
            controls = torch.zeros(2, 4, 8)
            rivals.drive(x, f.cars[..., 18], controls)
            self.assertFalse(controls[~seats].any())
            return controls[seats].view(2, 2, 8)[:, 0]
        self.assertEqual(actions()[:, 0].sign().tolist(), [1., -1.])
        x[..., 13] = 1.
        self.assertEqual(actions()[:, 1].tolist(), [1., -1.])
        rivals.load(snapshots[::-1], 1)
        rivals.advance(run, ~run)
        self.assertFalse(rivals.profile_ready(1, labels))
        self.assertEqual(actions()[:, 1].tolist(), [1., -1.])
        rivals.advance(run, torch.tensor([True, False]))
        self.assertTrue(rivals.profile_ready(1, labels))
        self.assertEqual(actions()[:, 1].tolist(), [-1., -1.])
        rivals.load(snapshots, 2)
        self.assertEqual(rivals.version, 1)
        rivals.advance(run, run)
        self.assertEqual(actions()[:, 1].tolist(), [-1., 1.])
        x[..., 13] = 0.
        self.assertEqual(actions()[:, 0].sign().tolist(), [-1., 1.])
        rivals.load(snapshots, 2)
        self.assertEqual(rivals.version, 2)
        self.assertFalse(rivals.profile_ready(2, labels))
        rivals.advance(run, run)
        rivals.load((snapshots[0], snapshots[0]), 3)
        self.assertTrue((rivals.active != rivals.target).all())
        self.assertTrue(rivals.profile_ready(3, labels))


@skipUnless(LIBRARY.is_file() and torch.cuda.is_available() and available(HOME / "sparring/nexto"),
            "Verified local Nexto and native CUDA required")
class Native(TestCase):
    def test_transfers_wait_for_full_games_with_live_nexto_rebinding(self):
        current = model("cuda")
        frozen = freeze(current, 0)
        league = League(current, frozen, frozen, fields=40, window=16, seed=490)
        self.addCleanup(league.close)
        mode = 2
        def run():
            result = league.train(current, mode, 0)
            self.assertEqual(result["decisions"], mode*sum(s["ticks"] for s in result["measures"].values()))
            for k, line in result["opponents"].items():
                self.assertEqual(result["measures"][k]["touches"],
                                 line["touches" if k == "self" else "touchesFor"])
            return result
        first = run()
        game = league.graphs[mode].game
        viewer = game.viewer
        # Queue a transfer, leaving every opening in progress.
        league.mixes[mode] = dict(self=35, champion=30, nexto=30, history=5)
        self.assertEqual(run()["actual"], first["actual"])
        moving = (game.target != game.active).nonzero().flatten()
        self.assertEqual(moving.numel(), 2)
        def expire(fields):
            # Expire just the selected games via the normal overtime terminal.
            game.clock.kickoff[fields] = False
            game.clock.overtime[fields] = True
            game.clock.extra[fields] = 4499
            game.clock.left[fields] = 0
        expire(moving[:1])
        partial = run()
        self.assertEqual(partial["opponents"]["self"]["games"], 1)
        self.assertEqual(partial["actual"]["nexto"], 27.5)
        self.assertEqual(partial["decisions"], 56*mode*16-15*mode)
        expire(moving[1:])
        self.assertEqual(run()["actual"], league.mixes[mode])
        pool = game.sparring
        self.assertTrue((game.active[pool.fields] == 2).all())
        self.assertTrue((pool.view.fields == pool.fields).all())
        self.assertTrue((pool.view.order.view(-1, mode*2)[:, 0] == pool.seats).all())
        self.assertTrue((pool.seats//(mode*2) == pool.fields).all())
        # A field now switches to an earlier Norm. Nexto remains in charge
        # until its own game concludes and its last goal is attributed.
        league.mixes[mode] = dict(self=35, champion=30, nexto=25, history=10)
        run()
        moving = (game.target != game.active).nonzero().flatten()
        expire(moving)
        last = run()
        self.assertEqual(last["opponents"]["nexto"]["games"], 2)
        self.assertEqual(last["actual"], league.mixes[mode])
        changed = torch.isin(game.fixed.fields, moving)
        self.assertEqual(int(changed.sum()), 2)
        self.assertTrue((game.fixed.active[changed] >= 2).all())
        self.assertEqual(game.viewer, viewer)

    def test_graph_persists_when_modes_rotate_and_trains_only_norm(self):
        current = model("cuda")
        # The first 1v1 window can legitimately contain only timed launches
        # if every driver accepts. Give the fixture both raw and timed starts
        # instead of depending on a random rejection to test fine inputs.
        current.launches[::2, 1:] = 0.
        champion = freeze(current, 0)
        older = freeze(model(sign=-1.), 1)
        league = League(current, champion, older, fields=40, window=16, seed=324,
                        passes=2, reduce_noise=True)
        try:
            home = Path(self.enterContext(TemporaryDirectory()))
            (home / "match").mkdir()
            self.assertIsNone(watch(home, 1234, 0))
            def viewer(update):
                # Refresh the lease after graph compilation, just as a live viewer does.
                (home / "match/brain-training-watch").touch()
                return watch(home, 1234, update)
            league.viewer = viewer
            league.steering_since = -128
            league.actor.anchor_weight = 0.
            for wave, mode in enumerate((1, 2, 1, 3)):
                result = league.train(current, mode, wave)
                self.assertEqual(result["updates"], 1)
                self.assertEqual(result["decisions"], 56*mode*16)
                self.assertEqual(result["retentionSamples"], 0)
                self.assertEqual(result["moveUpdates"], 1)
                game = league.graphs[mode].game
                packet = json.loads((home / "match/brain-training.json").read_bytes())
                self.assertEqual((packet["mode"], packet["leagueUpdate"], packet["generation"]),
                                 (mode, wave, 1234+wave))
                field, side, seat = game.viewer
                self.assertTrue(game.categories[1, field])
                self.assertEqual(packet["rival"], "Champion")
                self.assertEqual(int(game.learners[seat]), 2*mode*field+side*mode)
                self.assertEqual([f["tick"] for f in packet["frames"]], list(range(16)))
                b = league.graphs[mode].batch
                self.assertIn(result["epochs"], (1, 2))
                self.assertTrue(b.quiet.any())
                self.assertFalse((b.quiet & (~b.learner | (b.opponent != 1) | b.trial)).any())
                self.assertTrue(((b.opponent == 1) & b.learner & ~b.quiet).any())
                self.assertLessEqual(result["transfer"]["commands"], 2*result["decisions"])
                torch.testing.assert_close(b.reward, b.credits.sum(-1))
                observed = b.credits[b.learner]
                ticks, total = result["netIdleTicks"]
                self.assertEqual(ticks, int((observed[:, KEYS.index("netIdle")] < 0).sum()))
                self.assertLessEqual(ticks, total)
                self.assertLessEqual(total, result["decisions"])
                for i, key in enumerate(KEYS):
                    row = result["rewardTotals"][key]
                    self.assertAlmostEqual(row["earned"], float(observed[:, i].relu().sum()), places=4)
                    self.assertAlmostEqual(row["cost"], float((-observed[:, i]).relu().sum()), places=4)
                self.assertNotIn("turnExamples", result)
                self.assertEqual(result["parentKL"], 0.)
                self.assertAlmostEqual(result["nextoPolicyRowsPct"], 100.*10/56, places=4)
                self.assertTrue((b.opponent[:, seat] == 1).all())
                self.assertTrue(packet["precision"])
                self.assertTrue(packet["contactCredit"])
                self.assertGreater(result["fineDecisions"], 0)
                self.assertEqual(result["fineDecisions"], int(b.mid_active.sum()))
                self.assertEqual(result["boostUsage"]["commands"], 2*result["boostUsage"]["decisions"])
                self.assertTrue((b.boost_end >= 0).all() and (b.boost_end <= 100.).all())
                self.assertTrue((b.burn | (b.credits[..., KEYS.index("boostWaste")] == 0.)).all())
                self.assertFalse((b.mid_active & (~b.policy | ~b.learner)).any())
                self.assertTrue((b.mid_x[..., 193] == 1.).all())
                torch.testing.assert_close(b.mid_x[..., -17:-9], b.executed)
                for frame in packet["frames"]:
                    tick = frame["tick"]
                    self.assertEqual(frame["cars"][0][0], side)
                    self.assertEqual(len(frame["cars"]), 2*mode)
                    self.assertEqual(frame["action"], b.executed[tick, seat].tolist())
                    self.assertEqual(frame["boost"], dict(mid=int(b.mid_executed[tick, seat, 6]),
                        burn=bool(b.burn[tick, seat]), pickup=round(float(b.pickup[tick, seat]), 3),
                        end=round(float(b.boost_end[tick, seat]), 3)))
                    self.assertAlmostEqual(frame["reward"], float(b.reward[tick, seat]), delta=.00001)
                    self.assertAlmostEqual(sum(frame["credits"]), frame["reward"], delta=.00003)
                    self.assertEqual(len(frame["credits"]), len(KEYS))
                    torch.testing.assert_close(torch.tensor(frame["credits"]), b.credits[tick, seat].cpu(),
                                               atol=.000001, rtol=0.)
                    self.assertEqual(len(frame["inputs"]), INPUTS)
                    self.assertTrue(0 < len(frame["path"]) <= 15)
                self.assertFalse(sum(s["games"] for s in result["opponents"].values()))
                ticks = game.clock.paused + 4500-game.clock.left
                self.assertTrue((ticks == (32 if wave == 2 else 16)).all())
                for key, value in league.actor.parent.state_dict().items():
                    torch.testing.assert_close(value.cpu(), champion["model"][key])
        finally:
            league.close()
