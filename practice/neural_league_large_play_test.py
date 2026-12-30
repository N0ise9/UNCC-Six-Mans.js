"""Persistent regulation, replay overlap and isolated champion handoff."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
from types import SimpleNamespace

import torch

from gpu_fields import LIBRARY
from gpu_match import SECONDS, HZ
from league_large_lessons import LargeStudent
from league_large_play import Regulation, GROUP, HANDOVER, SEATS, schedule, block
from league_rewards import KEYS
from neural_league_design_sim_fast_test import scenes
import league_large_train as training


@skipUnless(torch.cuda.is_available() and LIBRARY.is_file(), "Native CUDA physics required")
class LongGames(TestCase):
    @torch.no_grad()
    def test_regulation_and_overtime_goals_pay_once_on_both_teams(self):
        torch.manual_seed(817)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            game = Regulation(2, LargeStudent("cuda"), 817, seats=16)
            self.addCleanup(game.close)
            state, _ = scenes(2, 4, 46)
            state[:, :9] = state[0, :9].clone()
            state[1::2, 1:6:3].neg_()
            game.f.load_device(state, 817)
            game.timer.kickoff.zero_()
            game.timer.overtime[2:] = True
            game.timer.last_ball.copy_(game.f.ball)
            game.x.copy_(game.observe())
            credits, rewards, pickups = [], [], []
            for _ in range(6):
                game.graph.replay()
                rewards.append(game.output.earned.view(4, 4).clone())
                credits.append(game.reward.credits.clone())
                pickups.append(game.events[..., 3].clone())
            ledger = torch.stack(credits)
            torch.testing.assert_close(torch.stack(rewards), ledger.sum(-1))
            expected = state.new_tensor([[6., -5.], [-5., 6.], [8., -7.], [-7., 8.]])
            shared = ledger[..., 0]
            torch.testing.assert_close(shared.sum(0), expected.repeat_interleave(2, 1))
            self.assertTrue((shared.count_nonzero(0) == 1).all())
            # Some seats drive over pads at midfield while the ball rolls in.
            # Only a verified pickup can earn a positive individual reward.
            self.assertEqual(game.totals[0].item(), 0)
            personal = ledger.clone()
            pickup = personal[..., KEYS.index("pickup")]
            safe = expected.repeat_interleave(2, 1) > 0
            torch.testing.assert_close(pickup, .00005*torch.stack(pickups)*safe)
            pickup.zero_()
            self.assertFalse((personal[..., 1:] > 0.).any())
            stream.synchronize()

    @torch.no_grad()
    def test_graph_replay_preserves_clock_credit_history_and_matches_real_steps(self):
        torch.manual_seed(203)
        student = LargeStudent("cuda")
        caller = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            slow = Regulation(2, student, 31415, seats=16, capture=False)
            self.addCleanup(slow.close)
            fast = Regulation(2, student, 31415, seats=16)
            self.addCleanup(fast.close)
            for game in (slow, fast):
                game.timer.kickoff.zero_()
                game.timer.left.fill_(100)
            for i in range(2):
                rng = torch.cuda.get_rng_state()
                a, left, events = slow.play(5, None)
                final = torch.cuda.get_rng_state()
                torch.cuda.set_rng_state(rng)
                b, right, observed = fast.play(5, None)
                self.assertTrue(torch.equal(final, torch.cuda.get_rng_state()))
                self.assertEqual(events, observed)
                self.assertTrue(torch.equal(left, right))
                self.assertTrue((fast.timer.left == 95-5*i).all())
                self.assertFalse(torch.equal(b[0].a, b[1].a))
                self.assertEqual(int(b[0].past[0, :, -1].sum()), 5*i)
                for x, y in zip(a, b, strict=True):
                    for key in x._fields:
                        torch.testing.assert_close(getattr(x, key), getattr(y, key), rtol=0, atol=0)
            fast.timer.overtime.fill_(True)
            fast.timer.extra.fill_(SECONDS*HZ-1)
            rows, _, observed = fast.play(2, None)
            self.assertEqual(observed[5:], [4, 4])
            self.assertTrue(rows[0].terminal.all())
            self.assertFalse(rows[1].terminal.any())
            self.assertFalse(rows[1].past.any())
            self.assertTrue((fast.timer.left == SECONDS*HZ).all())
            stream.synchronize()


class PlanningSchedule(TestCase):
    def test_each_starting_remainder_keeps_the_full_practice_mix(self):
        for remainder in range(GROUP):
            pending, matches = remainder, 0
            blocks = []
            for replay in range(21):
                kind = block(replay, pending)
                mode, pending = schedule(pending, matches, False)
                if mode:
                    self.assertIsNone(kind)
                    self.assertEqual(mode, 1+matches%3)
                    matches += 1
                if kind:
                    blocks.append(kind)
            self.assertEqual((matches, pending), (7, remainder))
            self.assertEqual(blocks.count("alternatives"), 4)
            self.assertEqual(blocks.count("targeted"), 2)

    def test_rehearsals_alternate_air_with_timing_and_revisit_all_buttons(self):
        # Perfect jumping, no boost starts or false positives, and weak slides.
        counts = [[10, 10, 10], [0, 12, 0], [1, 9, 7]]
        choices = [training.rehearsal_focus(i, counts) for i in range(18)]
        self.assertEqual(choices[::2], ["air"]*9)
        self.assertEqual(choices[1:4:2], ["boost"]*2)
        self.assertEqual(choices[5::6], ["jump", "boost", "handbrake"])


class Review(TestCase):
    def test_equal_regulation_budget_even_at_resume_or_missing_handover(self):
        for missing in (set(), {3, 7, 35}, set(range(40))):
            pending, batches, handovers = 0, 0, 0
            for i in range(40):
                mode, pending = schedule(pending, batches,
                                         (i+1)%HANDOVER == 0 and i not in missing)
                if mode == 0:
                    handovers += 1
                elif mode is not None:
                    self.assertEqual(mode, 1+batches%3)
                    batches += 1
                self.assertLess(pending, GROUP)
                self.assertEqual((batches*GROUP + pending)*SEATS, (i+1-handovers)*192)
            self.assertEqual(handovers, 10-len(set(range(3,40,4)) & missing))

    def setUp(self):
        home = Path(self.enterContext(TemporaryDirectory()))
        t = self.t = training.LargeTraining(home, 1)
        for subdir in ("competitive", "match", "academy"):
            (home/subdir).mkdir()
            (home/subdir/"enabled").touch()
        t.folder.mkdir()
        (t.folder/"design.enabled").touch()
        self.assertTrue(t.stopped())
        (t.folder/training.ENABLED).touch()
        self.assertFalse(t.stopped())
        self.enterContext(patch.object(t, "save"))
        self.enterContext(patch.object(t, "publish"))
        t.students = {"large": SimpleNamespace(model="learning")}
        t.teacher = SimpleNamespace(driver="previous")
        t.template = t.champion = {"update": 91}
        t.ledger, t.test = [], None
        t.s = dict(incumbent="large", large=True, stage="practice", simStats=dict(optimized=255),
                   trained=384, validation=1, offset=200, reference=115, champion=91, cycle=1, reviews=7)
        t.rows = {"large": {}}
        self.enterContext(patch.object(training.check, "drills", return_value={}))
        self.enterContext(patch.object(training.check, "freeze", side_effect=lambda name, update, *_:
                                dict(update=update, name=name, handoff=dict(latencyMs=.4))))

    def test_reference_comparison_is_not_a_promotion_and_does_not_reset_new_learning(self):
        t = self.t
        t.begin_assessment()
        self.assertEqual(t.trial["candidate"]["update"], 584)
        self.assertEqual(t.trial["reference"]["name"], "previous")
        t.trial["scores"] = dict.fromkeys(range(12), (2, 0))
        t.s.update(games=12, trained=444, waves=60)
        t.assess()
        self.assertEqual(t.test["candidate"]["update"], 584)
        self.assertEqual(t.test["champion"]["update"], 91)
        self.assertEqual(t.s["planned"], 72)
        t.test["scores"] = dict.fromkeys(range(72), (0, 1))
        t.test["done"] = True
        with patch.object(t, "promote") as promote:
            t.confirmation()
            promote.assert_not_called()
        self.assertEqual(t.s["champion"], 91)
        self.assertEqual(t.s["stage"], "practice")
        self.assertEqual(t.s["waves"], 60)
        self.assertEqual(t.s["target"], training.BLOCK)
        self.assertEqual(t.s["trained"], 444)
        self.assertEqual(list(t.students), ["large"])

    def test_rejects_missing_reinforcement_and_validation(self):
        t = self.t
        for count, valid in ((0, 1), (10, 0)):
            t.s.update(simStats={"optimized": count}, validation=valid)
            with self.assertRaises(RuntimeError):
                t.begin_assessment()
