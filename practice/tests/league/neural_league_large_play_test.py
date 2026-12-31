"""Persistent regulation, replay overlap and isolated champion handoff."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
from types import SimpleNamespace

import torch

from gpu_fields import LIBRARY
from gpu_match import SECONDS, HZ
from league_brain import MatchFeed, Trace
from league_large_lessons import LargeStudent
from league_large_play import Regulation, GROUP, HANDOVER, SEATS, schedule, block
from league_rewards import KEYS
from tests.league.neural_league_design_sim_fast_test import scenes
import league_large_train as training


@skipUnless(torch.cuda.is_available() and LIBRARY.is_file(), "Native CUDA physics required")
class LongGames(TestCase):
    @torch.no_grad()
    def test_brain_follows_goals_and_shows_the_overtime_winner_before_reset(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), patch("league_brain.save_snapshot") as save:
            game = Regulation(2, LargeStudent("cuda"), 817, seats=16)
            self.addCleanup(game.close)
            state, _ = scenes(2, 4, 46)
            feed = MatchFeed()
            viewer = Trace(Path("."), 55, 123)

            def launch(extra, scene):
                game.f.load_device(state, 817)
                game.timer.scores.zero_()
                game.timer.kickoff.zero_()
                game.timer.left.fill_(0 if extra else 500)
                game.timer.overtime.fill_(extra)
                game.timer.last_ball.copy_(game.f.ball)
                game.x.copy_(game.observe())
                trace = feed.select(viewer, 2, game.timer, scene)
                rows, _, _ = game.play(8, trace)
                feed.advance(trace)
                self.assertEqual(len(rows), 8)
                return save.call_args.args[1]

            regulation = launch(False, 0)
            self.assertEqual(len(regulation["frames"]), 8)
            self.assertEqual(regulation["frames"][0]["score"], [0, 0])
            self.assertEqual(regulation["frames"][-1]["score"], [1, 0])
            self.assertFalse(regulation["match"]["done"])
            self.assertFalse(any(f["overtime"] for f in regulation["frames"]))
            # Load a tied sudden-death position in a new clip. The same
            # goal now ends the game and the simulator immediately resets.
            overtime = launch(True, 3)
            self.assertGreater(overtime["match"]["id"], regulation["match"]["id"])
            self.assertEqual(overtime["match"], dict(id=overtime["match"]["id"],
                                                     start=0, done=True, score=[1, 0]))
            self.assertLess(len(overtime["frames"]), 8)
            self.assertTrue(all(f["overtime"] for f in overtime["frames"]))
            self.assertEqual(overtime["frames"][-1]["score"], [0, 0])
            self.assertFalse(game.f.scores[0].any())
            self.assertFalse(feed.clips)

            # The next three ordinary training windows publish one clip.
            # Check every visible ball position against the simulator.
            game.restart()
            save.reset_mock()
            balls = []
            for i in range(3):
                viewer.update += 9
                trace = feed.select(viewer, 2, game.timer, 6+3*i, exploring=game.exploring)
                game.play(96, trace)
                feed.advance(trace)
                balls.extend(torch.stack(trace.states)[:,2:8].round().int().tolist())
                self.assertEqual(save.call_count, int(i == 2))
            packet = save.call_args.args[1]
            self.assertEqual([v["ball"] for v in packet["frames"]], balls[-15*HZ:])
            self.assertEqual([v["leagueUpdate"] for v in packet["frames"]], [132]*33+[141]*96+[150]*96)
            self.assertEqual([v["tick"] for v in packet["frames"]], list(range(225)))
            self.assertFalse(feed.clips)
            stream.synchronize()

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
                low = game.output.x[:, 10].view(4, 4) < .3
                pickups.append(game.events[..., 3].clamp(0., 60.)*low)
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
            torch.testing.assert_close(pickup, .000025*torch.stack(pickups)*safe)
            torch.testing.assert_close(game.reward_tally[0, :-1], ledger.relu().sum((0, 1, 2)))
            torch.testing.assert_close(game.reward_tally[1, :-1], (-ledger).relu().sum((0, 1, 2)))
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
                self.assertEqual(fast.reward_sample, slow.reward_sample)
                self.assertEqual(fast.reward_sample[0][-1], sum(int(r.active.sum()) for r in b))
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
    def test_simultaneous_clips_keep_each_seat_and_expire_without_splicing(self):
        clock = SimpleNamespace(left=torch.tensor([170, 230, 300]))
        viewer = Trace(Path("."), 19, 70)
        feed = MatchFeed()
        preview = feed.select(viewer, 1, clock, 0)
        self.assertIsNone(preview.clip)
        preview.match["done"] = False
        preview.states = [None]*96
        feed.advance(preview)

        def submit(trace, score, final, done=False):
            trace.match.update(done=done, score=final)
            trace.states = [None]*96
            packet = dict(match=trace.match.copy(), leagueUpdate=trace.update,
                          frames=[dict(score=score, source=trace.size, value=i) for i in range(96)])
            result = trace.clip.collect(packet)
            feed.advance(trace)
            return result

        first = feed.select(viewer, 3, clock, 27, exploring=2)
        self.assertEqual((first.field, first.side, first.car), (1, 1, 3))
        self.assertIsNone(submit(first, [0,0], [1,0]))
        other = feed.select(viewer, 1, clock, 28)
        self.assertIsNone(submit(other, [0,0], [0,1]))
        clock.left[0] = 300
        viewer.update += 9
        following = feed.select(viewer, 3, clock, 30)
        self.assertEqual(following.seat, first.seat)
        self.assertEqual(following.match, dict(id=first.match["id"], start=96))
        self.assertIsNone(submit(following, [1,0], [1,0]))
        viewer.update += 9
        packet = submit(feed.select(viewer, 3, clock, 33), [1,0], [2,0])
        self.assertEqual(packet["match"], dict(id=first.match["id"], start=63, score=[2,0], done=False))
        self.assertEqual([v["value"] for v in packet["frames"]], (list(range(96))*3)[-225:])
        self.assertTrue(all(v["source"] == 3 for v in packet["frames"]))
        self.assertEqual([v["leagueUpdate"] for v in packet["frames"]], [70]*33+[79]*96+[88]*96)
        self.assertEqual(list(feed.clips), [1])
        self.assertIsNone(feed.select(None, 2, clock, 34))
        self.assertFalse(feed.clips)
        back = feed.select(viewer, 1, clock, 35)
        self.assertGreater(back.match["id"], other.match["id"])
        self.assertIsNone(back.clip)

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

    def test_only_direct_games_decide_and_overlap_does_not_reset(self):
        t = self.t
        t.begin_assessment()
        training.check.freeze.assert_called_once()
        self.assertIsNone(t.trial)
        self.assertEqual(t.s["stage"], "confirmation")
        self.assertEqual(t.test["candidate"]["update"], 584)
        self.assertEqual(t.test["champion"]["update"], 91)
        self.assertEqual(t.s["planned"], 24)
        t.s.update(trained=444, waves=60)
        t.test["scores"] = dict.fromkeys(range(24), (0, 1))
        t.test.update(done=True, activeSeconds=137.75)
        with patch.object(t, "promote") as promote:
            t.confirmation()
            row, = t.s["championHistory"]
            self.assertEqual((row["candidateUpdate"], row["championUpdate"], row["phase"]), (584, 91, "screen"))
            self.assertEqual(row["activeSeconds"], 137)
            self.assertFalse(row["promote"])
            self.assertEqual(row["headToHead"]["losses"], 24)
            self.assertEqual(row["reason"], t.s["lastDecision"])
            self.assertEqual(t.s["planned"], 12)
            self.assertEqual(t.s["stage"], "assessment")
            self.assertEqual(t.trial["candidate"]["update"], 584)
            self.assertEqual(t.rows["large"]["match"]["losses"], 24)
            t.trial["scores"] = dict.fromkeys(range(12), (2, 0))
            t.trial["done"] = True
            t.assess()
            promote.assert_not_called()
        self.assertEqual(t.s["nexto"]["wins"], 12)
        self.assertEqual(t.s["championHistory"], [row])
        self.assertEqual(t.rows["large"]["match"]["losses"], 24)
        self.assertEqual(t.s["champion"], 91)
        self.assertEqual(t.s["stage"], "practice")
        self.assertEqual(t.s["waves"], 60)
        self.assertEqual(t.s["target"], training.BLOCK)
        self.assertEqual(t.s["trained"], 444)
        self.assertEqual(list(t.students), ["large"])

    def test_promotion_published_before_nexto_and_never_reversed(self):
        t = self.t
        t.begin_assessment()
        t.test.update(scores=dict.fromkeys(range(72), (1, 0)), done=True)
        with patch.object(t, "promote") as promote:
            t.confirmation()
            promote.assert_called_once()
            self.assertEqual(t.s["champion"], 584)
            self.assertEqual(t.s["challengedChampion"], 91)
            decision = t.s["lastDecision"]
            history = t.s.pop("championHistory")
            t.trial["scores"] = dict.fromkeys(range(7), (0, 12))
            t.restore_review()
            self.assertEqual(t.s["championHistory"], history)
            row, = history
            self.assertTrue(row["promote"])
            self.assertEqual((row["championUpdate"], row["headToHead"]["wins"]), (91, 72))
            self.assertEqual(t.s["nexto"]["losses"], 7)
            t.trial.update(scores=dict.fromkeys(range(12), (0, 12)), done=True)
            t.assess()
            promote.assert_called_once()
        self.assertEqual(t.s["lastDecision"], decision)
        self.assertEqual(t.s["champion"], 584)
        self.assertEqual(t.s["nexto"]["losses"], 12)
        self.assertEqual(t.s["reviews"], 8)
        self.assertIsNone(t.ledger[-1]["benchmark"]["promote"])

    def test_missing_nexto_does_not_block_progress(self):
        t = self.t
        t.begin_assessment()
        t.test.update(scores=dict.fromkeys(range(24), (0, 1)), done=True)
        t.confirmation()
        t.assess()
        self.assertTrue(t.s["nextoUnavailable"])
        self.assertEqual(t.s["stage"], "practice")
        t.begin_assessment()
        self.assertFalse(t.s["nextoUnavailable"])
        self.assertIsNone(t.s["nexto"])

    def test_old_residual_round_skips_to_original_frozen_challenger(self):
        t = self.t
        t.s.update(stage="assessment", candidate=584, parallel=True, waves=67, comparison={"games":1})
        t.trial = dict(seed=5, candidate={"update":584}, reference=t.teacher.driver, scores={2:(1, 2)})
        t.restore_review()
        self.assertEqual(t.s["stage"], "confirmation")
        self.assertNotIn("comparison", t.s)
        self.assertEqual(t.s["games"], 0)
        self.assertEqual(t.test["candidate"]["update"], 584)
        self.assertEqual(t.ledger[0]["retiredResidual"]["scores"], {2:(1, 2)})
        self.assertEqual(t.s["waves"], 67)

    def test_mixed_checkpoint_keeps_games_on_resume_without_double_counting(self):
        t = self.t
        t.s.update(stage="confirmation", candidate=584, parallel=True, trained=455, waves=71)
        t.trial = None
        t.test = training.league_exam.begin(dict(update=584), t.champion, seed=41)
        t.test["scores"] = dict.fromkeys(range(72), (1, 0))
        t.test["scores"][72] = (1, 2)
        t.restore_review()
        self.assertEqual((t.s["games"], t.s["planned"]), (25, 72))
        self.assertEqual(t.rows["large"]["match"]["losses"], 1)
        self.assertEqual(t.s["waves"], 71)
        self.assertEqual(len(t.ledger[0]["retiredMixed"]["scores"]), 73)
        t.restore_review()
        self.assertEqual(len(t.ledger), 1)
        t.test.update(scores=dict.fromkeys(range(72), (1, 0)), done=True)
        with patch.object(t, "promote"):
            t.confirmation()
        self.assertTrue(t.trial["done"])
        self.assertNotIn("activeSeconds", t.s["championHistory"][0])
        t.assess()
        self.assertEqual(t.s["nexto"]["wins"], 12)
        self.assertEqual(t.s["trained"], 455)

    def test_history_is_five_completed_checks_and_excludes_mixed_timers_and_private_details(self):
        exam = training.league_exam
        ledger = []
        for update in range(100, 106):
            state = exam.begin(dict(update=update), self.t.champion, seed=41)
            state.update(scores=dict.fromkeys(range(exam.TOTAL), (0, 1)), done=True, activeSeconds=982)
            report = exam.summary(state)
            report["headToHead"]["private"] = "omit"
            ledger.extend([dict(confirmation=report), dict(benchmark=report)])
        for extra in (dict(completed=71), dict(promote=None), dict(kind="nexto"),
                      dict(headToHead=dict(report["headToHead"], draws=2))):
            ledger.append(dict(confirmation=dict(report, candidateUpdate=106, **extra)))
        rows = training.champion_history(ledger)
        self.assertEqual([row["candidateUpdate"] for row in rows], [105, 104, 103, 102, 101])
        for row in rows:
            self.assertEqual(set(row), {"candidateUpdate", "championUpdate", "phase", "headToHead", "reason", "promote"})
            self.assertEqual(row["headToHead"], dict(games=24, wins=0, draws=0, losses=24, goalsFor=0, goalsAgainst=24))

    def test_rejects_missing_reinforcement_and_validation(self):
        t = self.t
        for count, valid in ((0, 1), (10, 0)):
            t.s.update(simStats={"optimized": count}, validation=valid)
            with self.assertRaises(RuntimeError):
                t.begin_assessment()
