"""CPU-only checks of match accounting, checkpoints and champion handoff."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

import league_exam as exam
import league_live
import league_train as league
from league_schedule import DEFAULT, MEASURES
from academy_workers import GIB
from competitive_checks import freeze
from competitive_train import _state
from match_freedom import DirectLearner, INPUTS
from match_moves import SPAWNS, STEPS, Strategy
from match_retention import LENGTH, Retention
from match_train import LAN_WORKERS


ACADEMY = dict(run=2, generation=721, count=84)


def wave(mode, *, accepted=True, finished=True):
    rivals = league.empty_modes()[str(mode)]
    rivals["self"].update(goals=mode, touches=mode*2)
    rivals["nexto"].update(goalsAgainst=4, touchesAgainst=9)
    if finished:
        rivals["self"].update(games=1, overtimes=1, draws=1)
        rivals["nexto"].update(games=1, losses=1)
        rivals["history"].update(games=1, wins=1, goalsFor=3)
    measures = {k: dict.fromkeys(MEASURES, 0) for k in DEFAULT}
    measures["nexto"]["ticks"] = 100
    return dict(mode=mode, opponents=rivals, actual=DEFAULT.copy(), measures=measures,
                updates=int(accepted), decisions=100*mode,
                rawDecisions=90*mode, moveChosen=10*mode, launchChosen=5*mode,
                moveOffered=20*mode, moveUpdates=int(accepted), seconds=.5, fieldSeconds=1024.,
                kl=.0002, moveKl=.0001)


def step(network, optimizer):
    optimizer.zero_grad()
    sum(p.sum() for p in network.parameters()).backward()
    optimizer.step()


class FakeLeague:
    """Change both real networks while leaving the frozen test untouched."""
    def __init__(self, model):
        self.actor = SimpleNamespace(optimizer=model.optimizer)
        self.set_opponents = Mock()

    def train(self, model, mode, update):
        step(model.model, self.actor.optimizer)
        step(model.strategy.model, model.strategy.optimizer)
        return wave(mode)


class Benchmarks(TestCase):
    def test_frozen_probes_share_existing_workers_and_preserve_reference_points(self):
        from concurrent.futures import Future
        from league_benchmarks import Benchmarks
        pool = Mock()
        calls = {}
        def submit(lane, fn, args):
            update = args[0]["update"]
            self.assertLess(lane, 2)
            calls[update] = Future()
            return calls[update]
        pool.submit_slice.side_effect = submit
        bench = Benchmarks(pool)
        r = dict(championUpdate=1, drivingSince=3)
        packets = [dict(update=i) for i in (1, 2, 3, 3)]
        bench.start(r, packets, 2)
        bench.poll(r)
        self.assertNotIn("fundamentals", r)
        for i in (3, 1, 2):
            calls[i].set_result((1, dict(update=i)))
            bench.poll(r)
        bench.start(r, packets, 2)
        self.assertEqual(pool.submit_slice.call_count, 3)
        self.assertEqual(r["fundamentals"], packets[:3])
        for i in range(4, 64):
            bench.start(r, [dict(update=i)], 1)
            calls[i].set_result((1, dict(update=i)))
            bench.poll(r)
        self.assertEqual(len(r["fundamentals"]), 50)
        self.assertEqual([row["update"] for row in r["fundamentals"][:2]], [1, 3])
        self.assertFalse(bench.pending or bench.attempted)

    def test_broken_diagnostic_does_not_change_the_champion(self):
        from concurrent.futures import Future
        from league_benchmarks import Benchmarks
        failed = Future()
        failed.set_exception(ValueError("broken diagnostic"))
        pool = Mock()
        pool.submit_slice.return_value = failed
        bench = Benchmarks(pool)
        r = dict(championUpdate=0, drivingSince=1)
        bench.start(r, [dict(update=4)], 1)
        bench.poll(r)
        self.assertEqual(r["championUpdate"], 0)
        self.assertNotIn("fundamentals", r)
        self.assertIn("Update 4", r["benchmarkError"])


class Counting(TestCase):
    def test_only_finished_matches_unlock_tests_and_rejected_steps_keep_match_stats(self):
        r = league.new_report(42, 9, ACADEMY)
        r["nextExam"] = 3
        for mode in (1, 2, 3):
            league.record(r, wave(mode, finished=mode != 3))
        self.assertFalse(league.exam_due(r))
        for mode in (1, 2, 3):
            league.record(r, wave(mode, accepted=mode != 1))
        self.assertTrue(league.exam_due(r))
        self.assertEqual((r["waves"], r["updates"], r["rejected"]), (6, 5, 1))
        self.assertEqual((r["decisions"], r["rawDecisions"], r["fieldSeconds"]), (1200, 1080, 6144))
        self.assertEqual(r["modes"]["1"]["nexto"]["losses"], 2)
        self.assertEqual(r["modes"]["3"]["nexto"]["losses"], 1)
        self.assertEqual(r["modes"]["3"]["nexto"]["goalsAgainst"], 8)
        self.assertEqual(r["modes"]["3"]["self"]["goals"], 6)
        self.assertNotIn("wins", r["modes"]["3"]["self"])

    def test_invalid_modes_rivals_and_scores_fail_closed(self):
        missing = wave(1)
        del missing["opponents"]["history"]
        bad = wave(1)
        bad["opponents"]["nexto"]["draws"] = 1
        for result in (wave(3), missing, bad, dict(wave(1), updates=2)):
            r = league.new_report(42, 9, ACADEMY)
            with self.assertRaises(ValueError):
                league.record(r, result)
            self.assertEqual(r, league.new_report(42, 9, ACADEMY))

    def test_post_cuda_capacity_accounts_for_existing_workers_and_lan(self):
        pool = SimpleNamespace(workers=12, lanes=[])
        with patch("academy_workers._private", return_value=GIB), \
                patch("academy_workers._available", return_value=(32*GIB, 16*GIB)):
            self.assertEqual(league.available_workers(pool, False), 4)
            pool.lanes = [None]*3
            self.assertEqual(league.available_workers(pool, False), 7)
            pool.lanes = [None]*12
            self.assertEqual(league.available_workers(pool, True), LAN_WORKERS)
            self.assertEqual(league.available_workers(pool, False), 12)
            with patch("os.cpu_count", return_value=16):
                self.assertEqual(league.available_workers(pool, False, replay=True), 8)
                self.assertEqual(league.available_workers(pool, True, replay=True), min(8, LAN_WORKERS))


class Checkpoints(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        t = self.trainer = league.Training(self.home)
        t.folder.mkdir(parents=True)
        (self.home/"match").mkdir()
        model = DirectLearner("cpu")
        model.strategy = Strategy("cpu")
        model.launches = torch.zeros(len(SPAWNS), STEPS, 8).numpy()
        model.launches[:, 0, 0] = 1.
        model.memory = Retention()
        step(model.model, model.optimizer)
        model.steps = 1
        base = dict(academy=ACADEMY, stage=7, generation=128,
                    freedom=dict(autonomous=dict(ready=True, updates=1)))
        torch.save(dict(report=base, independent=dict(autonomous=_state(model), foundation={})),
                   self.home/"match/training.pt")
        # The retired drill candidate is eligible for history only.
        with torch.no_grad():
            model.model[0].weight.fill_(.75)
        prior = freeze(model, 22)
        torch.save(dict(prior, generation=128, academy=ACADEMY, competitiveUpdates=22),
                   t.root/"candidate.pt")
        t.initialise("cpu", ACADEMY)
        self.attach(t)

    def attach(self, t):
        t.report["fields"] = 120
        t.gpu = FakeLeague(t.model)
        t.pool = SimpleNamespace(workers=2, lanes=[None, None])
        t.examiner = Mock(future=None)
        t.examiner.poll.return_value = False

    def test_only_compatible_drill_candidate_enters_history(self):
        t = self.trainer
        self.assertFalse((t.model.model[0].weight == .75).all())
        self.assertTrue((t.history[0]["model"]["0.weight"] == .75).all())
        self.assertIsNone(t.report["historyUpdate"])
        self.assertEqual(t.report["historyAcademyUpdate"], 22)
        old = league.load(t.root/"candidate.pt")
        torch.save(dict(old, generation=2), t.root/"candidate.pt")
        fresh = league.Training(self.home)
        fresh.initialise("cpu", ACADEMY)
        self.assertIs(fresh.history[0], fresh.champion)
        self.assertEqual(fresh.report["historyUpdate"], 0)

    def test_original_checkpoint_adds_fresh_practice_evidence_only(self):
        t = self.trainer
        t.advance()
        t.checkpoint()
        saved = league.load(t.path)
        del saved["schedule"]
        torch.save(saved, t.path)
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        self.assertEqual(u.report, t.report)
        self.assertEqual(u.schedule.targets(), {mode:DEFAULT for mode in (1, 2, 3)})
        self.assertEqual(u.schedule.report()["1"]["sample"]["nexto"]["ticks"], 0)
        torch.testing.assert_close(u.model.model[0].weight, t.model.model[0].weight)

    def test_legacy_driver_starts_jump_practice_without_losing_frozen_progress(self):
        from tests.league.neural_league_jumps_test import play
        t = self.trainer
        t.advance()
        t.checkpoint()
        old = league.load(t.path)
        del old["jumps"], old["report"]["jumpPracticeSince"], old["report"]["jumpPractice"]
        torch.save(old, t.path)
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        self.assertEqual(u.report["jumpPracticeSince"], 1)
        self.assertEqual(u.report["jumpPractice"]["takeoffs"], 0)
        self.attach(u)
        u.jumps.collect(play())
        u.advance()
        u.checkpoint()
        v = league.Training(self.home)
        v.resume("cpu", ACADEMY)
        self.assertEqual(v.report["jumpPracticeSince"], 1)
        self.assertEqual(v.report["jumpPractice"]["useful"], 1)
        self.assertEqual(v.report["championUpdate"], t.report["championUpdate"])
        torch.testing.assert_close(v.jumps.state(), u.jumps.state())

    def test_legacy_checkpoint_starts_new_reward_ledger_and_keeps_it_on_resume(self):
        t = self.trainer
        t.advance()
        t.checkpoint()
        old = league.load(t.path)
        for key in ("rewardsSince", "offenseSince", "netIdleSince", "rewardTotals"):
            old["report"].pop(key)
        torch.save(old, t.path)
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        self.attach(u)
        self.assertEqual(u.report["rewardsSince"], 1)
        self.assertEqual(u.report["offenseSince"], 1)
        self.assertEqual(u.report["netIdleSince"], 1)
        self.assertEqual(u.report["rewardTotals"]["team"], dict(earned=0., cost=0.))
        totals = dict(team=dict(earned=6., cost=5.), demo=dict(earned=.05, cost=.10))
        with patch.object(u.gpu, "train", return_value=dict(wave(2), rewardTotals=totals)):
            u.advance()
        u.checkpoint()
        v = league.Training(self.home)
        v.resume("cpu", ACADEMY)
        self.assertEqual(v.report["rewardsSince"], 1)
        self.assertEqual(v.report["updates"], 2)
        for key, row in totals.items():
            self.assertEqual(v.report["rewardTotals"][key], row)

    def test_offense_upgrade_keeps_prior_ledger_and_uses_distinct_baseline(self):
        from league_rewards import OFFENSE, KEYS
        t = self.trainer
        t.advance()
        t.checkpoint()
        old = league.load(t.path)
        original = old["report"]
        del original["offenseSince"]
        del original["netIdleSince"]
        for key in OFFENSE+("netIdle",):
            del original["rewardTotals"][key]
        original["rewardTotals"]["team"]["earned"] = 78.
        torch.save(old, t.path)
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        self.attach(u)
        self.assertEqual(tuple(u.report["rewardTotals"]), KEYS)
        self.assertEqual(u.report["rewardTotals"]["team"]["earned"], 78.)
        self.assertEqual(u.report["rewardTotals"]["shot"]["earned"], 0.)
        with patch.object(u.gpu, "train", return_value=dict(wave(2),
                          rewardTotals={"shot": dict(earned=.15, cost=0.)})):
            u.advance()
        u.checkpoint()
        v = league.Training(self.home)
        v.resume("cpu", ACADEMY)
        self.assertEqual(v.report["rewardTotals"]["shot"]["earned"], .15)
        self.assertEqual((v.report["rewardsSince"], v.report["offenseSince"], v.report["updates"]), (0, 1, 2))

    def test_idle_upgrade_separates_baseline_and_keeps_all_other_credits(self):
        t = self.trainer
        t.advance()
        t.checkpoint()
        old = league.load(t.path)
        original = old["report"]
        del original["netIdleSince"], original["rewardTotals"]["netIdle"]
        original["rewardTotals"]["assist"]["earned"] = 1.60
        torch.save(old, t.path)
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        self.attach(u)
        self.assertEqual(u.report["netIdleSince"], 1)
        self.assertEqual(u.report["rewardTotals"]["netIdle"], dict(earned=0., cost=0.))
        with patch.object(u.gpu, "train", return_value=dict(wave(2),
                          netIdleTicks=(15, 1200),
                          rewardTotals={"netIdle": dict(earned=0., cost=.015)})):
            u.advance()
        u.checkpoint()
        v = league.Training(self.home)
        v.resume("cpu", ACADEMY)
        self.assertEqual(v.report["rewardTotals"]["netIdle"]["cost"], .015)
        self.assertEqual(v.report["netIdleWindow"], dict(waves=1, ticks=15, decisions=1200, hz=15))
        self.assertGreater(v.report["hostMemory"]["limitMiB"], 0)
        v.idle.extend([(0, 100)]*64)
        v.idle_report()
        self.assertEqual(v.report["netIdleWindow"], dict(waves=64, ticks=0, decisions=6400, hz=15))
        self.assertEqual(v.report["rewardTotals"]["assist"]["earned"], 1.60)
        self.assertEqual((v.report["offenseSince"], v.report["netIdleSince"], v.report["updates"]), (0, 1, 2))

    def test_direct_rate_reaches_optimizer_and_survives_resume_without_changing_selector(self):
        t = self.trainer
        t.report["explorationState"]["rate"] = 3
        league.league_exploration.initialize(t.report)
        selector = t.model.strategy.optimizer.param_groups[0]["lr"]
        t.advance()
        self.assertEqual(t.gpu.actor.optimizer.param_groups[0]["lr"], 1.5e-5)
        self.assertEqual(t.model.strategy.optimizer.param_groups[0]["lr"], selector)
        t.checkpoint()
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        self.assertEqual(u.report["learningRate"], 1.5e-5)
        self.assertEqual(u.model.optimizer.param_groups[0]["lr"], 1.5e-5)
        self.assertEqual(u.report["outcomeSince"], 0)

    def test_two_pass_budget_splits_direct_rate_after_steering_warmup(self):
        t = self.trainer
        t.report["maxPasses"] = 2
        selector = t.model.strategy.optimizer.param_groups[0]["lr"]
        t.advance()
        self.assertEqual(t.gpu.actor.optimizer.param_groups[0]["lr"], t.report["learningRate"])
        with patch.object(league.league_exploration, "STEERING_UPDATES", 1):
            t.advance()
        self.assertEqual(t.gpu.actor.optimizer.param_groups[0]["lr"], t.report["learningRate"]/2)
        self.assertEqual(t.model.strategy.optimizer.param_groups[0]["lr"], selector)

    def test_steering_practice_resumes_without_repeating_the_intensive_period(self):
        t = self.trainer
        t.advance()
        t.checkpoint()
        old = league.load(t.path)
        for name in ("steeringSince","steeringSteps","routeTests","routeExamples","turnExamples"):
            old["report"].pop(name)
        torch.save(old, t.path)
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        first = u.report["steeringSince"]
        self.assertEqual(first, 1)
        self.attach(u)
        with patch.object(u.gpu, "train", return_value=dict(wave(2), steeringSteps=5,
                          turnExamples=512, routeTests=28, routeExamples=9)):
            u.advance()
        u.checkpoint()
        v = league.Training(self.home)
        v.resume("cpu", ACADEMY)
        self.assertEqual(v.report["steeringSince"], first)
        self.assertEqual(v.report["updates"], first+1)
        self.assertEqual([v.report[k] for k in ("steeringSteps","turnExamples","routeTests","routeExamples")],
                         [5,512,28,9])

    def test_upgrade_preserves_legacy_logits_and_does_not_clear_new_learning_on_resume(self):
        from competitive_checks import driver
        t = self.trainer
        self.assertFalse(driver(t.champion).precision)
        self.assertTrue(driver(freeze(t.model, 0)).precision)
        x = torch.randn(7, INPUTS)
        legacy = x.clone()
        legacy[:, 113:197] = 0.
        first = t.model.model[0]
        original = t.champion["model"]["0.weight"]
        self.assertTrue(original[:, 113:197].any())
        torch.testing.assert_close(first(x), torch.nn.functional.linear(legacy, original, first.bias))
        moments = t.model.optimizer.state[first.weight]
        self.assertFalse(moments["exp_avg"][:, 113:197].any())
        self.assertTrue(moments["exp_avg"][:, :113].any())
        t.advance()
        t.checkpoint()
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        self.assertTrue(u.model.precision)
        self.assertTrue(u.model.model[0].weight[:, 113:197].any())
        torch.testing.assert_close(u.model.model[0].weight, first.weight)
        torch.testing.assert_close(u.champion["model"]["0.weight"], original)

    def test_gpu_field_count_uses_headroom_on_each_resume(self):
        status = self.home/"academy/status.json"
        status.parent.mkdir()
        status.write_text("{}", encoding="utf-8")
        self.trainer.checkpoint()
        with patch("league_train.academy_complete", return_value=True), \
                patch("neural_sparring.available", return_value=True), \
                patch("match_skills.Skills.validate", return_value=ACADEMY), \
                patch("match_train._pool_capacity", return_value=2), \
                patch("academy_workers.SimulationPool", return_value=Mock(workers=2)), \
                patch("league_exam.Examiner"), patch("gpu_fields.LIBRARY"), \
                patch("gpu_fields._load"), patch("gpu_league.League") as create, \
                patch("torch.set_num_threads"), patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.get_device_name", return_value="Stub"), \
                patch("torch.cuda.mem_get_info") as capacity:
            for free, count in ((10, 120), (8, 80), (5, 40), (4, 0)):
                capacity.return_value = free*GIB, 16*GIB
                t = league.Training(self.home)
                resume = t.resume
                t.resume = lambda device, academy: resume("cpu", academy)
                create.reset_mock()
                if not count:
                    with self.assertRaises(MemoryError):
                        t.open()
                    create.assert_not_called()
                    continue
                t.open()
                self.assertEqual(create.call_args.kwargs["fields"], count)
                self.assertTrue(create.call_args.kwargs["reduce_noise"])
                self.assertEqual(create.call_args.kwargs["passes"], league.PASSES)
                self.assertEqual(t.report["duelFocusSince"], 0)
                self.assertEqual(t.report["fields"], count)

    def test_duel_rotation_and_pass_history_continue_after_checkpoint(self):
        from league_transfer import KEYS
        t = self.trainer
        t.advance()
        league.league_modes.configure(t.report)
        t.report.update(passSince=1, optimizationPasses=0, maxPasses=2)
        for mode in (1, 2, 1):
            observed = dict.fromkeys(KEYS, 0)
            observed.update(commands=50, sampledJump=1, jumpAgreement=49,
                            boostAgreement=50, slideAgreement=50)
            with patch.object(t.gpu, "train", return_value=dict(wave(mode), epochs=2, transfer=observed)):
                t.advance()
        self.assertEqual(t.report["updates"], 4)
        self.assertEqual(t.report["optimizationPasses"], 6)
        self.assertEqual(t.report["transfer"]["1"]["commands"], 100)
        t.checkpoint()
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        league.league_modes.configure(u.report)
        self.assertEqual(u.report, t.report)
        self.assertEqual(league.league_modes.next_mode(u.report), 3)

    def test_checkpoint_retains_test_driver_draw_and_partial_results_while_learning(self):
        t = self.trainer
        t.report["nextExam"] = 3
        with patch("match_train._lan_playing", return_value=False):
            for _ in range(4):
                t.advance()
            t.test["scores"][0] = (4, 1)
            t.examiner.poll.return_value = True
            t.advance()
        self.assertEqual(t.report["updates"], 5)
        self.assertEqual(t.report["exam"]["candidateUpdate"], 3)
        self.assertEqual(t.report["exam"]["completed"], 1)
        # An evolving movement library belongs to the live learner only.
        t.model.memory.admit("autonomous", "shot", torch.zeros(LENGTH, INPUTS).half().numpy(),
                             torch.ones(LENGTH, 8).numpy())
        t.checkpoint()
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        self.assertEqual(u.model.steps, 6)
        self.assertEqual(u.schedule.rows, t.schedule.rows)
        self.assertEqual(u.schedule.report()["1"]["sample"]["nexto"]["ticks"], 200)
        self.assertEqual(u.model.memory.accepted, 1)
        self.assertEqual(len(u.test["candidate"]["moves"][1]), 0)
        self.assertEqual(u.test["scores"], {0: (4, 1)})
        self.assertEqual(u.test["seed"], t.test["seed"])
        self.assertEqual(u.model.optimizer.state_dict()["state"][0]["step"].item(), 6)
        self.assertEqual(u.model.strategy.optimizer.state_dict()["state"][0]["step"].item(), 5)
        candidate = u.test["candidate"]["model"]["0.weight"]
        torch.testing.assert_close(candidate, t.test["candidate"]["model"]["0.weight"])
        self.assertFalse(torch.equal(candidate, u.model.model[0].weight))
        self.assertFalse(torch.equal(candidate, u.champion["model"]["0.weight"]))
        self.assertEqual(league.load(t.folder/"candidate.pt")["leagueUpdate"], 5)
        altered = league.load(t.path)
        altered["test"]["candidate"]["update"] = 6
        torch.save(altered, t.path)
        with self.assertRaisesRegex(ValueError, "different update"):
            league.Training(self.home).resume("cpu", ACADEMY)

    def assessment(self, passed):
        t = self.trainer
        t.advance()
        tested = freeze(t.model, t.report["updates"])
        t.report["comparisons"] += 1
        t.test = exam.begin(tested, t.champion, seed=54321)
        # Another GPU step completes before the frozen copy finishes.
        t.examiner.future = object()
        t.advance()
        t.test["scores"] = {i: ((3, 0) if passed and p == "headToHead" else (0, 2))
                            for i, (*_, p) in enumerate(exam._plan(t.test["seed"], passed))}
        t.test["done"] = True
        result = exam.summary(t.test)
        self.assertEqual(result["promote"], passed)
        t.finish_exam(result)

    def test_only_tested_copy_promotes_rejections_keep_champion_and_rotate_history(self):
        t = self.trainer
        t.export_champion()
        self.assessment(True)
        self.assertEqual(t.champion["update"], 1)
        self.assertEqual(t.history[-1]["update"], 0)
        self.assertEqual(t.report["updates"], 2)
        self.assertEqual(league.load(t.folder/"champion.pt")["leagueUpdate"], 1)
        self.assertEqual(league.load(t.folder/"candidate.pt")["leagueUpdate"], 2)
        initial_lan = (t.folder/league_live.FILE).read_bytes()
        for _ in range(12):
            self.assessment(False)
        self.assertEqual((t.folder/league_live.FILE).read_bytes(), initial_lan)
        with patch("match_skills.Skills") as skills:
            skills.return_value.rows = {"run": [ACADEMY["run"]], "generation": [ACADEMY["generation"]]}
            generation, update, exported = league_live.load(self.home, 128)
        self.assertEqual((generation, update), (128, 1))
        self.assertTrue(exported.precision)
        self.assertTrue((exported.weights[0] == t.champion["model"]["0.weight"].numpy()).all())
        self.assertEqual(len(t.history), 8)
        self.assertEqual(len(t.report["examHistory"]), 12)
        self.assertEqual(t.report["promotions"], 1)
        self.assertEqual(t.history[-1]["update"], 25)
        self.assertEqual(t.report["nextExam"], 25+league.EXAM_GAP)
        self.assertIsNone(t.test)
        self.assertFalse(t.report["lastExam"]["promote"])
        self.assertEqual({p.stem for p in (t.folder/"champions").glob("*.pt")}, {"0", "1"})
        self.assertEqual(t.gpu.set_opponents.call_count, 13)
        self.assertIs(t.gpu.set_opponents.call_args.args[0], t.champion)
        self.assertIs(t.gpu.set_opponents.call_args.args[1], t.history[t.index])
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        self.assertEqual(u.champion["update"], 1)
        self.assertEqual(u.index, t.index)
        self.assertEqual(u.report["historyUpdate"], t.history[t.index]["update"])

    def test_incomplete_or_mismatched_results_cannot_promote(self):
        t = self.trainer
        t.test = exam.begin(freeze(t.model, 1), t.champion, seed=9)
        stats = exam.summary(t.test)
        for change in (dict(promote=True), dict(completed=exam.TOTAL, promote=True, candidateUpdate=2)):
            with self.assertRaises(ValueError):
                t.finish_exam(dict(stats, **change))
        t.gpu.set_opponents.assert_not_called()
        self.assertEqual(t.champion["update"], 0)

    def test_confirmation_save_resume_and_specialist_outliving_history(self):
        t = self.trainer
        t.advance()
        t.test = exam.begin(freeze(t.model, 1), t.champion, seed=11)
        t.report["comparisons"] = 1
        t.report["exam"] = exam.summary(t.test)
        t.examiner.poll.return_value = True
        for i, (*_, pairing) in enumerate(exam._plan(11)):
            t.test["scores"][i] = (2, 0) if pairing == "headToHead" else (1, 4)
            if pairing == "candidateNexto":
                t.test["evidence"][i] = (5, 10, 3, 1, 2, 20, 0)
        t.poll()
        self.assertEqual(t.report["exam"]["phase"], "confirmation")
        self.assertEqual(t.report["exam"]["initial"]["headToHead"]["wins"], 24)
        self.assertFalse(t.report["strengthHistory"])
        self.assertFalse(t.records.snapshots)
        # poll commits this boundary immediately, before the next periodic save.
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        self.attach(u)
        self.trainer = u
        self.assertEqual(u.test["scores"], t.test["scores"])
        self.assertEqual(u.test["evidence"], t.test["evidence"])
        for i in range(exam.TOTAL, exam.CONFIRMED):
            u.test["scores"][i] = (0, 4)
        u.test["done"] = True
        u.finish_exam(exam.summary(u.test))
        self.assertEqual(u.report["championUpdate"], 0)
        self.assertEqual(u.report["strengthHistory"][0]["headToHead"]["games"], 24)
        self.assertEqual(u.report["strengthHistory"][0]["headToHead"]["wins"], 24)
        self.assertEqual(u.report["skillRecords"]["3"]["kickoffs"]["update"], 1)
        for _ in range(9):
            self.assessment(False)
        self.assertNotIn(1, [s["update"] for s in u.history])
        v = league.Training(self.home)
        v.resume("cpu", ACADEMY)
        self.assertEqual(v.report["skillRecords"], u.report["skillRecords"])
        self.assertEqual(v.records.snapshots[0]["update"], 1)
        self.assertEqual(v.report["historyUpdate"], u.report["historyUpdate"])
        torch.testing.assert_close(v.records.snapshots[0]["model"]["0.weight"],
                                   t.test["candidate"]["model"]["0.weight"])

    def test_practice_memory_persists_and_champion_windows_reset_independently(self):
        from tests.league.neural_league_play_memory_test import play, run
        t = self.trainer
        t.advance()
        t.checkpoint()
        old = league.load(t.path)
        for name in ("practiceProfiles", "playMemory"):
            del old[name], old["report"][name]
        torch.save(old, t.path)
        t.resume("cpu", ACADEMY)
        self.attach(t)
        self.assertEqual(t.report["playMemory"]["since"], 1)
        run(t.play_memory, play(), 1)
        for ready in (False, True):
            mode = 1 + t.report["waves"] % 3
            result = wave(mode)
            result["profileReady"] = ready
            result["measures"]["champion"].update(ticks=100, shots=5, conversions=2)
            with patch.object(t.gpu, "train", return_value=result):
                t.advance()
            data = t.report["practiceProfiles"][str(mode)]
            self.assertEqual(data["waves"], int(ready))
            self.assertEqual(data["skills"]["finishing"]["hits"], 2*int(ready))
        t.checkpoint()
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        self.assertEqual(u.report["practiceProfiles"], t.report["practiceProfiles"])
        self.assertEqual(u.report["playMemory"], t.report["playMemory"])
        self.assertEqual(u.report["playMemory"]["modes"]["2"]["shot"]["fromUpdate"], 1)
        self.assessment(False)
        self.assertEqual(t.report["practiceProfiles"]["3"]["waves"], 1)
        self.assessment(True)
        self.assertEqual(t.report["practiceProfiles"]["3"]["waves"], 0)
        self.assertEqual(t.report["playMemory"], u.report["playMemory"])

    def test_fuel_counts_start_fresh_then_resume_in_a_bounded_window(self):
        from league_fuel import KEYS
        t = self.trainer
        t.advance()
        t.checkpoint()
        old = league.load(t.path)
        del old["fuel"], old["report"]["boostSince"], old["report"]["boostUsage"]
        del old["report"]["rewardTotals"]["boostWaste"]
        torch.save(old, t.path)
        t.resume("cpu", ACADEMY)
        self.attach(t)
        self.assertEqual(t.report["boostSince"], 1)
        self.assertEqual(t.report["boostUsage"], {})
        data = dict.fromkeys(KEYS, 0)
        data.update(decisions=10, empty=5, low=6, commands=20)
        with patch.object(t.gpu, "train", return_value=dict(wave(2), boostUsage=data,
                          rewardTotals={"boostWaste":dict(earned=0., cost=.001)})):
            t.advance()
        t.checkpoint()
        u = league.Training(self.home)
        u.resume("cpu", ACADEMY)
        self.assertEqual(u.report["boostUsage"], {"2":dict(data,waves=1)})
        self.assertEqual(u.report["rewardTotals"]["boostWaste"]["cost"], .001)
        u.fuel[2].extend([dict(data,empty=1)]*65)
        u.boost_report()
        self.assertEqual(u.report["boostUsage"]["2"]["empty"], 64)
