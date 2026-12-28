"""Small CPU batches and completed futures for the direct driver's training lifecycle."""
from collections import Counter, defaultdict
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Controls
from match_autonomy import Autonomy, FADE, advantage
from match_freedom import Direct, INPUTS, sample
from match_independent import Independent
from match_learn import network
from match_policy import BASE_WIDTH, N


def completed(**result):
    job = Future()
    job.set_result(result)
    return job


def label(assisted=False):
    x = np.zeros(INPUTS, np.float32)
    x[10:12] = 1.  # has boost, on the ground
    if assisted:
        x[13] = x[26] = x[BASE_WIDTH-N] = x[-8] = 1.
    return x, Controls(.5, -.25, jump=True), .8


def prime(driver):
    with patch("match_autonomy.PRIME", 6):
        driver.learn([dict(bootstrap=[label()]*7)], [], [])


def training(actor, n=10):
    rng = np.random.default_rng(13)
    state = label(not isinstance(actor, Direct))[0]
    path = [(sample(actor, state, rng)[1], .01*i, i == n-1) for i in range(n)]
    return completed(counts=dict(games=1, decisions=n, draws=1), paths=[path],
                     rival="self" if isinstance(actor, Direct) else "standard",
                     source="retry" if isinstance(actor, Direct) else "varied",
                     lessons=[label(True)]*3, mistakes=[], discoveries=[])


def name(actor):
    return "direct" if isinstance(actor, Direct) else "reference" if actor is None else "candidate"


class AutonomyTraining(TestCase):
    def test_legacy_and_partial_checkpoints_preserve_foundation_but_recollect_examples(self):
        model = network()
        report = dict(generation=97)
        original = Independent(report, model)
        saved = original.state()
        del saved["autonomous"], report["freedom"]["autonomous"]
        report["generation"] = 120
        resumed = Independent(report, model, saved)
        direct = resumed.autonomy
        self.assertEqual(direct.report["started"], 120)
        self.assertEqual(resumed.report["foundationGeneration"], 97)
        self.assertIsNone(direct.challenger())
        self.assertEqual(direct.practice(self.fail, None, None, 121, True), [])
        direct.learn([dict(bootstrap=[label()]*2)], [], [])
        self.assertEqual(direct.report["initialExamples"], 2)
        self.assertIsNone(resumed.state()["autonomous"])
        restored = Independent(deepcopy(report), model, resumed.state())
        self.assertEqual(restored.autonomy.report["initialExamples"], 0)
        self.assertFalse(restored.autonomy.examples)
        jobs = restored.practice(lambda *a: a[4], 121, standard=object())
        self.assertTrue(all(j.bootstrap for j in jobs))
        prime(restored.autonomy)
        self.assertTrue(restored.autonomy.report["ready"])
        self.assertFalse(restored.autonomy.examples)
        self.assertEqual(restored.autonomy.report["prime"]["lessonSamples"], 6)
        self.assertIsNone(restored.autonomy.challenger())
        jobs = restored.practice(lambda *a: a[4], 122, standard=object())
        self.assertFalse(any(j.bootstrap for j in jobs))
        self.assertNotIsInstance(restored.published(), Direct)
        invalid = dict(generation=122, freedom=deepcopy(restored.report))
        invalid["freedom"]["autonomous"]["selected"] = True
        with self.assertRaises(ValueError):
            Independent(invalid, model, restored.state())

    def test_direct_fields_expand_and_only_train_against_frozen_opponents(self):
        player = Independent(dict(generation=20), network())
        driver, standard = player.autonomy, object()
        prime(driver)
        replay = SimpleNamespace(cars=range(4), side=1)
        seeds = set()
        def submit(reference, actor, mode, side, exercise, seed, seconds, training):
            self.assertNotIn(seed, seeds)
            seeds.add(seed)
            self.assertIs(reference, player.reference)
            self.assertTrue(training)
            self.assertIsInstance(actor, Direct)
            self.assertFalse(exercise.bootstrap)
            self.assertIs(exercise.weights, {"self": actor, "standard": standard}.get(exercise.rival))
            self.assertEqual(seconds, 8 if exercise.rival == "Nexto" else 12)
            self.assertIn(mode, (1, 2, 3))
            if exercise.source != "varied":
                self.assertEqual((exercise.source, mode, side), ("replay", 2, 1))
                self.assertIs(exercise.start, replay)
            return exercise
        for step in (0, 1, FADE//2, FADE, FADE+1):
            driver.learner.steps = step
            driver.positions[:] = [("replay", replay)]
            jobs = driver.practice(submit, player.reference, standard, 21+step, True)
            rivals = Counter(j.rival for j in jobs)
            self.assertEqual(rivals["self"], 1+int(step >= FADE//2))
            self.assertEqual(rivals["Nexto"], int(step % 4 == 0))
            self.assertTrue(rivals["protected"] and rivals["standard"])
            self.assertEqual(rivals["standard"]+rivals["protected"], 2+int(step >= FADE))
            self.assertEqual(sum(j.source == "replay" for j in jobs), 1)
        player.practice(lambda *a: seeds.add(a[5]), 30, standard=standard)
        self.assertFalse(driver.positions)
        driver.learner.steps = 0
        self.assertNotIn("Nexto", [j.rival for j in driver.practice(submit, player.reference, standard, 31, False)])

    def test_alternating_lan_and_retry_are_not_starved_by_replays(self):
        driver = Autonomy("cpu", {}, 7)
        prime(driver)
        scene = SimpleNamespace(cars=range(4), side=0)
        sources = set()
        for step in range(24):
            driver.learner.steps = step
            driver.positions[:] = [("replay", scene), ("lan" if step % 2 else "retry", scene)]
            sources.update(driver.practice(lambda *a: a[4].source, None, object(), 8+step, False))
        self.assertEqual(sources, {"varied", "lan", "retry", "replay"})

    @patch("match_autonomy.FADE", 2)
    def test_distinct_ppo_trajectories_and_finite_scrubbed_lessons_across_resume(self):
        model = network()
        report = dict(generation=10)
        player = Independent(report, model)
        prime(player.autonomy)
        for step, strength in enumerate((1., .5, 0., 0.)):
            driver = player.autonomy
            jobs = [training(driver.learner.export(), 11)]
            with patch.object(driver.learner, "update", wraps=driver.learner.update) as update:
                self.assertFalse(player.learn([training(player.learner.export(), 7)], jobs))
            rows = update.call_args.kwargs["lessons"]
            self.assertEqual(update.call_args.kwargs["imitation"], strength)
            self.assertEqual(bool(rows), bool(strength))
            for x, command, weight in rows:
                self.assertFalse(x[-8:].any() or x[BASE_WIDTH-N:BASE_WIDTH].any())
                self.assertEqual(x[26], 1.)  # keep observed kickoff rank
                self.assertEqual((command, weight), label()[1:])
            report["generation"] += 1
            self.assertEqual(driver.report["totals"]["decisions"], 11*(step+1))
            self.assertEqual(player.report["totals"]["decisions"], 7*(step+1))
            self.assertEqual(driver.report["rivals"]["self"], step+1)
            self.assertEqual(driver.report["sources"]["retry"], step+1)
            self.assertEqual(player.report["exchange"]["retryGames"], 0)
            self.assertIsInstance(driver.challenger(), Direct)
            if step == 1:
                state = player.state()
                self.assertEqual(set(state["autonomous"]), {"steps", "version", "model", "optimizer"})
                player = Independent(report, model, state)
                for a, b in zip(player.autonomy.challenger().weights, driver.challenger().weights, strict=True):
                    np.testing.assert_array_equal(a, b)
                with self.assertRaises(ValueError):
                    Independent(deepcopy(report), model, dict(state, autonomous=None))
                state["autonomous"]["steps"] += 1
                with self.assertRaises(ValueError):
                    Independent(deepcopy(report), model, state)
        self.assertEqual(player.autonomy.report["exampleUses"], 3)
        self.assertGreater(player.report["exchange"]["lessonUses"], 3)
        self.assertFalse(player.autonomy.examples)

    def test_incomplete_games_and_wrong_actor_never_update_the_direct_driver(self):
        player = Independent(dict(generation=7), network())
        driver = player.autonomy
        prime(driver)
        wrong = training(player.learner.export())
        with self.assertRaises(ValueError):
            driver.learn([], [wrong], [])
        mismatch = training(driver.learner.export())
        mismatch.result()["counts"]["decisions"] -= 1
        with self.assertRaises(ValueError):
            driver.learn([], [mismatch], [])
        self.assertIsNone(driver.challenger())
        self.assertFalse(any(driver.report["totals"].values()))
        with self.assertRaises(ValueError):
            Autonomy("cpu", {}, 7, driver.state())


class DriverSelection(TestCase):
    def setUp(self):
        self.player = Independent(dict(generation=80), network())
        self.calls = defaultdict(list)
        self.winner = "direct"

    def submit(self, reference, actor, mode, side, start, seed, seconds, training):
        self.assertIs(reference, self.player.reference)
        self.assertFalse(training)
        self.calls[name(actor)].append((mode, side, start, seed, seconds))
        win = int(name(actor) == self.winner)
        return completed(counts=dict(games=1, wins=win, draws=1-win, goalsFor=win))

    def ready(self):
        driver = self.player.autonomy
        prime(driver)
        driver.learn([], [training(driver.learner.export())], [])

    def test_held_out_kickoffs_require_consequences_and_consistent_failures_to_block_switch(self):
        self.ready()
        def opening(home, reference, actor, mode, side, start, seed, seconds, train, *, kickoff_test):
            self.assertTrue(kickoff_test)
            self.assertEqual((start, seconds, train), ("kickoff", 6, False))
            self.assertIs(reference, self.player.reference)
            self.calls[name(actor)].append((mode, side, seed))
            missed = int(name(actor) == "direct")
            return dict(paths=[], kickoffs=dict(games=1, losses=missed, unanswered=missed, neutral=1-missed))
        with patch("match_free_play.play", opening):
            self.player.compare_kickoffs(Path(), 81)
        self.assertEqual(self.calls["candidate"], self.calls["reference"])
        self.assertEqual(self.calls["candidate"], self.calls["direct"])
        self.assertEqual({(m, s) for m, s, _ in self.calls["direct"]},
                         {(m, s) for m in (1, 2, 3) for s in (0, 1)})
        self.assertEqual(len({seed for _, _, seed in self.calls["direct"]}), 3)
        self.assertFalse(self.player.matches)
        self.assertEqual(self.player.report["kickoffs"]["direct"]["losses"], 6)
        self.calls.clear()
        self.player.compare(self.submit, 81)
        self.player.select_driver(self.submit, 81)
        report = self.player.autonomy.report
        self.assertTrue(report["selection"]["kickoffRegression"])
        self.assertFalse(report["selected"])
        # Unanswered challenges alone may reflect deliberate back passes.
        self.player.report["kickoffs"]["direct"].update(losses=1, neutral=5)
        self.player.select_driver(self.submit, 81)
        self.assertTrue(report["selected"])
        self.assertNotIn("kickoffRegression", report["selection"])

    def test_training_rotates_real_opponents_and_does_not_consume_held_out_seeds(self):
        self.ready()
        slots = defaultdict(list)
        def submit(reference, actor, mode, side, start, seed, seconds, train):
            self.assertTrue(train)
            if start.rival == "Nexto":
                slots[name(actor)].append((mode, start.start == "kickoff", seed))
        for step in range(24):
            self.player.autonomy.learner.steps = step
            self.player.autonomy.practice(submit, self.player.reference, object(), 81+step, True)
            self.player.practice(submit, 81+step, standard=object(), nexto=True)
        for driver, n in (("direct", 6), ("candidate", 12)):
            self.assertEqual(len(slots[driver]), n)
            self.assertEqual(Counter((m, start) for m, start, _ in slots[driver]),
                             {(m, k): n//6 for m in (1, 2, 3) for k in (True, False)})
            self.assertTrue(all(seed < 1 << 124 for _, _, seed in slots[driver]))

    def test_nexto_excludes_history_missing_the_third_driver_and_pairs_both_colors(self):
        def play(case, reference, actor, *, home):
            self.assertIs(reference, self.player.reference)
            self.calls[name(actor)].append(case)
            return dict(windows=1, draws=1, touches=1), {}
        with patch("match_learner_probe.play", play):
            self.player.compare_nexto(Path(), 80)
            self.ready()
            self.calls.clear()
            self.player.compare_nexto(Path(), 81)
        self.assertEqual(self.calls["direct"], self.calls["candidate"])
        self.assertEqual(self.calls["direct"], self.calls["reference"])
        self.assertEqual({c.side for c in self.calls["direct"]}, {0, 1})
        result = self.player.report["nexto"]
        self.assertEqual(result["modes"], [2])
        for key in self.calls:
            self.assertEqual((result[key]["games"], result[key]["touches"]), (2, 2))
        self.player.compare(self.submit, 81)
        self.player.select_driver(self.submit, 81)
        self.assertEqual(self.player.autonomy.report["selection"]["starts"], 8)
        self.assertEqual(self.player.autonomy.learner.steps, 1)
        self.assertEqual(self.player.learner.steps, 0)

    def test_switch_either_direction_only_on_concordant_confirmation_with_fresh_seeds(self):
        self.ready()
        for generation, screen, check, selected in ((81, "direct", "candidate", False),
                                                     (82, "direct", "direct", True),
                                                     (83, "candidate", None, True),
                                                     (84, "candidate", "candidate", False)):
            self.calls.clear()
            self.winner = screen
            self.player.compare(self.submit, generation)
            self.assertEqual(self.calls["direct"], self.calls["candidate"])
            self.assertEqual(self.calls["direct"], self.calls["reference"])
            initial = {j[3] for j in self.calls["direct"]}
            self.assertEqual(len(initial), 3)
            self.calls.clear()
            self.winner = check
            self.player.select_driver(self.submit, generation)
            self.assertEqual(self.calls["direct"], self.calls["candidate"])
            self.assertFalse(self.calls["reference"])
            seeds = {j[3] for j in self.calls["direct"]}
            self.assertEqual(len(seeds), 6)
            self.assertTrue(initial.isdisjoint(seeds))
            self.assertEqual(Counter(j[:2] for j in self.calls["direct"]),
                             {(mode, side): 2 for mode in (1, 2, 3) for side in (0, 1)})
            self.assertEqual(self.player.autonomy.report["selected"], selected)
            self.assertEqual(isinstance(self.player.published(), Direct), selected)
            if generation == 82:
                checkpoint = dict(generation=generation, freedom=deepcopy(self.player.report))
                self.player = Independent(checkpoint, network(), self.player.state())
                self.assertIsInstance(self.player.published(), Direct)
        self.assertEqual(self.player.autonomy.report["switchedAt"], 84)

    def test_draws_and_stale_assessments_cannot_promote_and_match_result_outranks_score(self):
        self.ready()
        self.winner = None
        self.player.compare(self.submit, 81)
        self.player.select_driver(self.fail, 81)
        self.assertEqual(self.player.autonomy.report["selection"]["screen"], 0)
        self.winner = "direct"
        self.player.compare(self.submit, 82)
        self.player.select_driver(self.fail, 83)
        with self.assertRaises(ValueError):
            self.player.select_driver(lambda *a: completed(counts=dict(games=1)), 82)
        self.assertFalse(self.player.autonomy.report["selected"])
        draw = dict(wins=0, losses=0, goalsFor=0, goalsAgainst=0)
        self.assertEqual(advantage(dict(draw, wins=1, goalsAgainst=4), draw), 1)
        self.assertEqual(advantage(dict(draw, goalsAgainst=1), draw), -1)
