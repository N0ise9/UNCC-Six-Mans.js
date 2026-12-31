"""Regulation scheduling, attribution across updates and rehearsal budgets."""
from collections import Counter
from concurrent.futures import Future
from copy import deepcopy
import pickle
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from match_competition import Competition, RIVALS, TARGET, _check, _record_game, _row
from match_freedom import INPUTS, OUTPUTS, Path, _batch
from match_self_review import Attempt, Scene
from simulation import Simulation


def ready(game):
    f = Future()
    f.set_result(game)
    return f


def data(mode, side, rival, offset, done):
    steps = 2250
    score = (2, 1) if done else (1, 0)
    return dict(complete=done, firstTick=offset, mode=mode, side=side, rival=rival, source="regulation",
                paths=[[("record", 0., done)]*steps for _ in range(mode)],
                regulation=dict(seconds=300, ticks=steps+offset, overtimeTicks=0, kickoffs=1, capped=False),
                remaining=0. if done else 150., overtime=False, score=score, touches=10, reviews=[],
                counts=dict(decisions=mode*steps, games=int(done)))


class Fields:
    lanes = 2
    reserved = 4

    def __init__(self):
        self.games = {}
        self.starts = []

    def submit(self, slot, start, actor):
        if start is not None:
            if slot in self.games:
                raise AssertionError("Unfinished match reset")
            _, _, mode, side, exercise, seed, _ = start
            self.starts.append((slot, mode, side, exercise.rival, seed, exercise.weights, actor))
            self.games[slot] = (mode, side, exercise.rival, actor)
            return ready(data(mode, side, exercise.rival, 0, False))
        mode, side, rival, earlier = self.games.pop(slot)
        if earlier is actor:
            raise AssertionError("Stale actor")
        return ready(data(mode, side, rival, 2250, True))


def driver():
    return SimpleNamespace(export=object)


def trainer(report=None):
    return SimpleNamespace(report={} if report is None else report, reference=object(),
                           learner=driver(), autonomy=SimpleNamespace(learner=driver()))


class Games(TestCase):
    def test_attacking_retries_use_the_existing_budget_and_count_only_the_learners_shot(self):
        scene = Simulation(111, 1)
        scene.reset("attack")
        attempt = Attempt("attack", Scene.capture(scene, scene.neural_frame(0)), "self")
        league = Competition(trainer(), Fields(), 90)
        league.banks["autonomous"].add([attempt], 90, league.report["review"])
        for generation, shot in ((91, 0), (92, 1)):
            league.start(None, object(), generation, True, lambda: None)
            def retry(reference, actor, mode, side, exercise, seed, seconds, train):
                self.assertIs(exercise.start, attempt.scene)
                self.assertEqual((mode, seconds, exercise.source), (1, 8, "retry"))
                return ready(dict(counts=dict(decisions=120, openTouches=1, shots=shot),
                                  events=[(13, 0, "shot")] if shot else []))
            _, batch = league.finish(retry, lambda: None)
            self.assertEqual(len(batch), 3)
            review = league.report["review"]
            self.assertEqual(review["lastKind"], "attack")
            self.assertEqual((review["attacksFound"], review["attacksTried"], review["attacksImproved"]),
                             (1, generation-90, shot))
            row = league.report["autonomous"]
            self.assertEqual(row["decisions"]-row["fullDecisions"], 120*(generation-90))
            self.assertGreaterEqual(100*row["fullDecisions"], TARGET*row["decisions"])

    def test_real_retake_can_supply_a_verified_shot_but_no_teacher_trajectory(self):
        from math import pi
        from pathlib import Path as Folder
        from arena import Controls
        from match_free_play import play
        from match_freedom import Direct, SHAPES
        from match_live import SHAPES as REFERENCE
        from match_retention import Retention
        from simulation import rs
        from tests.match.test_match_free_play import zeros
        from tests.match.test_match_kickoff import motor

        sim = Simulation(1, 1)
        sim.reset("midfield")
        sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, 4020, 93)))
        sim._cars[0].set_state(rs.CarState(pos=rs.Vec(0, 3250, 17), vel=rs.Vec(0, 560, 0),
                                          rot_mat=rs.Angle(yaw=pi/2).as_rot_mat(), boost=90))
        sim._cars[1].set_state(rs.CarState(pos=rs.Vec(2500, -1530, 17)))
        sim._observe()
        scene = Scene.capture(sim, sim.neural_frame(0, 155))
        # The learner reverses away from a chance. Only the alternative
        # approaches the ball, makes contact and scores from this state.
        actor = Direct(zeros(SHAPES))
        actor.weights[-1][0] = -5.
        actor.weights[-1][10:13] = -25.
        player = trainer()
        player.autonomy.learner.export = lambda: actor
        player.reference = zeros(REFERENCE)
        league = Competition(player, Fields(), 90)
        league.banks["autonomous"].add([Attempt("giveaway", scene, "Nexto")], 90)
        league.start(None, object(), 91, True, lambda: None)
        with (patch("match_opponents.opponent", return_value=lambda f, fresh: [Controls()]),
              patch("match_skills.Skills", side_effect=[motor()])):
            _, batch = league.finish(lambda *args: ready(play(Folder(), *args)), lambda: None)
        trial = batch[-1].result()
        self.assertEqual(trial["counts"]["touches"], 0)
        self.assertEqual(len(trial["paths"][0]), 120)
        teacher, = player.autonomy.corrections
        self.assertEqual(teacher["paths"], [])
        self.assertEqual((teacher["counts"]["shots"], teacher["counts"]["goalsFor"]), (1, 1))
        np.testing.assert_array_equal(teacher["examples"][0][0][0], trial["paths"][0][0][0].x)
        self.assertGreater(Retention().collect([teacher], direct=True), 0)
        self.assertEqual(league.report["review"]["improved"], 0)
        self.assertEqual(len(league.banks["autonomous"]), 1)

    def test_teacher_alternative_never_earns_learner_credit_or_replaces_the_retry(self):
        for rival in RIVALS:
            sim = Simulation(75, 2)
            sim.reset("midfield")
            scene = Scene.capture(sim, sim.neural_frame(1))
            league = Competition(trainer(), Fields(), 90)
            bank = league.banks["autonomous"]
            bank.add([Attempt("conceded", scene, rival)], 90)
            loss = dict(counts=dict(decisions=240, goalsAgainst=1))
            alternative = dict(counts=dict(decisions=240, saves=1, openTouches=1), examples=[["label"]])
            calls = []
            def retry(reference, actor, mode, side, exercise, seed, seconds, train):
                self.assertEqual((mode, side, seconds, train), (2, 1, 8, True))
                self.assertEqual((exercise.source, exercise.rival), ("retry", rival))
                self.assertIs(exercise.start, scene)
                calls.append((seed, exercise.weights, actor))
                if exercise.teacher:
                    self.assertIsNone(actor)
                    return ready(alternative)
                self.assertIs(actor, league.actors["autonomous"])
                return ready(loss)
            league.start(None, object(), 91, True, lambda: None)
            _, batch = league.finish(retry, lambda: None)
            self.assertEqual(len(batch), 3)
            self.assertIs(batch[-1].result(), loss)
            review = league.report["review"]
            row = league.report["autonomous"]
            self.assertEqual(row["decisions"]-row["fullDecisions"], 240)
            self.assertEqual((review["tried"], review["improved"], review["pending"]), (1, 0, 1))
            if rival != "self":
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0][:2], calls[1][:2])
                self.assertEqual((review["paired"], review["corrected"]), (1, 1))
                self.assertEqual(league.player.autonomy.corrections, [alternative])
            else:
                self.assertEqual(len(calls), 1)
                self.assertEqual((review["paired"], review["corrected"]), (0, 0))
                self.assertFalse(league.player.autonomy.corrections)
            calls.clear()
            league.start(None, object(), 92, True, lambda: None)
            league.finish(retry, lambda: None)
            self.assertEqual(len(calls), 1)
            self.assertEqual(review["tried"], 2)
            self.assertFalse(league.player.autonomy.corrections)

    def test_observed_replay_and_lan_starts_use_one_short_on_policy_slot_only(self):
        sim = Simulation(12, 1)
        sim.reset("midfield")
        frame = sim.neural_frame(1)
        for generation, source, rival in ((16, "replay", "standard"), (24, "lan", "protected")):
            league = Competition(trainer(), Fields(), generation-1)
            bank = league.banks["autonomous"]
            bank.add([Attempt("conceded", Scene.capture(sim, frame))], generation)
            observed = SimpleNamespace(cars=range(2), side=1)
            def fresh(reference, actor, mode, side, exercise, seed, seconds, train):
                self.assertEqual((mode, side, seconds, train), (1, 1, 8, True))
                self.assertEqual((exercise.source, exercise.rival), (source, rival))
                self.assertIs(exercise.start, observed)
                self.assertIs(actor, league.actors["autonomous"])
                self.assertFalse(exercise.teacher)
                return ready(dict(counts=dict(decisions=120)))
            with (patch("match_competition.from_replay", return_value=observed) as replay,
                  patch("match_competition.recent", return_value=observed) as lan):
                league.start(object(), object(), generation, True, lambda: None, examples=[(frame, None, 1.)])
                _, batch = league.finish(fresh, lambda: None)
            self.assertEqual((replay.call_count, lan.call_count), (1, 0) if source == "replay" else (0, 1))
            self.assertEqual(len(batch), 3)
            row, review = league.report["autonomous"], league.report["review"]
            self.assertEqual((review[source+"Starts"], review["tried"], review["pending"]), (1, 0, 1))
            self.assertEqual(row["decisions"]-row["fullDecisions"], 120)
            self.assertGreaterEqual(100*row["fullDecisions"], TARGET*row["decisions"])

    def test_full_rotation_and_no_mandatory_clips(self):
        pool = Fields()
        league = Competition(trainer(), pool, 100)
        for generation in range(101, 125):
            league.start(None, object(), generation, True, lambda: None)
            groups = league.finish(self.fail, lambda: None)
            self.assertEqual([len(group) for group in groups], [2, 2])
            for name in ("assisted", "autonomous"):
                row = league.report[name]
                self.assertEqual(row["games"], 2*((generation-100)//2))
                self.assertEqual(len(row["liveGames"]), 2*(generation%2))
                self.assertEqual(row["fullDecisions"], row["decisions"])
                self.assertEqual(row["games"], sum(row["opponents"].values()))
                self.assertEqual(row["goalsFor"]+row["goalsAgainst"], 3*row["games"])
        for group in (0, 1):
            starts = [s for s in pool.starts if s[0]//2 == group]
            self.assertEqual(len(set(s[4] for s in starts)), 24)
            self.assertEqual(len(set(s[1:4] for s in starts)), 24)
            self.assertEqual(Counter(s[3] for s in starts), dict.fromkeys(RIVALS, 6))
            self.assertTrue(all(s[5] is s[6] for s in starts if s[3] == "self"))
        self.assertEqual(row["nexto"]["games"], 6)

    def test_interrupted_matches_keep_learned_decisions_without_claiming_a_result(self):
        league = Competition(trainer(), Fields(), 26)
        league.start(None, object(), 27, False, lambda: None)
        league.finish(self.fail, lambda: None)
        report = deepcopy(league.player.report)
        old = league.pool.starts[0][4]
        resumed = Competition(trainer(report), Fields(), 27)
        row = resumed.report["assisted"]
        self.assertEqual((row["liveGames"], row["games"]), ([], 0))
        self.assertGreater(row["decisions"], 0)
        resumed.start(None, object(), 28, False, lambda: None)
        self.assertFalse(any(s[3] == "Nexto" or s[4] == old for s in resumed.pool.starts))

    def test_retry_budget_is_in_decisions_and_each_learner_has_its_own_problem(self):
        league = Competition(trainer(), Fields(), 10)
        def retry(reference, actor, mode, side, exercise, seed, seconds, train):
            self.assertTrue(train)
            self.assertEqual((mode, exercise.source, side), (3, "retry", 1))
            self.assertIs(actor, league.actors["autonomous"])
            return ready(dict(counts=dict(decisions=mode*15*seconds)))
        attempt = SimpleNamespace(scene=SimpleNamespace(side=1, cars=range(6)), rival="Nexto", kind="ownGoal")
        bank = league.banks["autonomous"]
        bank.take, bank.resolve = Mock(return_value=attempt), Mock(return_value=True)
        league.start(None, object(), 11, True, lambda: None)
        a, b = league.finish(retry, lambda: None)
        self.assertEqual((len(a), len(b)), (2, 3))
        self.assertEqual(league.report["review"]["improved"], 1)
        row = league.report["autonomous"]
        self.assertGreaterEqual(100*row["fullDecisions"], TARGET*row["decisions"])

    def test_reject_discontinuity_and_incomplete_scoreboards(self):
        chunk = data(1, 1, "Nexto", 2250, True)
        _check(chunk, (1, 1, "Nexto", 2250))
        for mutate in (lambda c: c["regulation"].update(seconds=12),
                       lambda c: c["regulation"].update(overtimeTicks=180),
                       lambda c: c["paths"][0].pop(),
                       lambda c: c.update(source="varied"),
                       lambda c: c["counts"].update(games=0)):
            invalid = deepcopy(chunk)
            mutate(invalid)
            with self.assertRaises(ValueError):
                _check(invalid, (1, 1, "Nexto", 2250))
        for offset in (0, 2249, 2251):
            with self.assertRaises(ValueError):
                _check(chunk, (1, 1, "Nexto", offset))
        row = _row()
        for i in range(22):
            chunk["score"] = (1, int(i < 2))
            _record_game(row, chunk)
        self.assertEqual(row["games"], 22)
        self.assertEqual(row["nexto"]["losses"], 20)
        self.assertEqual(row["nexto"]["draws"], 0)


class ReturnTests(TestCase):
    def test_suspending_real_self_play_preserves_the_next_decision_and_rewards(self):
        from contextlib import closing
        from match_exchange import Exercise
        from match_free_play import stream
        from match_freedom import Direct, SHAPES

        actor = Direct(tuple(np.zeros(shape, np.float32) for shape in SHAPES))
        actor.weights[-1][0] = 2.
        actor.weights[-1][10:13] = -8.
        actor.weights[-1][-1] = 1.25
        match = (None, None, actor, 1, 1, Exercise("kickoff", "regulation", "self", actor), 105)
        with closing(stream(*match, 70)) as run:
            first = next(run)
            second = run.send(actor)
        offset = first["regulation"]["ticks"]
        self.assertEqual(second["firstTick"], offset)
        self.assertFalse(first["complete"])
        self.assertFalse(first["paths"][0][-1][2])
        self.assertEqual(first["paths"][0].next_value, 1.25)
        combined = first["paths"][0]+second["paths"][0]
        with closing(stream(*match, len(combined))) as run:
            uninterrupted = next(run)
        self.assertEqual(second["score"], uninterrupted["score"])
        self.assertEqual(second["regulation"], uninterrupted["regulation"])
        self.assertEqual(len(combined), len(uninterrupted["paths"][0]))
        for (x, r, d), (y, s, t) in zip(combined, uninterrupted["paths"][0], strict=True):
            np.testing.assert_array_equal(x.x, y.x)
            np.testing.assert_array_equal(x.action, y.action)
            self.assertEqual((r, d), (s, t))

    def test_continuing_state_value_survives_ipc_and_is_ignored_on_goals(self):
        obs = np.zeros(INPUTS, np.float32)
        record = (obs, np.zeros(8, np.float32), np.zeros(OUTPUTS, np.float32))
        path = Path([(record, -.1, True), (record, .1, False)])
        path.next_value = 2.
        rows = _batch([pickle.loads(pickle.dumps(path))], gamma=.9)
        np.testing.assert_allclose(rows[-1], [1.9, -.1])
        self.assertEqual(path[1][1], .1)
