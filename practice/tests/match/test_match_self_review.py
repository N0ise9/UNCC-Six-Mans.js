"""Bounded feedback from a regulation game into fresh autonomous attempts."""
from collections import Counter
from dataclasses import replace
from math import dist, pi
from pathlib import Path
import pickle
from unittest import TestCase

from arena import Controls
from match_exchange import Exercise
from match_free_play import play
from match_openings import Challenger, Opening, WAIT
from match_priorities import Objectives
from match_self_review import (ATTACK_WINDOW, Attempt, Bank, LIFETIME, LIMIT, MAX_TRIES,
                               Review, Scene, verified_alternative)
from simulation import Simulation, rs
from tests.match.test_match_direct_play import direct


def frames(sim):
    return [sim.frame(i) for i in range(len(sim._cars))]


def start(seed, side=0, mode=1, drill="midfield"):
    sim = Simulation(seed, mode)
    sim.reset(drill)
    return Scene.capture(sim, sim.neural_frame(side, 160.))


class SelfReview(TestCase):
    def test_real_open_whiff_and_wide_rebound_queue_the_approach_but_a_goal_does_not(self):
        # Same straight drive, from both ends. The offset car misses the
        # open ball completely. The wide shot hits the wall beside the net.
        for side in (0, 1):
            d = 1-2*side
            for x, offset, defended in ((0, 230, False), (0, 0, False),
                                        (1400, 0, False), (0, 230, True)):
                sim = Simulation(994, 1)
                sim.reset("midfield")
                sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, d*3100, 93)))
                sim._cars[side].set_state(rs.CarState(pos=rs.Vec(x+offset, d*850, 17),
                    vel=rs.Vec(0, d*1450, 0), rot_mat=rs.Angle(yaw=d*pi/2).as_rot_mat(), boost=90))
                sim._cars[1-side].set_state(rs.CarState(pos=rs.Vec(0, d*(4950 if defended else -1250), 17)))
                sim._observe()
                commands = [Controls(), Controls()]
                commands[side] = Controls(throttle=1.)
                review, player, counts, attempts = Review(side, "Nexto"), Objectives(side), Counter(), []
                for tick in range(56):
                    before = frames(sim)
                    review.observe(sim, before, tick, not tick)
                    goal = sim.step_neural(*commands)
                    after = frames(sim)
                    player.step(before, after, tick, counts, lambda *args: None)
                    review.step(tick, after, counts, {})
                    attempts.extend(review.finish())  # exercise a chunk boundary on every tick
                    if goal:
                        break
                self.assertEqual(bool(counts["touches"]), not offset)
                self.assertEqual(bool(counts["shots"]), not offset and not x)
                if goal or defended:
                    self.assertFalse(attempts)
                    continue
                attempt, = attempts
                self.assertEqual((attempt.kind, attempt.rival), ("attack", "Nexto"))
                retry = Simulation(4, 1)
                attempt.scene.restore(retry)
                self.assertEqual(attempt.scene.side, side)
                self.assertGreater(dist(retry.frame(side).me.pos, retry.frame(side).ball), 1000)
                self.assertLess(abs(retry.frame(side).velocity[1]), 1.)

    def test_failed_attacking_possession_requires_a_real_loss(self):
        from tests.match.test_match_outcomes import field
        sim = Simulation(211, 3)
        sim.reset("midfield")
        for resolution in ("control", "giveaway", "deflection", "shot", "reset"):
            review, counts = Review(0), Counter()
            for tick in range(30):
                review.observe(sim, field(2600, 0), tick, tick == 0 or (resolution == "reset" and tick == 20))
                contact = (2,) if tick == 18 else (3,) if tick == 24 else ()
                close = (3,) if tick >= 24 and resolution != "deflection" else ()
                if resolution == "giveaway" and tick == 24:
                    counts["giveaways"] += 1
                if resolution == "shot" and tick == 21:
                    counts["shots"] += 1
                after = field(2600, 450 if tick == 18 else 0, touched=contact, close=close)
                review.step(tick, after, counts, {})
            self.assertEqual([a.kind for a in review.finish()],
                             ["attack"] if resolution in ("giveaway", "control") else [])

    def test_attack_retry_requires_a_verified_shot_during_the_attack(self):
        good = dict(counts=dict(openTouches=1, shots=1), examples=[["sample"]], events=[(18, 0, "shot")])
        self.assertTrue(verified_alternative("attack", good))
        for result in (dict(counts=dict(goalsFor=1, openTouches=1)), dict(counts=dict(shots=1)),
                       dict(counts=dict(retained=1, saves=1, openTouches=1)),
                       dict(counts=dict(openTouches=1, shots=1, giveaways=1)),
                       dict(counts=dict(openTouches=1, shots=1, goalsAgainst=1)),
                       dict(events=[]), dict(events=[(ATTACK_WINDOW+1, 1, "shot")])):
            self.assertFalse(verified_alternative("attack", dict(good, **result)))

    def test_offensive_retries_rotate_with_regular_problems_without_starving_them(self):
        bank = Bank()
        items = [Attempt(kind, start(112+i, mode=1+i%3), rival)
                 for i, rival in enumerate(("Nexto", "standard", "protected", "self"))
                 for kind in ("conceded", "giveaway", "attack")]
        report = Counter()
        self.assertEqual(bank.add(items+items, 9, report), 12)
        self.assertEqual(report["attacksFound"], 4)
        for _ in range(4):
            self.assertEqual(sum(bank.take(9).kind == "attack" for _ in range(3)), 1)
        self.assertFalse(bank)

    def test_only_a_stalled_neutral_opening_queues_the_original_spawn_once(self):
        sim = Simulation(48, 1)
        sim.reset("kickoff")
        board, counts, kickoffs = frames(sim), Counter(), Counter()
        opening, review = Opening(board, 0, 0), Review(0, "self")
        for tick in range(WAIT):
            review.observe(sim, board, tick, tick == 0)
            opening.step(tick, board, {}, kickoffs, lambda *row: None)
            review.step(tick, board, counts, kickoffs)
        self.assertEqual(kickoffs, Counter(games=1, neutral=1, stalled=1))
        item, = review.finish()
        self.assertEqual((item.kind, item.rival, item.scene.kickoff), ("kickoff", "self", True))
        review.observe(sim, board, WAIT, True)
        kickoffs.update(games=1, neutral=1)
        review.step(WAIT, board, counts, kickoffs)
        self.assertEqual(counts["stalledKickoffs"], 1)
        self.assertFalse(review.finish())

    def test_alternative_must_be_clean_active_and_have_labels(self):
        game = dict(counts=dict(saves=1, openTouches=1), examples=[["frame"]])
        self.assertTrue(verified_alternative("conceded", game))
        for labels in ([], [[]]):
            self.assertFalse(verified_alternative("conceded", dict(game, examples=labels)))
        for disqualifier in ("goalsAgainst", "ownGoalTouches", "giveaways"):
            counts = dict(game["counts"], **{disqualifier: 1})
            self.assertFalse(verified_alternative("conceded", dict(game, counts=counts)))
        self.assertFalse(verified_alternative("conceded", dict(game, counts=dict(openTouches=1))))
        self.assertFalse(verified_alternative("conceded", dict(game, counts=dict(goalsFor=1))))
        game.update(counts=dict(touches=1), kickoffs=dict(games=1, wins=1, unanswered=1))
        self.assertFalse(verified_alternative("kickoff", game))
        game["kickoffs"]["unanswered"] = 0
        self.assertTrue(verified_alternative("kickoff", game))

    def test_delayed_turnover_rewinds_before_contact_across_chunks(self):
        sim = Simulation(321, 2)
        sim.reset("midfield")
        review = Review(1, "Nexto")
        counts = Counter()
        for tick in range(73):
            before = [replace(f, scores=(1, 2), remaining=180.-tick/15) for f in frames(sim)]
            review.observe(sim, before, tick, tick == 0)
            if tick == 12:
                expected = before
            sim.step_neural(*[Controls()]*4)
            after = [replace(f, touched=i == 3 and tick == 42) for i, f in enumerate(frames(sim))]
            counts["giveaways"] = int(tick >= 70)
            review.step(tick, after, counts, Counter())
            if tick in (20, 60):
                self.assertEqual(review.finish(), [])
        attempt, = pickle.loads(pickle.dumps(review.finish()))
        self.assertFalse(review.finish())
        self.assertEqual((attempt.kind, attempt.rival), ("giveaway", "Nexto"))
        scene = attempt.scene
        self.assertEqual((scene.scores, scene.remaining, scene.side), ((1, 2), 179.2, 1))
        self.assertFalse(scene.kickoff)
        retry = Simulation(400, 2)
        scene.restore(retry)
        self.assertIsNone(retry.opening_hits)
        for a, b in zip(frames(retry), expected, strict=True):
            self.assertLess(dist(a.me.pos, b.me.pos), .01)
            self.assertLess(dist(a.me.vel, b.me.vel), .01)
            self.assertLess(dist(a.velocity, b.velocity), .01)
            self.assertLess(dist(a.ball, b.ball), .01)
            self.assertFalse(a.touched)
            self.assertEqual(a.scores, (0, 0))

    def test_adverse_kickoff_restores_the_actual_initial_spawn_and_allows_fresh_timing(self):
        for mode in (1, 2, 3):
            for side in (0, 1):
                review = Review(side, "standard")
                sim = Simulation(11, mode)
                sim.reset("kickoff")
                before = frames(sim)
                review.observe(sim, before, 104, True)
                self.assertFalse(review.finish())
                sim.reset("attack")
                for tick in range(105, 155):
                    review.observe(sim, frames(sim), tick, False)
                    review.step(tick, frames(sim), {}, dict(losses=int(tick >= 150)))
                item, = pickle.loads(pickle.dumps(review.finish()))
                self.assertEqual((item.kind, item.rival), ("kickoff", "standard"))
                self.assertTrue(item.scene.kickoff)
                self.assertEqual(item.scene.side, side)
                retry = Simulation(75, mode)
                item.scene.restore(retry)
                self.assertEqual(retry.opening_hits, {})
                for f, original in zip(frames(retry), before, strict=True):
                    self.assertLess(dist(f.me.pos, original.me.pos), .01)
                    self.assertTrue(f.kickoff)
                    self.assertFalse(f.touched)
                self.assertGreater(len({len(Challenger(frames(retry), 1-side, s).delay)
                                        for s in range(8)}), 1)
                with self.assertRaises(ValueError):
                    item.scene.restore(Simulation(44, mode % 3 + 1))

    def test_live_retry_observes_original_clock_and_score_without_free_points(self):
        for side in (0, 1):
            for drill in ("kickoff", "midfield"):
                scene = replace(start(44, side, drill=drill), scores=(1, 3), remaining=83.5)
                exercise = Exercise(scene, "retry", "self", direct())
                game = play(Path(), None, direct(), 1, side, exercise, 77, 1, True)
                path, = game["paths"]
                first, second = path[0][0].x, path[1][0].x
                self.assertEqual(bool(first[13]), scene.kickoff)
                self.assertAlmostEqual(float(first[28]), .4 if side else -.4)
                self.assertAlmostEqual(float(first[29]), 83.5/300)
                self.assertAlmostEqual(float(second[29]), (83.5 if scene.kickoff else 83.5-1/15)/300)
                self.assertEqual(game["counts"]["goalsFor"]+game["counts"]["goalsAgainst"], 0)
                self.assertFalse(game.get("reviews"))
        for invalid in (dict(remaining=-1), dict(remaining=float("nan")), dict(remaining=301),
                        dict(scores=(0, 1, 2)), dict(scores=(-1, 0)), dict(scores=(True, 0))):
            with self.assertRaises(ValueError):
                replace(scene, **invalid).restore(Simulation(17, 1))

    def test_goal_delta_reset_and_restart_never_borrow_from_another_play(self):
        sim = Simulation(901, 1)
        sim.reset("defend")
        review = Review(0)
        counts = Counter()
        for tick in range(4*15+1):
            before = [replace(f, scores=(0, 3)) for f in frames(sim)]
            review.observe(sim, before, tick, tick == 0)
            if tick == 50:
                self.assertFalse(review.finish())
            after = [replace(f, scores=(0, int(tick == 60))) for f in frames(sim)]
            review.step(tick, after, counts, {})
        item, = review.finish()
        self.assertEqual(item.kind, "conceded")
        self.assertEqual(item.scene.scores, (0, 3))
        review.observe(sim, frames(sim), 61, True)
        review.step(61, [replace(f, scores=(0, 1)) for f in frames(sim)], counts, {})
        self.assertFalse(review.finish())
        for tick in range(62, 121):
            review.observe(sim, frames(sim), tick, False)
            after = [replace(f, scores=(0, int(tick == 120)), touched=tick == 100 and i == 0)
                     for i, f in enumerate(frames(sim))]
            counts["ownGoalTouches"] = int(tick == 120)
            review.step(tick, after, counts, {})
        own, = review.finish()
        self.assertEqual(own.kind, "ownGoal")

    def test_new_deflection_can_prompt_review_without_a_goal_or_giveaway(self):
        sim = Simulation(22, 1)
        sim.reset("midfield")
        review, bank = Review(0, "self"), Bank()
        for tick in range(33):
            before = frames(sim)
            before[0] = replace(before[0], velocity=(0., 1600., 0.))
            review.observe(sim, before, tick, not tick)
            after = [replace(f, touched=tick == 32 and index == 1, velocity=(0., -1900., 0.))
                     for index, f in enumerate(before)]
            after[0] = replace(after[0], me=replace(after[0].me, pos=before[0].ball))
            review.step(tick, after, Counter(), Counter())
        item, = review.finish()
        self.assertEqual(item.kind, "unfamiliar")
        self.assertEqual(bank.add([item], 1), 1)
        bank.take(2)
        self.assertFalse(bank.add([replace(item, rival="Nexto")], 3))
        self.assertTrue(bank.add([item], LIFETIME+4))

    def test_bank_rotates_problem_types_rejects_duplicates_and_expires(self):
        bank = Bank()
        first = Attempt("conceded", start(12))
        second = Attempt("conceded", start(25))
        third = Attempt("giveaway", start(16, mode=3))
        self.assertEqual(bank.add([first, second, first, third], 33), 3)
        self.assertEqual(bank.take(33).kind, "conceded")
        self.assertEqual(bank.take(33).kind, "giveaway")
        self.assertEqual(len(bank), 1)
        self.assertIsNone(bank.take(33+LIFETIME))
        self.assertFalse(bank)
        sim = Simulation(77, 3)
        sim.reset("midfield")
        for seed in range(LIMIT*2):
            sim._arena.ball.set_state(rs.BallState(pos=rs.Vec((seed % 7-3)*1000,
                                                                (seed//7-4)*1000, 93)))
            scene = Scene.capture(sim, sim.neural_frame(0))
            bank.add([Attempt("giveaway", scene)], 110)
        self.assertEqual(len(bank), LIMIT)

    def test_no_credit_for_waiting_or_for_a_second_breakdown_and_retries_are_finite(self):
        bank = Bank()
        bank.add([Attempt("conceded", start(12))], 0)
        for i in range(MAX_TRIES):
            item = bank.take(i*5)
            self.assertEqual(item.tries, i)
            stats = {} if not i else dict(saves=1, goalsAgainst=1)
            self.assertFalse(bank.resolve(item, dict(counts=stats), i*5))
            self.assertIsNone(bank.take(i*5))
        self.assertFalse(bank)
        bank.add([Attempt("ownGoal", start(15))], 55)
        self.assertTrue(bank.resolve(bank.take(55), dict(counts=dict(saves=1)), 55))
        self.assertFalse(bank)
        bank.add([Attempt("giveaway", start(16))], 55)
        self.assertFalse(bank.resolve(bank.take(55), dict(counts=dict(retained=1, giveaways=1)), 55))
        self.assertTrue(bank.resolve(bank.take(56), dict(counts=dict(retained=1)), 56))
        self.assertFalse(bank)

    def test_kickoff_needs_advantage_and_a_real_touch(self):
        bank = Bank()
        bank.add([Attempt("kickoff", start(5, drill="kickoff"))], 0)
        game = dict(counts=dict(touches=1), kickoffs=dict(games=1, first=1, losses=1))
        self.assertFalse(bank.resolve(bank.take(0), game, 0))
        game.update(counts={}, kickoffs=dict(games=1, wins=1))
        self.assertFalse(bank.resolve(bank.take(2), game, 2))
        game["counts"]["touches"] = 1
        self.assertTrue(bank.resolve(bank.take(4), game, 4))
        self.assertFalse(bank)
