"""Full-game timing and per-seat credit, with no trainer, checkpoint or live process."""
from contextlib import closing
from dataclasses import replace
from math import pi
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Controls
from match_exchange import Exercise
import match_free_play as field
import match_freedom
from match_live import SHAPES
from match_promotion import Promotion
from match_regulation import FLOOR, Regulation
from simulation import Simulation, rs
from tests.match.test_match_free_play import motors, zeros


def frame(*, kickoff=False, scores=(0, 0), z=FLOOR):
    return SimpleNamespace(kickoff=kickoff, scores=scores, ball=(0., 0., z))


class MatchClock(TestCase):
    def test_five_minutes_of_live_play_even_after_goals_and_paused_kickoffs(self):
        clock = Regulation(15)
        waiting, live = frame(kickoff=True), frame()
        for _ in range(33):
            clock.advance(waiting, (0, 0))
        self.assertEqual(clock.remaining, 300)
        clock.advance(live, (0, 0))
        self.assertAlmostEqual(clock.remaining, 300-1/15)
        clock.advance(frame(scores=(1, 0)), (1, 0))
        self.assertTrue(clock.restart)
        for _ in range(26):
            clock.advance(waiting, (1, 0))
        self.assertAlmostEqual(clock.remaining, 300-2/15)
        for _ in range(4498):
            self.assertFalse(clock.done)
            clock.advance(live, (1, 0))
        self.assertTrue(clock.done)
        self.assertFalse(clock.restart)
        self.assertEqual(clock.report(), dict(seconds=300, overtimeTicks=0, kickoffs=2,
                                              capped=False, ticks=4500+33+26))

    def test_zero_seconds_goal_can_win_or_force_overtime(self):
        for score in ((1, 0), (1, 1)):
            clock = Regulation(15)
            clock.left = 1
            for _ in range(35):
                clock.advance(frame(z=800.), (0, score[1]))
                self.assertTrue(clock.live_zero)
                self.assertFalse(clock.done or clock.restart)
            clock.advance(frame(z=150., scores=(1, 0)), score)
            if score == (1, 0):
                self.assertTrue(clock.done)
                self.assertEqual(clock.kickoffs, 1)
            else:
                self.assertTrue(clock.restart and clock.overtime)
                self.assertEqual(clock.kickoffs, 2)
                clock.advance(frame(kickoff=True), score)
                self.assertEqual(clock.overtime_ticks, 0)
                clock.advance(frame(), score)
                clock.advance(frame(scores=(0, 1)), (1, 2))
                self.assertTrue(clock.done)
                self.assertFalse(clock.restart or clock.capped)
                self.assertEqual(clock.overtime_ticks, 2)

    def test_never_touched_games_have_bounded_stalls_and_bounded_overtime(self):
        clock = Regulation(15)
        waiting = frame(kickoff=True)
        for _ in range(15*(300+300+15+15)):
            self.assertFalse(clock.done)
            clock.advance(waiting, (0, 0))
        self.assertTrue(clock.done and clock.capped)
        self.assertEqual((clock.kickoffs, clock.overtime_ticks), (2, 4500))

    def test_accumulated_stall_budget_and_indefinitely_airborne_ball_are_bounded(self):
        clock = Regulation(15)
        for i in range(8):
            for _ in range(15*15):
                clock.advance(frame(kickoff=True), (i, 0))
            clock.advance(frame(scores=(1, 0)), (i+1, 0))
        self.assertEqual(clock.left, 4492)
        clock.advance(frame(kickoff=True), (8, 0))
        self.assertEqual(clock.left, 4491)
        self.assertTrue(clock.capped)
        clock = Regulation(15)
        clock.left = 1
        for _ in range(901):
            clock.advance(frame(z=600), (1, 0))
        self.assertTrue(clock.done and clock.capped)


class RegulationPlay(TestCase):
    def test_final_stats_span_windows_and_only_uninterrupted_open_shots_convert(self):
        class Game(Simulation):
            def reset(self, drill):
                # One clean shot, one deflected into the net by Orange,
                # then a kickoff goal. All three use RocketSim collisions.
                kickoff = clock.kickoffs == 3
                self._begin(kickoff)
                y = 0 if kickoff else 4300
                x = 130 if clock.kickoffs == 2 else 3000
                self._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, y, 93)))
                self._cars[0].set_state(rs.CarState(pos=rs.Vec(0, y-160, 17), vel=rs.Vec(0, 1550, 0),
                                                    rot_mat=rs.Angle(yaw=pi/2).as_rot_mat()))
                self._cars[1].set_state(rs.CarState(pos=rs.Vec(x, 5100, 340)))
                self._observe()

            def step_neural(self, *args, **kwargs):
                # Both cars coast so the policies see identical trajectories.
                inputs = [Controls(), Controls()]
                return super().step_neural(*inputs, refine=lambda *_: inputs)

        for direct in (True, False):
            actor = zeros(match_freedom.SHAPES)
            if direct:
                actor = match_freedom.Direct(actor)
            args = Path(), zeros(SHAPES), actor, 1, 0
            for exam in (True, False):
                clock = Regulation(15)
                clock.left = 45
                game = Exercise("kickoff", "regulation", "protected")
                run = field.exam(*args, "protected", 35, 2) if exam else field.stream(*args, game, 35, 2)
                with self.subTest(direct=direct, exam=exam), closing(run), motors(1), \
                        patch.object(field, "Simulation", Game), patch.object(field, "Regulation", return_value=clock):
                    result = next(run)
                    self.assertIn("remaining", result)
                    while "remaining" in result and not result.get("complete"):
                        self.assertNotIn("finalStats", result)
                        result = next(run) if exam else run.send(actor)
                    if exam:
                        self.assertEqual(result["counts"]["goalsFor"], 3)
                    else:
                        self.assertEqual(result["score"], (3, 0))
                        self.assertEqual(result["counts"]["shots"], 0)
                    expected = dict(openTouches=2, shots=2, saves=0, pressureWins=0, ownGoalTouches=0,
                                    kickoffWins=1, kickoffAttempts=1, trackedShots=2, shotGoals=1)
                    if direct:
                        expected.update(ourPossessions=3, theirPossessions=1)
                    self.assertEqual(result["finalStats"], expected)

    def test_promotion_accepts_real_final_results_on_both_teams(self):
        # Start at the final decision. Use the real exam generator, physics
        # and scoring so a hand-built result cannot hide missing metadata.
        class FinalGoal(Simulation):
            def step_neural(self, *args, **kwargs):
                self._kickoff = False
                self._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, 5100, 150),
                                                         vel=rs.Vec(0, 3500, 0)))
                return super().step_neural(*args, **kwargs)

        report = dict(selected=False)
        promotion = Promotion(report, None)
        actor = zeros(match_freedom.SHAPES)
        promotion.install(100, 30, actor)
        promotion.nominate(132, 62, match_freedom.Direct(actor), False)
        for i in range(4):
            clock = Regulation(15)
            clock.ticks, clock.left = 4499, 1
            with motors(1), patch.object(field, "Simulation", FinalGoal), \
                    patch.object(field, "Regulation", return_value=clock):
                promotion.advance(Path(), zeros(SHAPES), 133+i, False)
            self.assertEqual(report["promotion"]["trial"]["completed"], i+1)
            game = promotion.games[i]
            self.assertEqual((game["side"], game["stats"]["goalsFor"]), (i//2, 1-i//2))

    def test_full_field_rejects_other_starts_opponents_and_demonstrations(self):
        exercise = Exercise("kickoff", "regulation", "protected")
        with patch.object(field, "Simulation", side_effect=AssertionError):
            for game, seconds, train in (
                    (replace(exercise, start="attack"), 300, True),
                    (replace(exercise, rival="Nexto"), 300, True),
                    (replace(exercise, rival="self"), 300, True),
                    (replace(exercise, rival="standard"), 300, True),
                    (replace(exercise, weights=object()), 300, True),
                    (replace(exercise, bootstrap=True), 300, True),
                    (exercise, 12, True), (exercise, 300, False),
                    (replace(exercise, source="varied"), 300, True)):
                with self.assertRaises(ValueError):
                    field.play(Path(), None, object(), 1, 0, game, 10, seconds, train)

    def test_both_drivers_keep_score_reset_controls_and_credit_only_one_deciding_result(self):
        # Shorten just the countdown. Use actual RocketSim goals, a ball that
        # hits the floor inside a 15 Hz window at 0:00, and a sudden-death goal.
        for direct, side, rival in ((True, 0, "protected"), (False, 1, "standard")):
            substeps = []

            class Game(Simulation):
                def step_neural(self, *args, **kwargs):
                    step = len(substeps)+1
                    if step in (2, 4, 8):
                        d = 1 if step == 2 else -1
                        self._kickoff = False
                        self._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, d*5100, 150),
                                                                 vel=rs.Vec(0, d*3500, 0)))
                    elif step == 5:
                        self._kickoff = False
                        self._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, 0, 178),
                                                                 vel=rs.Vec(0, 0, -1000)))
                    elif step > 8:
                        raise AssertionError("Match did not stop on the overtime winner")
                    start = self._arena.tick_count
                    try:
                        return super().step_neural(*args, **kwargs)
                    finally:
                        substeps.append(self._arena.tick_count-start)

            actor = zeros(match_freedom.SHAPES)
            if direct:
                actor = match_freedom.Direct(actor)
            game = Exercise("kickoff", "regulation", rival, None if direct else zeros(SHAPES))
            clock = Regulation(15)
            clock.left = 3
            with self.subTest(direct=direct), motors(2), patch.object(field, "Simulation", Game), \
                    patch.object(field, "Regulation", return_value=clock), \
                    patch.object(field, "Exchange", side_effect=AssertionError), \
                    patch.object(field, "MatchTeam", wraps=field.MatchTeam) as teams:
                result = field.play(Path(), zeros(SHAPES), actor, 2, side, game, 22, 300, True)
            self.assertEqual(teams.call_count, 1 if direct else 2)
            self.assertEqual(set(result), {"regulation", "paths", "counts", "mode", "source", "rival"})
            self.assertEqual((result["mode"], result["source"], result["rival"]), (2, "regulation", rival))
            self.assertLess(substeps[5], 8)
            self.assertEqual(result["regulation"], dict(seconds=300, overtimeTicks=1, kickoffs=4,
                                                        capped=False, ticks=8))
            c = result["counts"]
            self.assertEqual((c["games"], c["decisions"], c["wins"], c["losses"]), (1, 16, side, 1-side))
            self.assertEqual((c["goalsFor"], c["goalsAgainst"]), (1+side, 2-side))
            self.assertAlmostEqual(c["reward"], sum(r for p in result["paths"] for _, r, _ in p)/2)
            # Autonomous scored once, conceded twice and lost at full time.
            expected = 4.5-2*5.-2. if direct else 5.25
            self.assertAlmostEqual(c["reward"], expected, places=4)
            for path in result["paths"]:
                self.assertEqual([i for i, (_, _, done) in enumerate(path) if done], [1, 3, 5, 7])
                states = np.stack([record[0] for record, _, _ in path])
                np.testing.assert_allclose(states[:, 28], np.array([0, 0, 1, 1, 0, 0, 0, 0])*(1-2*side)/5.)
                np.testing.assert_allclose(states[:, 29]*4500., [3, 3, 2, 2, 1, 0, 0, 0])
                self.assertFalse(states[::2, -17:-9].any())
            match_freedom._batch(result["paths"], direct=direct)
