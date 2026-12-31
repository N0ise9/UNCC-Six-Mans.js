"""Apply the actual regulation and sudden-death bounds before grading a frozen game."""
from unittest import TestCase

import league_exam as exam
from match_regulation import TOTAL_WAIT, ZERO_PLAY


LIVE = exam.SECONDS * exam.MOTOR_HZ
EXTRA = (TOTAL_WAIT + ZERO_PLAY) * exam.MOTOR_HZ


def game(job, score, overtime=0, extra=0):
    mode, _, side, pairing = job
    ticks = LIVE + overtime + extra
    a, b = score
    return dict(source="regulation", side=side, mode=mode, paths=[],
                rival="self" if pairing == "headToHead" else "Nexto",
                regulation=dict(seconds=exam.SECONDS, ticks=ticks, overtimeTicks=overtime),
                counts=dict(games=1, decisions=mode*ticks, goalsFor=a, goalsAgainst=b,
                            wins=int(a > b), draws=int(a == b), losses=int(a < b)))


class TerminalScores(TestCase):
    def test_only_a_one_goal_winner_or_capped_draw_survives_sudden_death(self):
        for pairing in exam.PAIRINGS:
            for size in exam.MODES:
                for side in (0, 1):
                    job = (size, 119, side, pairing)
                    for score, overtime in (((4, 1), 0), ((1, 4), 0), ((3, 2), 1),
                                            ((2, 3), LIVE), ((0, 0), LIVE)):
                        self.assertEqual(exam._score(game(job, score, overtime, EXTRA), job), score)
                    for score, overtime in (((3, 1), 1), ((0, 2), LIVE), ((1, 1), LIVE-1)):
                        with self.subTest(job=job, score=score, overtime=overtime), self.assertRaises(ValueError):
                            exam._score(game(job, score, overtime), job)

    def test_partial_or_nonintegral_results_and_impossible_clocks_do_not_count(self):
        job = (1, 221, 1, "headToHead")
        partial = game(job, (1, 0))
        partial["complete"] = False
        fractional = game(job, (1, 0), .5)
        fake = game(job, (1, 0))
        fake["counts"]["decisions"] = float(LIVE)
        for row in (partial, fractional, fake, game(job, (1, 0), 0, EXTRA+1),
                    game(job, (1, 0), 9, EXTRA+1), game(job, (LIVE+1, 0))):
            with self.subTest(row=row), self.assertRaises(ValueError):
                exam._score(row, job)
