"""Paired short team simulations on isolated pitches."""
from math import pi
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Car, Frame
from neural_features import observe
from neural_team_verify import TeamVerifier, _decode, _outlook


def shot(size=2, color=0, shift=0):
    d = 1 - 2*color
    me = Car(0, color, (shift, d*2250, 17), (0, d*1350, 0), d*pi/2, 65.)
    others = []
    for i in range(size):
        others.append(Car(2*i+1, 1-color, (d*(3100-900*i), d*(3000-1500*i), 17),
                          (0, -d*400, 0), -d*pi/2, 32.))
        if i:
            others.append(Car(2*i, color, (-d*(1800+420*i), d*(1800-1550*i), 17),
                              (0, d*400, 0), d*pi/2, 50.))
    frame = Frame(1., me, tuple(others), (0, d*3350, 93), (0, d*150, 0), spin=(0., 0., 0.))
    return np.tile(observe(frame), 2)


class TeamCheckTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.verifier = TeamVerifier()

    def test_score_beats_miss_on_both_sides_in_both_modes(self):
        for size in (2, 3):
            for side in (0, 1):
                row = shot(size, side)
                initial = row.copy()
                state = _decode(row)
                self.assertEqual(len(state[0]), 2*size)
                self.assertEqual(self.verifier._trial(state, (0, True))[0], 1)
                self.assertEqual(self.verifier._trial(state, (1, True))[0], 0)
                self.assertTrue(self.verifier.verify(row, (0, True), (1, True)))
                self.assertFalse(self.verifier.verify(row, (1, True), (0, True)))
                self.assertFalse(self.verifier.verify(row, (-1, True), (1, True)))
                np.testing.assert_array_equal(row, initial)

    def test_reactive_players_and_bounded_interval(self):
        row = shot(3)
        state = _decode(row)
        sim, _ = self.verifier.fields[3]
        self.verifier._trial(state, (1, True))
        self.assertEqual(sim._arena.tick_count - sim._start, 192)
        for player, original in zip(sim._cars, state[0], strict=True):
            end = player.get_state()
            self.assertNotEqual(end.pos.as_tuple(), original.pos.as_tuple())
            self.assertNotEqual(end.vel.x, 0.)
        first = sim._arena.ball.get_state().pos.as_tuple()
        self.verifier._trial(state, (-1, True))
        self.verifier._trial(state, (1, True))
        np.testing.assert_allclose(sim._arena.ball.get_state().pos.as_tuple(), first, atol=.01)
        # Mirrored misses should remain a draw after a reset.
        self.assertFalse(self.verifier.verify(row, (1, True), (-1, True)))

    def test_coverage_beats_a_double_commit_and_danger_vetoes_small_gains(self):
        row = shot()
        cars, ball = _decode(row)
        value, _ = _outlook(cars, ball, 0.)
        self.assertLess(_outlook(cars, ball, 1.)[0], value)
        for new, old, expected in [
                ((0, .6, .3), (0, .4, 0.), False),
                ((0, .6, .0), (0, .4, .3), True),
                ((0, .6, .0), (0, .56, .0), False),
                ((0, .6, .0), (1, 0., .0), False),
                ((0, -.6, .0), (-1, 0., 1.), True)]:
            with patch.object(self.verifier, "_trial", side_effect=[new, old] * 2):
                self.assertEqual(self.verifier.verify(row, (1, False), (-1, False)), expected)

    def test_three_decision_advantage_that_reverses_at_one_decision_is_rejected(self):
        row = shot(shift=-450)
        state = _decode(row)
        straight, turn = (0, True), (-1, True)
        def difference(ticks):
            return (self.verifier._trial(state, straight, ticks)[1]
                    - self.verifier._trial(state, turn, ticks)[1])
        self.assertGreater(difference(24), .10)
        self.assertLess(difference(8), -.10)
        self.assertFalse(self.verifier.verify(row, straight, turn))

    def test_declines_unreconstructible_starts_and_invalid_controls(self):
        row = shot()
        for i, value in [(3, 1), (4, 1), (5, 1.), (8, 1), (11, .04), (14, .5),
                         (19, np.nan), (24, .5), (25, .5), (34, 0), (38 + 17, 1),
                         (76 + 16, 0), (95 + 18, 0), (114 + 18, 1)]:
            bad = row.copy()
            bad[i] = value
            self.assertFalse(self.verifier.verify(bad, (1, True), (0, False)), i)
        self.assertFalse(self.verifier.verify(row[:100], (1, True), (0, False)))
        for bad in [(1, 1), (False, True), None, (2, True), (1,), (0, False)]:
            self.assertFalse(self.verifier.verify(row, bad, (0, False)))
            self.assertFalse(self.verifier.verify(row, (0, False), bad))
