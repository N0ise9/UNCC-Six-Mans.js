"""A controller must only receive information already observed by that seat."""
from dataclasses import replace
from unittest import TestCase

import numpy as np

from arena import Car, Frame
from neural_memory import BINS, EVENTS, TRAITS, SIZE, Memory


ME = Car(0, 0, (0., -2000., 17.), (0., 800., 0.), 1.57, 60.)
MATE = replace(ME, id=2, pos=(1250., -700., 17.))
RIVAL = replace(ME, id=1, team=1, pos=(0., 1000., 17.), vel=(0., -1100., 0.))


def scene(t, others=(MATE, RIVAL)):
    return Frame(t, ME, others, (0., 0., 93.), (0., 0., 0.))


def events(row):
    return np.asarray(row[:BINS * EVENTS]).reshape(BINS, EVENTS)


def traits(row):
    return np.asarray(row[BINS * EVENTS:]).reshape(5, TRAITS)


class MemoryTests(TestCase):
    def test_chronology_and_expiry(self):
        memory = Memory()
        self.assertEqual(memory.observe(scene(0)), [0.] * SIZE)
        for tick in range(1, 161):
            # A short excursion visible only around t=1s.
            row = memory.observe(replace(scene(tick / 8), ball=(3000. if tick <= 8 else 0., 0., 93.)))
            if tick == 16:
                summary = events(row)
                np.testing.assert_array_equal(summary[:, 0], [0, 0, 0, 1, 1, 1])
                self.assertGreater(summary[3, 1], .6)
                self.assertEqual(summary[-1, 1], 0.)
            if tick == 96:
                self.assertGreater(events(row)[0, 1], 0.)
        np.testing.assert_array_equal(events(row)[:, 1], 0.)
        self.assertLessEqual(len(memory.timeline), 8 * 15 + 64)

    def test_matching_final_positions_preserve_different_runs(self):
        def approach(sign):
            memory = Memory()
            for tick in range(61):
                left = max(0., 3. - tick / 15)
                mate = replace(MATE, pos=(0., -1100. - sign * 300 * left, 17.),
                               vel=(0., sign * 300. if left else 0., 0.))
                row = memory.observe(scene(tick / 15, (mate, RIVAL)))
            return events(row), traits(row)
        forward, coming = approach(1)
        backward, leaving = approach(-1)
        np.testing.assert_allclose(forward[-1], backward[-1])
        self.assertFalse(np.allclose(forward, backward))
        self.assertGreater(coming[0, 1], leaving[0, 1])

    def test_match_profiles_follow_identity_after_crossing(self):
        memory = Memory()
        retreat = replace(RIVAL, id=3, pos=(0., 1300., 17.), vel=(0., 1100., 0.))
        for tick in range(9):
            row = memory.observe(scene(tick / 8, (RIVAL, retreat)))
        self.assertEqual(traits(row)[2, 2], 1.)
        self.assertEqual(traits(row)[3, 3], 1.)
        crossed = replace(retreat, pos=(0., 900., 17.))
        row = memory.observe(scene(1.125, (RIVAL, crossed)))
        self.assertEqual(traits(row)[2, 3], 1.)
        self.assertEqual(traits(row)[3, 2], 1.)
        np.testing.assert_array_equal(traits(row)[[0, 1, 4]], 0.)
        # A new player may take the same slot. No transferred history.
        row = memory.observe(scene(1.25, (RIVAL, replace(crossed, id=7))))
        np.testing.assert_array_equal(traits(row)[2], 0.)
        self.assertGreater(traits(row)[3, 0], 0.)

    def test_match_and_play_boundaries(self):
        memory = Memory()
        for tick in range(161):
            row = memory.observe(scene(tick / 8))
        saved = traits(row)[2, 0]
        memory.clear_play()
        row = memory.observe(scene(23.))
        np.testing.assert_array_equal(events(row), 0.)
        self.assertEqual(traits(row)[2, 0], saved)
        self.assertEqual(traits(row)[2, 1], 0.)
        self.assertEqual(memory.observe(scene(0)), [0.] * SIZE)
        memory.observe(scene(.125))
        memory.clear()
        self.assertEqual(memory.observe(scene(.25)), [0.] * SIZE)

    def test_real_turnaway_and_reset_after_contact(self):
        def cue(middle):
            memory = Memory()
            memory.observe(scene(0))
            memory.observe(scene(.125))
            memory.observe(scene(.25, (middle,)))
            away = replace(RIVAL, vel=(0., 1100., 0.))
            return traits(memory.observe(scene(.375, (away,))))[2, 4]
        self.assertGreater(cue(RIVAL), 0.)
        self.assertEqual(cue(replace(RIVAL, pos=(0., 150., 17.))), 0.)
        self.assertEqual(cue(replace(RIVAL, demolished=True)), 0.)

    def test_ball_overtaking_a_straight_run_is_not_a_withdrawal(self):
        memory = Memory()
        memory.observe(scene(0))
        memory.observe(scene(.125))
        for i in range(1, 5):
            row = memory.observe(replace(scene(.125 * (i + 1)), ball=(320., 450. * i, 93.)))
        self.assertGreater(traits(row)[2, 3], 0.)
        self.assertEqual(traits(row)[2, 4], 0.)

    def test_no_inferred_boost_expenditure_across_a_gap(self):
        memory = Memory()
        memory.observe(scene(0))
        row = memory.observe(scene(.125, (MATE, replace(RIVAL, boost=57.))))
        spent = traits(row)[2, 6]
        self.assertGreater(spent, 0.)
        row = memory.observe(scene(4., (MATE, replace(RIVAL, boost=0.))))
        self.assertEqual(traits(row)[2, 6], spent)
        np.testing.assert_array_equal(events(row), 0.)

    def test_possible_pass_ignored_if_opponent_intervened(self):
        def exchange(rival):
            memory = Memory()
            memory.observe(replace(scene(0), touched=True))
            memory.observe(scene(.125, (MATE, rival)))
            receiver = replace(MATE, pos=(0., 150., 17.), vel=(0., 0., 0.))
            return events(memory.observe(scene(.25, (receiver, RIVAL))))[-1, -1]
        self.assertGreater(exchange(RIVAL), 0.)
        self.assertEqual(exchange(replace(RIVAL, pos=(0., 150., 17.))), 0.)

    def test_direction_and_frame_rate_invariance(self):
        def play(hz, sign):
            def mirror(c):
                def vec(x, y, z):
                    return x * sign, y * sign, z
                return replace(c, team=c.team if sign == 1 else 1 - c.team, pos=vec(*c.pos), vel=vec(*c.vel))
            memory = Memory()
            for tick in range(16 * hz + 1):
                row = memory.observe(Frame(tick / hz, mirror(ME), (mirror(RIVAL), mirror(MATE)),
                                           (90 * sign, 300 * sign, 93.), (250 * sign, 710 * sign, 0.)))
            return row
        np.testing.assert_allclose(play(15, -1), play(15, 1))
        np.testing.assert_allclose(play(8, 1), play(15, 1), atol=2e-4)
