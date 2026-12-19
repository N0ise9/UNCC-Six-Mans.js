"""Racing decisions must transfer to the uncued policy without paying for button presses."""
from collections import Counter
from dataclasses import replace
from math import pi
from random import Random
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Car, Controls, Frame
from neural_choices import Choices, race_example
from neural_features import EVENTS, INPUTS, PLAY, V3_WIDTH, V4_WIDTH, V5_WIDTH, WIDTH
from neural_races import advice, read
from neural_transfer import Moves
from simulation import Simulation


class RaceTests(TestCase):
    def setUp(self):
        self.me = Car(0, 0, (0, -1500, 17), (0, 870, 0), pi/2, 77)
        self.rival = Car(1, 1, (0, 2150, 17), (0, -840, 0), -pi/2, 50)
        self.low = Frame(0, self.me, (self.rival,), (0, 0, 93), (0, 0, 0))
        self.high = replace(self.low, ball=(0, 0, 680), velocity=(0, 0, 340))

    def test_forecast_changes_the_action_and_committed_cars_have_priority(self):
        self.assertTrue(advice(self.low)["boost"])
        self.assertFalse(advice(self.low)["jump"])
        self.assertTrue(advice(self.high)["jump"])
        self.assertTrue(advice(self.high)["boost"])
        for frame in (self.low, self.high):
            for car in (replace(self.me, boost=0), replace(self.me, yaw=-pi/2),
                        replace(self.me, demolished=True), replace(self.me, grounded=False)):
                self.assertIsNone(advice(replace(frame, me=car)))
            self.assertIsNone(advice(replace(frame, kickoff=True)))
            self.assertIsNone(advice(replace(frame, touched=True)))
            beaten = replace(self.rival, pos=(0, 650, 17))
            partner = replace(self.me, id=2, pos=(0, -700, 17))
            for leader in (partner, beaten):
                self.assertIsNone(advice(replace(frame, others=(leader,))))
                self.assertIsNotNone(read(replace(frame, others=(replace(leader, demolished=True),))))
        self.assertIsNone(advice(replace(self.low, others=())))
        self.assertIsNone(advice(replace(self.low, me=replace(self.me, vel=(0, 2290, 0)))))

    def test_both_outcomes_require_earlier_clean_contact_and_keep_real_history(self):
        rng, sim = Random(98), Simulation(548, 2, reference=True)
        for high in (False, True):
            for i in range(50):
                path = race_example(sim, 2, i % 4, rng, high)
                if path and path[0][0, PLAY.start + 3*EVENTS]:
                    break
            else:
                self.fail("No verified rolling route")
            x, y = path
            self.assertTrue((y[:, 6] == 1).any())
            self.assertEqual((y[:, 5] == 1).any(), high)
            self.assertTrue((y >= 0).all())
            for offset in (0, WIDTH):
                self.assertFalse(x[:, offset+V4_WIDTH:offset+V5_WIDTH].any())
            with patch("neural_choices._trial", side_effect=[(12, 220, [(0, 0, [1]*8)]), False]):
                self.assertIsNone(race_example(sim, 2, 0, rng, high))

    def test_sprint_needs_an_early_first_touch_and_uninterrupted_progress(self):
        for case in ("win", "late", "lost", "passive", "turnover", "stalled", "support"):
            with self.subTest(case=case):
                moves, stats, rewards = Moves(1, True), Counter(), [0.]
                sent = 23 if case == "late" else 15
                before = self.low
                for tick in range(1, sent + 13):
                    touched = tick == sent
                    car = replace(self.me, pos=(0, min(-125, -1500 + tick*92), 17),
                                  vel=(0, 920 if case == "passive" else 1800, 0))
                    gain = max(0, tick-sent) * (8 if case == "stalled" else 70)
                    after = replace(self.low, me=car, touched=touched, ball=(0, gain, 93),
                                    velocity=(0, 1100 if tick >= sent else 0, 0))
                    rival = (case == "lost" and tick == sent-1) or (case == "turnover" and tick == sent+4)
                    role = "second" if case == "support" else "first"
                    moves.step(tick, [before], [after], [Controls(boost=True, throttle=1.)],
                               [role], rival, 0, rewards, stats, lambda f, d: 0.)
                    before = after
                    if tick < sent + 12:
                        self.assertEqual(rewards, [0.])
                self.assertEqual(moves.useful, case == "win")
                self.assertEqual(rewards, [.09 if case == "win" else 0.])
                self.assertFalse(stats)

    def test_match_examples_are_bounded_and_leave_other_lessons_and_ppo_untouched(self):
        c, rng = Choices(), Random(13)
        x, y = np.zeros((960, INPUTS), np.float32), np.full((960, 8), -1)
        x[:, 34:36] = 1.
        x[:, PLAY.start + 3*EVENTS] = 1.
        x[:, V3_WIDTH + 6] = -1.
        y[::3, 5:7], y[1::3, 6], y[2::3, 5:7] = (1, 1), 1, (0, 0)
        x[:12, V4_WIDTH] = 1.
        c.observe(SimpleNamespace(states=x, teacher=y))
        self.assertEqual([len(bank) for bank in c.starts.values()], [256]*3)
        x[:] = y[:] = 0
        c.motion["speed_flip"] = [(np.ones((6, INPUTS)), np.ones((6, 8)))] * 8
        c.mix((x, y), rng)
        self.assertTrue(x[7::33, 35].all())
        self.assertFalse(x[7::33, V4_WIDTH].any())
        self.assertTrue(x[10::11].all())
        self.assertFalse(x[~np.isin(np.arange(len(x)) % 11, (7, 10))].any())
        self.assertEqual(Choices.report(Counter())[0]["match"]["decisions"], 0)
