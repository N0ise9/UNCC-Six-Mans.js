"""Match planner must be safe on both teams and learn from verified outcomes."""
from collections import Counter
from dataclasses import replace
from math import pi
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from arena import Car, Controls, Frame
from match_outcomes import Outcomes
from match_touch import WIDTH, Feedback, Forecast, choose, evaluate
from tests.match.test_match_outcomes import field


class Preview(TestCase):
    weights = np.zeros((1, WIDTH), np.float32)

    def test_trials_are_isolated_and_leave_a_straight_shot_on_target(self):
        for side in (0, 1):
            d = 1-2*side
            me = Car(0, side, (0., -525.*d, 17.), (0., 1350.*d, 0.), d*pi/2, 50.)
            f = Frame(1., me, (), (0., 0., 93.), (0., d*100., 0.))
            counts = Counter()
            action = Controls(1., .75)
            def plan(frame, command=action):
                return choose(frame, "ground", command, None, None, self.weights, counts)
            first, second = plan(f), plan(f)
            self.assertEqual(first.command, second.command)
            np.testing.assert_allclose(first.features, second.features, atol=1e-5)
            self.assertLess(abs(first.command.steer), .1)
            self.assertEqual(first.features[5], 1.)
            self.assertEqual(counts["touchPlans"], 2)
            self.assertLessEqual(counts["touchTrials"], 18)
            rival = replace(me, id=1, team=1-side, pos=(0., 335.*d, 17.),
                            vel=(0., -1500.*d, 0.), yaw=-me.yaw)
            self.assertIsNone(plan(replace(f, others=(rival,))))
            self.assertIsNone(plan(replace(f, kickoff=True)))
            self.assertIsNone(plan(replace(f, me=replace(me, grounded=False))))
            self.assertIsNone(plan(f, Controls(jump=True)))
            self.assertEqual(counts["touchPlans"], 2)
            own = (5, (0., -3500.*d, 93.), (0., -1650.*d, 0.), me.pos, me.vel)
            self.assertIsNone(evaluate(f, own, 12, "ground", None, .4, self.weights, action))


class Labels(TestCase):
    def setUp(self):
        self.counts = Counter()
        self.feedback = Feedback(self.counts)
        self.out = Outcomes(0)
        self.proposal = Forecast(Controls(), np.ones(WIDTH, np.float32), 10., 5)

    def play(self, tick, before, after, proposal=None):
        seats = [SimpleNamespace(proposal=proposal), SimpleNamespace(proposal=None),
                 SimpleNamespace(proposal=None)]
        self.out.step(before, after, ["ground"]*3, tick, self.counts,
                      feedback=self.feedback, seats=seats)
        self.feedback.expire(tick, after[0].scores != (0, 0))

    def test_confirm_shot_once(self):
        touch = field(3500, 1600, touched=(0,))
        self.play(0, field(3400, 0), touch, self.proposal)
        self.assertEqual(self.feedback.rows, [])
        self.play(3, touch, field(3830, 1600))
        self.play(15, field(5000, 1600), field(5230, 1600, scores=(1, 0)))
        self.assertEqual([r[1] for r in self.feedback.rows], [1.])
        self.assertEqual(self.counts["touchShots"], 1)

    def test_receiver_must_actually_control_pass(self):
        launch = field(0, 1250, touched=(0,))
        self.play(0, field(-80, 0), launch, self.proposal)
        self.play(8, field(630, 1250), field(685, 660, touched=(2,), close=(2,)))
        self.assertEqual(self.counts["completedPasses"], 1)
        self.assertEqual(self.counts["touchKeeps"], 1)
        self.assertEqual([r[1] for r in self.feedback.rows], [1.])

    def test_deflection_does_not_turn_attempt_into_success(self):
        touch = field(3500, 1600, touched=(0,))
        self.play(0, field(3400, 0), touch, self.proposal)
        self.play(1, field(3600, 1600), field(3700, -1500, touched=(1,)))
        self.assertFalse(self.feedback.rows)
        self.feedback.expire(42, False)
        self.assertEqual([r[1] for r in self.feedback.rows], [0.])
        self.assertEqual(self.counts["touchPredictions"], 1)

    def test_no_speculative_or_unattributable_labels(self):
        for i, (kick, touched) in enumerate([(True, (0,)), (False, (0, 1)), (False, (2,)), (False, ())]):
            self.play(i, field(0, 0, kickoff=kick), field(40, 620, touched=touched), self.proposal)
        self.play(9, field(500, 0), field(600, 850, touched=(0,)), replace(self.proposal, tick=40))
        self.feedback.expire(10, True)
        self.assertFalse(self.feedback.rows)
