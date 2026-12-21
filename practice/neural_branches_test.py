"""Native replays of alternative challenges without modifying the learner's play."""
from collections import Counter
from dataclasses import replace
from math import pi
from random import Random
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import RocketSim as rs
import torch

from arena import Controls
from neural_branches import Review, fork, proposals
from neural_features import INPUTS, V4_WIDTH, V5_WIDTH
from neural_match_lessons import MatchLessons
from neural_model import Agent, log_probs
from neural_play import _Seat, threat
from neural_ppo import Rollout, learn, objective
from simulation import Simulation
from neural_trials import _car


class BranchTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.sim = Simulation(441, 1, reference=True)
        self.review = Review()
        self.stats = Counter()

    def setup_play(self, slot=0, fuel=42, gap=1180):
        sim = self.sim
        sim.fresh_cars()
        sim._begin(False)
        d = 1 - 2 * slot
        # Avoid the midfield pad at y = +/-1024 during the three-tick run-up.
        sim._cars[slot].set_state(_car(0, (600-gap)*d, 17, d*pi/2, 1120, fuel))
        sim._cars[1-slot].set_state(_car(1600, 3150*d, 17, -d*pi/2, 300, 38))
        sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, 600*d, 490), vel=rs.Vec(0, 0, 90)))
        sim._observe()
        seat = _Seat(slot, sim.neural_frame(slot, 140), "first")
        self.inputs = [Controls(throttle=1.)] * 2
        for i in range(3):
            sim.step_neural(*self.inputs)
            seat.advance(sim.neural_frame(slot, 140-(i+1)/15), False, "first", self.inputs[slot])
        return seat

    def replay(self, slot, fuel, gap):
        seat = self.setup_play(slot, fuel, gap)
        expected = np.concatenate((seat.now, seat.previous))
        self.review.begin(self.sim, seat, self.stats)
        for i in range(25):
            self.sim.step_neural(*self.inputs)
            tick = self.sim._arena.tick_count
            self.review.observe(self.sim, self.inputs, False, self.stats, threat)
            self.assertEqual(self.sim._arena.tick_count, tick)
        self.assertFalse(self.review.pending)
        self.assertEqual(len(seat.history.frames), 4)
        x, y = self.review.lessons[-1]
        np.testing.assert_array_equal(x[0], expected)
        self.assertFalse(x[:, V4_WIDTH:V5_WIDTH].any())
        self.assertTrue(np.any((x[:, 35] == 1) & (y[:, 5] == 1)))
        if not fuel:
            self.assertEqual(seat.frame.me.boost, 0)
            self.assertTrue((y[:, 6] == -1).all())

    def test_two_teams_and_recreated_car_ids_with_and_without_boost(self):
        for slot in (0, 1):
            for fuel in (0, 42):
                self.replay(slot, fuel, 1180)
        self.assertEqual(self.stats["branch_verified"], 4)
        self.assertEqual(self.stats["branch_frames"], sum(len(x) for x, _ in self.review.lessons))

    def test_reject_shortened_play_or_touch_by_our_team(self):
        for touched in (False, True):
            seat = self.setup_play()
            self.review.begin(self.sim, seat, self.stats)
            for i in range(14 if touched else 5):
                self.sim.step_neural(*self.inputs)
                if touched and i == 11:
                    self.sim._frames[0] = replace(self.sim.frame(0), touched=True)
                self.review.observe(self.sim, self.inputs, i == (13 if touched else 4), self.stats, threat)
        self.assertEqual(self.stats["branch_cases"], 2)
        self.assertEqual(self.stats["branch_attempts"], 0)
        self.assertFalse(self.review.lessons)

    def test_reject_comparable_ground_play(self):
        seat = self.setup_play()
        self.review.begin(self.sim, seat, self.stats)
        with patch.object(self.review, "_trial", side_effect=lambda *args:
                          (8, []) if len(args) == 2 else False):
            for _ in range(25):
                self.sim.step_neural(*self.inputs)
                self.review.observe(self.sim, self.inputs, False, self.stats, threat)
        self.assertFalse(self.review.lessons)

    def test_native_state_is_independent(self):
        seat = self.setup_play()
        sim = fork(self.sim)
        sim.step_neural(Controls(boost=True, jump=True), Controls())
        self.assertEqual(self.sim.neural_frame(0, seat.frame.remaining), seat.frame)
        self.assertIsNot(self.sim._last_contact, sim._last_contact)
        self.assertIsNot(self.sim._inputs[0], sim._inputs[0])
        self.assertEqual(self.sim._arena.tick_count + 8, sim._arena.tick_count)
        self.assertFalse(proposals(replace(seat.frame, kickoff=True)))

    def test_rehearsal_keeps_active_labels_only_without_mutating_bank(self):
        lessons, actor = MatchLessons(), Agent()
        self.assertIsNone(lessons.branches(120, Random(3), actor))
        for slot in (0, 1):
            for gap in (1060, 1180, 1350):
                self.replay(slot, 42, gap)
        lessons.paths.extend(self.review.lessons)
        stored = np.concatenate([y for x, y in lessons.paths]).copy()
        x, y = lessons.branches(120, Random(3), actor)
        self.assertEqual(x.shape, (120, INPUTS))
        self.assertEqual(np.count_nonzero(x[:, 2]), len(stored))
        self.assertTrue((y[x[:, 2] == 0] == -1).all())
        pred = actor.action_logits(torch.from_numpy(x)).argmax(-1).numpy()
        self.assertFalse(np.any(pred == y))
        np.testing.assert_array_equal(stored, np.concatenate([y for x, y in lessons.paths]))

    def test_minibatch_accounting_ignores_padding_and_unapplied_batches(self):
        agent = Agent()
        data, lessons = Mock(), Mock()
        data.sample.return_value = None
        def samples(size):
            states = np.full((4*size, INPUTS), size, np.float32)
            targets = np.full((4*size, 8), -1, np.int64)
            targets[::size, 5] = 1
            return states, targets
        lessons.sample.return_value = (("ground", 2, samples(2)), ("branch", 4, samples(4)),
                                       ("air", 4, None))
        x, y = torch.randn(6, INPUTS), torch.zeros(6, 8, dtype=torch.long)
        with torch.no_grad():
            logits, value, _ = agent(x)
            old = log_probs(logits, y)[0]
        rollout = Rollout(x.numpy(), y.numpy(), (old + 5).numpy(), value.numpy(),
                          np.ones(6, np.float32), y.numpy())
        metrics = Counter()
        with patch("neural_ppo.objective", wraps=objective) as seen:
            steps, _ = learn(agent, torch.optim.Adam(agent.parameters(), lr=0.), rollout, data,
                             Random(), 600000, "cpu", lambda: None, minibatch=3, epochs=2,
                             lessons=lessons, actor=agent, replay_metrics=metrics)
        self.assertEqual(steps, 1)
        self.assertEqual(metrics, Counter(ground_used=1, branch_used=1))
        _, states, actions, _, _, _, teachers, *_ = seen.call_args.args
        self.assertEqual((len(states), len(actions), len(teachers)), (9, 3, 9))
