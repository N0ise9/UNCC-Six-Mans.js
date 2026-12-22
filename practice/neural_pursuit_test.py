"""Repeat the same open-play race from either side of a native field."""
from collections import Counter
from dataclasses import replace
from math import pi
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import RocketSim as rs

from arena import Controls
from neural_features import INPUTS, V4_WIDTH, V5_WIDTH, WIDTH
from neural_match_lessons import MatchLessons, pace_report
from neural_play import _Seat, threat
from neural_pursuit import Pursuit, opportunity
from neural_rollouts import Fields
from neural_trials import _car
from simulation import Simulation


class PursuitTests(TestCase):
    def setUp(self):
        self.sim = Simulation(441, 1, reference=True)
        self.review = Pursuit()
        self.stats = Counter()

    def start(self, slot=0, rival=2800, gap=1650, fuel=55):
        sim = self.sim
        sim.fresh_cars()
        sim._begin(False)
        d = 1 - 2*slot
        sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(420, 0, rs.RLConst.BALL_REST_Z)))
        sim._cars[slot].set_state(_car(420, -gap*d, 17, d*pi/2+.14, 830, fuel))
        sim._cars[1-slot].set_state(_car(420-rival, 0, 17, 0, 950, 90))
        sim._observe()
        self.actions = [Controls(), Controls(throttle=1., boost=True)][::d]
        seat = _Seat(slot, sim.neural_frame(slot, 139), "first")
        for i in range(3):
            sim.step_neural(*self.actions)
            seat.advance(sim.neural_frame(slot, 139-(i+1)/15), False, "first", self.actions[slot])
        return seat

    def play(self, seat, danger=threat):
        sim = self.sim
        self.review.begin(sim, seat, self.stats)
        self.assertTrue(self.review.pending)
        for i in range(35):
            goal = sim.step_neural(*self.actions)
            state = sim.neural_frame(seat.slot)
            self.review.observe(sim, self.actions, goal, self.stats, danger)
            self.assertEqual(sim.neural_frame(seat.slot), state)
            if not self.review.pending:
                break
        self.assertFalse(self.review.pending)
        self.assertEqual(len(seat.history.frames), 4)

    def test_mirrored_wins_need_boost_only_against_faster_challenger(self):
        for slot in (0, 1):
            for rival, expected in ((2800, True), (3600, False)):
                seat = self.start(slot, rival)
                self.play(seat)
                x, y = self.review.lessons[-1]
                np.testing.assert_array_equal(x[0], np.concatenate((seat.now, seat.previous)))
                self.assertFalse(x.reshape(-1, WIDTH)[:, V4_WIDTH:V5_WIDTH].any())
                self.assertTrue((y[:, 2:6] == -1).all())
                self.assertTrue((y[:, 0] == 2).all())
                self.assertTrue((y[:, 1] == 1).any())
                self.assertEqual(bool((y[:, 6] == 1).any()), expected)
                self.assertLessEqual(len(x)-1, self.review.first-3)
        counts = pace_report(self.stats)["pursuit"]
        self.assertEqual((counts["cases"], counts["attempts"], counts["verified"], counts["powered"]),
                         (4, 4, 4, 2))

    def test_no_challenge_during_kickoff_or_if_teammate_is_closer(self):
        f = self.start().frame
        self.assertTrue(opportunity(f))
        self.assertFalse(opportunity(replace(f, kickoff=True)))
        self.assertFalse(opportunity(replace(f, touched=True)))
        mate = replace(f.me, id=42, pos=(420, -520, 17))
        self.assertFalse(opportunity(replace(f, others=(*f.others, mate))))

    def test_reject_late_races_passive_contacts_danger_and_original_wins(self):
        self.play(self.start(rival=2200))
        with patch.object(self.review, "_coasts_to_ball", return_value=True):
            self.play(self.start())
        self.play(self.start(), lambda *args: .2)
        seat = self.start()
        self.actions[0] = Controls(throttle=1., steer=-1., boost=True)
        self.actions[1] = Controls(throttle=-1.)
        self.play(seat)
        self.assertEqual(self.stats["pursuit_attempts"], 3)
        self.assertFalse(self.review.lessons)

    def test_fuel_mask_and_one_time_handoff_to_mixed_minibatches(self):
        fields, bank = Fields([1], ["matches"]), MatchLessons()
        arena = fields.arenas[0]
        arena.review = Pursuit()
        arena.pursuit = self.review
        self.assertIsNone(bank.pursuit.sample(32, Random(2)))
        for i in range(8):
            self.play(self.start(i%2, 3690+i*20, 1650+i*10, fuel=0))
        aerial, paths, cover, finishes = fields.take_lessons()
        self.assertFalse(finishes)
        self.assertFalse(cover)
        self.assertFalse(aerial)
        self.assertEqual(len(paths), 8)
        self.assertEqual(fields.take_lessons(), ([], [], [], []))
        bank.pursuit.paths.extend(paths)
        x, y = bank.pursuit.sample(192, Random(1))
        self.assertEqual(x.shape, (192, INPUTS))
        self.assertTrue((y[:, 6] == -1).all())
        self.assertEqual(int((y[:, 0] == 2).sum()), self.stats["pursuit_frames"])
        self.assertTrue((x[y[:, 0] == -1] == 0).all())

    def test_new_lessons_rehearse_defense_in_the_same_batch(self):
        lessons = MatchLessons()
        path = np.ones((12, INPUTS), np.float32), np.ones((12, 8), np.int64)
        for i in range(8):
            lessons.pursuit.paths.append(path)
            lessons.refuel.paths[i] = path

        def batch():
            return {name: (size, sample) for name, size, sample in
                    lessons.sample(3, Random(7), None) if sample is not None}

        self.assertFalse(batch())
        lessons.saves.retained.extend([path] * 8)
        mixed = batch()
        for name in ("pursuit", "refuel", "save_keep"):
            size, (x, y) = mixed[name]
            self.assertEqual((size, len(x), len(y)), (4, 12, 12))
