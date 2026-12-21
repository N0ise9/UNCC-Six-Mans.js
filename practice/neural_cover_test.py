"""Only a defender changing a real concession into a clearance may teach recovery."""
from collections import Counter
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import RocketSim as rs

from arena import Controls
from neural_cover import Cover
from neural_features import POSITION, V4_WIDTH, V5_WIDTH, WIDTH
from neural_play import _Seat
from neural_trials import _car
from simulation import Simulation


class CoverTests(TestCase):
    def play(self, side=0, role="last", *, kickoff=False, away=False):
        sim = Simulation(671, 2, reference=True)
        sim._begin(kickoff)
        d = 1-2*side
        sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(50, 0, rs.RLConst.BALL_REST_Z),
                                               vel=rs.Vec(40, -d*2000, 0)))
        for i, car in enumerate(sim._cars):
            car.set_state(_car(-410, (2100 if away else -4250)*d, 17, .4*d, 120, 60) if i == side
                          else _car((i-1.5)*1580, 2400*d, 17, .01, 0, 10))
        sim._observe()
        seat = _Seat(side, sim.neural_frame(side, 130), role)
        cover, stats = Cover(), Counter()
        commands = [Controls()]*4
        for tick in range(59):
            cover.begin(sim, [seat])
            goal = sim.step_neural(*commands)
            state = sim.neural_frame(side)
            cover.observe(sim, commands, side, goal, stats)
            self.assertEqual(sim.neural_frame(side), state)
            if goal:
                break
            seat.advance(sim.neural_frame(side, 130-(tick+1)/15), False, role, commands[side])
        self.assertEqual(sim.frame(side).scores[1-side], 1)
        self.assertEqual(stats["position_conceded"], 1)
        return cover, stats

    def test_rewind_keeps_original_result_and_causal_history(self):
        for side in (0, 1):
            cover, stats = self.play(side)
            self.assertEqual(stats["position_retried"], 1)
            self.assertEqual(stats["position_rescued"], 1)
            self.assertEqual(stats["position_early"], 0)
            (x, y), = cover.lessons
            self.assertEqual(stats["position_frames"], len(x))
            self.assertTrue((y[:, 2:6] == -1).all())
            self.assertFalse(x.reshape(-1, WIDTH)[:, V4_WIDTH:V5_WIDTH].any())
            self.assertTrue(x[:, POSITION].any())
            np.testing.assert_array_equal(x[2:, WIDTH:], x[:-2, :WIDTH])
            self.assertTrue(any(np.array_equal(x[0], np.concatenate((s[-3], s[-1]))) for s in cover.starts))
            cover.reset()
            self.assertFalse(cover.history or cover.starts)
            self.assertEqual(len(cover.lessons), 1)

    def test_wrong_role_kickoff_or_rebound_never_supply_corrections(self):
        for kwargs in ({"role": "first", "away": True}, {"kickoff": True}):
            cover, stats = self.play(**kwargs)
            self.assertFalse(cover.lessons)
            self.assertFalse(stats["position_retried"])
        with patch("neural_cover._on_target", return_value=True):
            cover, stats = self.play()
            self.assertTrue(stats["position_retried"])
            self.assertFalse(cover.lessons)

    def test_teammate_finishing_the_clearance_cannot_teach_a_solo_save(self):
        step = Simulation.step_neural
        second_touches = []

        def assisted(sim, *controls):
            keeper_touch = sim.frame(0).touched
            goal = step(sim, *controls)
            if keeper_touch:
                second_touches.append(True)
                sim._frames[2] = replace(sim.frame(2), touched=True)
            return goal

        with patch.object(Simulation, "step_neural", assisted):
            cover, stats = self.play()
        self.assertTrue(second_touches)
        self.assertTrue(stats["position_retried"])
        self.assertFalse(cover.lessons)

    def test_original_and_coast_must_both_concede(self):
        original = Cover._run
        for reject in ("original", "coast"):
            def check(instance, start, moves, mode):
                return False if mode == reject else original(instance, start, moves, mode)
            with patch.object(Cover, "_run", check):
                cover, stats = self.play()
                self.assertTrue(stats["position_retried"])
                self.assertFalse(cover.lessons)
