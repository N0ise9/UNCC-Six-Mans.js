"""Kickoff regressions, separate from open-play shot and goal metrics."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Controls
import match_freedom as policy
from match_free_play import play
from match_openings import Challenger, CONTEST, Opening, SETTLE, WAIT, advantage
from simulation import Simulation
from tests.match.test_match_free_play import zeros


def spawn(size=1):
    sim = Simulation(3, size)
    sim.reset("kickoff")
    return [sim.frame(i) for i in range(2*size)]


def shot(frames, direction):
    return [replace(f, ball=(0., direction*2800., 100.), velocity=(0., direction*3000., 0.),
                    kickoff=False) for f in frames]


class Pressure(TestCase):
    def test_only_rival_taker_is_delayed_at_physics_rate_until_contact(self):
        for team in (0, 1):
            sim = Simulation(1, 3)
            sim.reset("kickoff")
            frames = [sim.frame(i) for i in range(6)]
            delays = set()
            for seed in range(32):
                opp = Challenger(frames, team, seed)
                self.assertEqual(opp.slot % 2, team)
                delay = len(opp.delay)
                delays.add(delay)
                for tick in range(33):
                    cmds = [Controls(throttle=(tick+1)/40.)]*6
                    opp.apply(frames, cmds)
                    selected = cmds.pop(opp.slot)
                    self.assertEqual(cmds, [Controls(throttle=(tick+1)/40.)]*5)
                    self.assertEqual(selected.throttle, max(0., (tick-delay+1)/40.))
                    self.assertEqual(selected.steer, opp.offset if 16 <= tick-delay < 24 else 0.)
                released = [Controls(jump=True)]*6
                opp.apply([replace(f, kickoff=False) for f in frames], released)
                self.assertTrue(all(a.jump for a in released))
            self.assertEqual(delays, set(range(8)))


class Results(TestCase):
    def test_first_touch_that_sets_up_the_other_team_is_a_loss_on_both_colors(self):
        for side in (0, 1):
            frames = spawn(3)
            opening = Opening(frames, side, 100)
            counts, credit = Counter(), []
            record = lambda *row: credit.append(row)
            d = frames[side].me.direction
            hits = {side: 211}
            self.assertFalse(opening.step(129, shot(frames, d), hits, counts, record))
            hits[1-side] = 213
            self.assertFalse(opening.step(129+SETTLE-1, shot(frames, -d), hits, counts, record))
            self.assertFalse(credit or counts)
            self.assertTrue(opening.step(129+SETTLE, shot(frames, -d), hits, counts, record))
            self.assertEqual(counts, Counter(games=1, losses=1, first=1))
            self.assertEqual(len(credit), 3)
            self.assertTrue(all(when == 129 and amount < 0. for _, when, amount in credit))
            self.assertEqual(min(credit, key=lambda r: r[2])[0], opening.taker)

    def test_goal_overrides_forecast_even_before_the_settling_deadline(self):
        frames = spawn()
        after = [replace(f, scores=(1, 0)) for f in shot(frames, -1)]
        for side, result in enumerate(("wins", "losses")):
            opening, counts, amounts = Opening(frames, side, 0), Counter(), []
            self.assertTrue(opening.step(31, after, {1: 15}, counts, lambda i, t, r: amounts.append(r)))
            self.assertEqual(counts[result], 1)
            self.assertEqual(amounts, [.45 if not side else -.45])

    def test_unanswered_timing_and_graded_cost_without_a_flat_contact_reward(self):
        frames = spawn()

        def assess(gap, delay):
            out = list(frames)
            out[0] = replace(out[0], me=replace(out[0].me, pos=(0., -gap, 17.)))
            opening, counts, amounts = Opening(frames, 0, 0), Counter(), []
            record = lambda i, t, r: amounts.append(r)
            self.assertFalse(opening.step(30, out, {1: 231}, counts, record))
            self.assertTrue(opening.step(30+SETTLE, shot(frames, -1), {1: 231, 0: 231+delay}, counts, record))
            return counts["unanswered"], amounts[0]

        self.assertEqual(assess(500, 0), assess(500, CONTEST))
        near, far = assess(500, CONTEST+1), assess(1800, CONTEST+1)
        self.assertEqual((near[0], far[0]), (1, 1))
        self.assertLess(far[1], near[1])
        self.assertLess(near[1], assess(500, 0)[1])
        self.assertLess(assess(4608, CONTEST+1)[1], assess(2500, CONTEST+1)[1])
        self.assertEqual(assess(5200, CONTEST+1)[1], assess(6500, CONTEST+1)[1])

    def test_controlled_back_pass_beats_territory_and_stall_is_bounded(self):
        frames = spawn()
        out = [replace(f, ball=(0., -1200., 93.), kickoff=False) for f in frames]
        out[0] = replace(out[0], me=replace(out[0].me, pos=(0., -1300., 17.)))
        self.assertGreater(advantage(out, 0), .25)
        self.assertAlmostEqual(advantage(out, 0), -advantage(out, 1))
        opening, counts, amounts = Opening(frames, 0, 50), Counter(), []
        for tick in range(WAIT):
            done = opening.step(50+tick, frames, {}, counts, lambda i, t, r: amounts.append(r))
            self.assertEqual(done, tick == WAIT-1)
        self.assertEqual(counts, Counter(games=1, neutral=1, stalled=1))
        self.assertEqual(amounts, [-.25])

    def test_held_out_physics_cannot_supply_training_samples(self):
        actor = policy.Direct(zeros(policy.SHAPES))
        with patch("match_opponents.opponent", return_value=lambda f, fresh: [Controls()]):
            result = play(Path(), None, actor, 1, 1, "kickoff", 22, 6, False, kickoff_test=True)
        self.assertEqual(result["kickoffs"], Counter(games=1, neutral=1, stalled=1))
        self.assertEqual(result["counts"]["decisions"], WAIT)
        self.assertEqual(result["paths"], [])
        for start, seconds, train in (("midfield", 6, False), ("kickoff", 1, False), ("kickoff", 6, True)):
            with self.assertRaises(ValueError):
                play(Path(), None, actor, 1, 1, start, 22, seconds, train, kickoff_test=True)


class Inputs(TestCase):
    def test_only_assisted_taker_uses_fine_scale_and_ppo_keeps_unmodified_samples(self):
        w = zeros(policy.SHAPES)
        x = np.zeros(policy.INPUTS, np.float32)
        x[13] = 1.
        cmd, record = policy.sample(w, x, np.random.default_rng(2))
        x[26] = .5
        support, other = policy.sample(w, x, np.random.default_rng(2))
        np.testing.assert_array_equal(record[1], other[1])
        self.assertAlmostEqual(cmd.steer, .02*support.steer)
        self.assertAlmostEqual(cmd.pitch, .002*support.pitch)
        self.assertAlmostEqual(cmd.yaw, .002*support.yaw)
        self.assertAlmostEqual(cmd.roll, .002*support.roll)
        self.assertEqual((cmd.jump, cmd.boost, cmd.handbrake),
                         (support.jump, support.boost, support.handbrake))
        x[13] = x[26] = 0.
        self.assertEqual(policy.sample(w, x, np.random.default_rng(2))[0], support)
        # A monotonic response still reaches both extremes on every axis.
        u = np.linspace(-1., 1., 1001)
        values = np.stack([policy._opening_action(np.full(8, v))[:5] for v in u])
        np.testing.assert_allclose(values[0], -1.)
        np.testing.assert_allclose(values[-1], 1.)
        self.assertTrue(np.all(np.diff(values, axis=0) > 0))
