"""Selection, isolation and on-policy comparison of identical launch points."""
from unittest import TestCase

import numpy as np
import torch

import league_branches as branches
from league_design_sim import Step, starts


def source(mode=2, n=1500):
    rows = np.zeros((n, 16+42*mode), np.float32)
    rows[:, 0] = np.arange(n)/30.
    rows[:, 1] = mode
    rows[:, 3] = 300.-rows[:, 0]
    rows[:, 9] = 330.
    cars = rows[:, 16:].reshape(n, 2*mode, 21)
    cars[..., 0] = np.arange(2*mode)*530.
    cars[..., 1] = -1300.
    cars[..., 2] = 17.
    cars[..., 4] = 800.
    cars[..., 9] = 1.
    cars[..., 13] = 75.
    return rows, cars

def populate(cars, kind):
    for i in range(70, len(cars)-25, 140):
        cars[i:i+6, 0, {"air": 16, "jump": 16, "boost": 17, "handbrake": 18}[kind]] = 1.
        if kind == "air":
            cars[i:i+10, 0, 1:3] = [-115., 210.]
            cars[i:i+10, 0, 5] = 300.


def simulated(info, ticks=12):
    n = len(info.actors)*4*2*info.mode
    rows = []
    for _ in range(ticks):
        x = torch.zeros(n, 21)
        x[:, 2] = 17./2050.
        x[:, 11] = 1.
        x[:, 16] = 1900./10400.
        active = torch.ones(n, dtype=torch.bool)
        rows.append(Step(x, x.clone(), torch.empty(0), torch.zeros(n, 8), torch.zeros(n, 8),
                         torch.zeros(n), torch.zeros(n), torch.zeros(n),
                         active, active.clone(), ~active))
    return rows


class Approaches(TestCase):
    def test_four_exact_physical_starts_and_no_later_input(self):
        for size in (1, 2, 3):
            frames, cars = source(size)
            populate(cars, "air")
            before = frames.copy()
            initial, info = branches.prepare(frames, 42, "cpu", targeted=True, focus="air")
            states, clock = initial
            np.testing.assert_array_equal(frames, before)
            self.assertEqual(size, info.mode)
            self.assertEqual(len(set(info.origins)), len(info.origins))
            self.assertEqual(len(states), 64)
            self.assertEqual(states.shape[1], 9+19*2*size)
            self.assertGreater(info.kinds.count("air"), len(info.kinds)//2)
            self.assertIn(False, info.observed)
            self.assertIn(True, info.observed)
            for i, origin in enumerate(info.origins):
                group = slice(4*i, 4*i+4)
                for value in (states, clock):
                    torch.testing.assert_close(value[group], value[4*i].expand_as(value[group]))
                np.testing.assert_array_equal(states[4*i, :9].numpy(), frames[origin, 7:16])
                np.testing.assert_array_equal(clock[4*i].numpy(), frames[origin, 3:6])
                actor = info.actors[i]
                pose = states[4*i, 9:].reshape(2*size, 19)[actor]
                np.testing.assert_array_equal(pose[:6].numpy(), cars[origin, actor, :6])
                self.assertEqual(pose[2], 17.)
                if info.observed[i] and info.kinds[i] == "air":
                    lifts = np.flatnonzero(cars[:, actor, 5] > 0)
                    lead = frames[lifts, 0]-frames[origin, 0]
                    self.assertTrue(((lead >= .25) & (lead <= 2.)).any())

    def test_start_api_backwards_compatible_and_reproducible(self):
        frames, _ = source()
        original = starts(frames, 12, 81, "cpu")
        x, t, indices = starts(frames, 12, 81, "cpu", return_indices=True)
        torch.testing.assert_close((x, t), original)
        np.testing.assert_array_equal(frames[indices, 3:6], t.numpy())
        first, a = branches.prepare(frames, 55, "cpu")
        again, b = branches.prepare(frames, 55, "cpu")
        self.assertEqual(a, b)
        torch.testing.assert_close(first, again)
        self.assertNotEqual(a.origins, branches.prepare(frames, 99, "cpu")[1].origins)

    def test_weak_skill_focus_balances_observed_and_pass_through(self):
        for kind in branches.KINDS:
            frames, cars = source()
            populate(cars, kind)
            _, info = branches.prepare(frames, 51, "cpu", targeted=True, focus=kind)
            chosen = [y for k, y in zip(info.kinds, info.observed) if k == kind]
            self.assertGreater(len(chosen), 8)
            self.assertIn(False, chosen)
            self.assertIn(True, chosen)
        with self.assertRaises(ValueError):
            branches.prepare(frames, 1, "cpu", focus="unknown")

    def test_no_future_cues_across_cuts_and_no_false_negative_with_missing_controls(self):
        frames, cars = source(n=230)
        cars[..., 16:19] = np.nan
        self.assertIsNone(branches.prepare(frames, 8, "cpu"))
        cars[..., 16:19] = 0.
        cars[70:, 0, 17] = 1.
        chosen = np.array([40])
        positive, _, _, _ = branches._situations(frames, chosen)
        self.assertTrue(positive["boost"][0, 0])
        for column in (0, 2, 4, 5, 6):
            changed = frames.copy()
            changed[55:, column] += 1.
            positive, negative, _, _ = branches._situations(changed, chosen)
            self.assertFalse(positive["boost"].any() or negative["boost"].any())
        frames[:, 6] = 1.
        self.assertIsNone(branches.prepare(frames, 5, "cpu"))

    def test_pass_through_requires_a_reachable_setup(self):
        frames, cars = source()
        yes, no, _, _ = branches._situations(frames, np.array([1]))
        self.assertTrue(no["air"].any())
        self.assertFalse(yes["air"].any())
        cars[:, :, 4] = -2000.
        cars[:, :, 1] = -3100.
        _, no, _, _ = branches._situations(frames, np.array([1]))
        self.assertFalse(no["air"].any())


class Comparisons(TestCase):
    def test_matched_follow_up_has_consequences_but_only_the_varied_commands_get_extra_credit(self):
        info = branches.Branches(1, (0,), (0,), ("boost",), (False,))
        rows = simulated(info, ticks=96)
        end = branches.LOOKAHEAD
        rows[end].earned[0] = 10.
        change, stats = branches.analyze(rows, info)
        self.assertFalse(change.any())
        self.assertEqual(stats["diverged"], 0)
        rows[end-1].earned[0] = .1
        change, stats = branches.analyze(rows, info)
        credits = change.reshape(96, -1)
        self.assertTrue((credits[:branches.EXPLORE_TICKS, 0] > 0).all())
        self.assertFalse(credits[branches.EXPLORE_TICKS:].any())
        self.assertAlmostEqual(float(credits[0, 0]), .01*.996**(end-1))
        rows[end].value[0] = -2.
        self.assertFalse(branches.analyze(rows, info)[0].any())
        rows[end-1].terminal[0] = True
        torch.testing.assert_close(branches.analyze(rows, info)[0], change)

    def test_replay_evidence_cannot_supply_a_reward_or_change_the_advantage(self):
        info = branches.Branches(1, (0,), (45,), ("air",), (True,))
        rows = simulated(info)
        rows[-1].earned[0] = .15
        reference, stats = branches.analyze(rows, info)
        other = info._replace(origins=(178,), kinds=("jump",), observed=(False,))
        changed, comparisons = branches.analyze(rows, other)
        torch.testing.assert_close(reference, changed, rtol=0., atol=0.)
        self.assertNotEqual(stats["opportunities"], comparisons["opportunities"])
        self.assertTrue(reference[0] > 0.)
        rows[0].active[2::2] = False
        unavailable, counts = branches.analyze(rows, info)
        self.assertFalse(unavailable.any())
        self.assertEqual((counts["diverged"], counts["better"]), (0, 0))

    def test_only_selected_actors_credit_terminal_once_and_ignore_respawn(self):
        info = branches.Branches(2, (1, 3), (4, 9), ("boost", "jump"), (True, False))
        rows = simulated(info)
        rows[2].earned[1] = .09
        rows[2].terminal[1] = True
        rows[4].earned[1] = 90.
        rows[3].active[5] = False
        rows[5].earned[5] = 90.
        rows[1].earned[19] = -7.
        rows[0].earned[0] = 4.
        adjustment, stats = branches.analyze(rows, info)
        adjusted = adjustment.view(len(rows), -1)
        self.assertTrue((adjusted.abs() <= .02).all())
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(stats["diverged"], 2)
        self.assertEqual(stats["better"], 4)
        self.assertAlmostEqual(float(adjusted[0, 1]), .009*.996**2)
        self.assertAlmostEqual(float(adjusted[2, 1]), .009)
        self.assertAlmostEqual(float(adjusted[1, 19]), -.02)
        self.assertFalse(adjusted[:, 0].any())
        self.assertFalse(adjusted[3:].any())
        self.assertFalse(adjusted[:, 5].any())
        self.assertTrue(all(type(n) is int and n >= 0 for n in stats.values()))

    def test_same_result_or_opposite_critic_has_no_automatic_bonus(self):
        info = branches.Branches(1, (0,), (1,), ("boost",), (True,))
        rows = simulated(info)
        rows[0].earned[::2] = .10
        rows[1].value[0] = .5
        change, stats = branches.analyze(rows, info)
        self.assertFalse(change.any())
        self.assertEqual(stats["diverged"], 0)
        rows[0].earned[0] = .18
        rows[0].value[0] = .2
        change, stats = branches.analyze(rows, info)
        self.assertEqual(stats["diverged"], 1)
        self.assertFalse(change.any())

    def test_launch_climb_contacts_continuity_pressure_and_retention(self):
        info = branches.Branches(1, (0,), (1,), ("air",), (False,))
        rows = simulated(info)
        rows[0].b[::2, 5] = 1.
        rows[0].refined[6] = False
        for t, row in enumerate(rows[1:], 1):
            x = row.x
            x[::2, 11] = 0.
            x[::2, 2] = 220./2050.
            x[::2, 4:6] = torch.tensor([500., 175.])/2300.
            x[::2, 16:18] = torch.tensor([115./10400., 70./2050.])
            x[::2, 19:21] = torch.tensor([550., 145.])/6000.
            x[1, 16] = 600./10400.
            if t in (1, 4):
                x[::2, 14] = 1.
        rows[4].x[2, 14] = 0.  # A single hit is not a carry.
        rows[6].x[5, 14] = 1.  # Lost possession after a real carry.
        change, stats = branches.analyze(rows, info)
        self.assertEqual(stats["opportunities"], 4)
        self.assertEqual(stats["attempts"], 3)
        self.assertEqual(stats["completed"], 2)
        self.assertEqual(stats["pressureAttempts"], 1)
        self.assertEqual(stats["pressureCompleted"], 1)
        self.assertEqual(stats["retained"], 1)
        self.assertFalse(change.any())
        rows[2].terminal[0] = True
        rows[4].x[5, 14] = 1.  # Opponent contest disqualifies second touch.
        self.assertEqual(branches.analyze(rows, info)[1]["completed"], 0)
        rows[0].b.zero_()
        self.assertEqual(branches.analyze(rows, info)[1]["attempts"], 0)
