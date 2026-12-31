"""Replay threat selection uses the start state, never the actual save or goal."""
from unittest import TestCase

import numpy as np
import torch

import league_branches as branches
import league_replay_defense as tactics
from league_large_play import Handover, branch_sources
from tests.league.neural_league_branches_test import source, populate, simulated


def shot(mode=1, team=0, ticks=2):
    frames, cars = source(mode, n=ticks)
    d = 1.-2*team
    frames[:, 7:16] = [0., -2450.*d, 93.15, 0., -2050.*d, 0., 0., 0., 0.]
    seat = team*mode+mode-1
    cars[:, seat, :6] = [-550., -4390.*d, 17., 300., 0., 0.]
    cars[..., 14:] = np.nan
    return frames, cars, seat


def chance(mode=1, team=0, ticks=2):
    frames, cars = source(mode, n=ticks)
    d = 1.-2*team
    frames[:, 7:16] = [0., 3410.*d, 93.15, 0., 90.*d, 0., 0., 0., 0.]
    shooter = team*mode+mode-1
    cover = (1-team)*mode
    cars[..., 1] = -1300.*d
    cars[:, shooter, :6] = [0., 2850.*d, 17., 0., 1250.*d, 0.]
    cars[:, shooter, 6:10] = [0., 0., .7071068*d, .7071068]
    cars[:, cover, :6] = [-600., 4500.*d, 17., 120., 0., 0.]
    cars[..., 14:] = np.nan
    return frames, cars, shooter, cover


class ReplayDefense(TestCase):
    def test_training_and_validation_handovers_use_original_per_car_memory(self):
        frames, _, actor = shot(3, team=1, ticks=6)
        history = torch.arange(36*12).view(36, 2, 6).float()
        x = torch.arange(36*20).view(36, 20).float()
        for held_out, kind in ((True, "alternatives"), (False, "alternatives"), (False, "targeted")):
            probe = Handover(frames, 87, "cpu", kind, "jump", held_out=held_out)
            self.assertIs(probe.held_out, held_out)
            _, info = probe.prepared
            self.assertEqual(info.review_kinds, ("replayDefense",))
            self.assertEqual(info.actors, (actor,))
            for start in (0, 6, 12):
                probe.collect(history[start:start+6], x[start:start+6], start)
            prior, previous = probe.seats()
            torch.testing.assert_close(prior, history[6:12].repeat(branches.COPIES, 1, 1))
            torch.testing.assert_close(previous, x[6:12, -17:-9].expand(branches.COPIES, -1, -1))
            rollout, follow = branch_sources(info, "cpu").view(2, branches.COPIES, 6)
            self.assertEqual(rollout[:, actor].tolist(), [actor+6*i for i in range(branches.COPIES)])
            torch.testing.assert_close(follow, torch.arange(6).expand_as(follow))

    def test_both_colors_all_rosters_and_complete_matched_groups(self):
        for mode in (1, 2, 3):
            for team in (0, 1):
                frames, cars, actor = shot(mode, team)
                self.assertIsNone(branches.prepare(frames, 32, "cpu"))
                (state, clock), info = branches.prepare(frames, 32, "cpu", defense=True)
                self.assertEqual((info.actors, info.origins), ((actor,), (1,)))
                self.assertEqual(info.review_kinds, ("replayDefense",))
                self.assertEqual(info.observed, (None,))
                self.assertEqual(state.shape, (branches.COPIES, 9+2*mode*19))
                for value in (state, clock):
                    torch.testing.assert_close(value, value[0].expand_as(value))
                np.testing.assert_array_equal(frames[1, 3:6], clock[0].numpy())
                np.testing.assert_array_equal(frames[1, 7:16], state[0, :9].numpy())
                np.testing.assert_array_equal(cars[1, :, :6], state[0, 9:].reshape(-1, 19)[:, :6].numpy())

    def test_reject_misses_unreachable_blocks_and_shots_outside_the_window(self):
        original, _, _ = shot()
        for column, value in ((7, 1500.), (9, 1700.), (8, -4780.), (11, -650.),
                              (11, 2050.), (16, 3600.), (18, 210.), (39, 93.)):
            with self.subTest(column=column, value=value):
                frames = original.copy()
                frames[:, column] = value
                self.assertIsNone(branches.prepare(frames, 1, "cpu", defense=True))

    def test_no_disconnected_respawn_kickoff_score_change_or_clock_cut(self):
        for column in (0, 2, 4, 5, 6):
            frames, _, _ = shot()
            frames[1, column] += 1.
            self.assertIsNone(branches.prepare(frames, 32, "cpu", defense=True))

    def test_outcome_and_recorded_inputs_cannot_select_the_defender(self):
        frames, cars, _ = shot(mode=3, team=1, ticks=45)
        before, info = branches.prepare(frames, 51, "cpu", defense=True)
        self.assertEqual(info.origins, (1,))
        frames[2:, 4] = 1.
        frames[2:, 8:12] = [5240., 100., 0., 0.]
        cars[:, :, 14:] = 1.
        after, other = branches.prepare(frames, 63, "cpu", defense=True)
        self.assertEqual(other, info)
        torch.testing.assert_close(before, after)

    def test_preserve_timing_and_do_not_classify_threats_as_skipped_buttons(self):
        frames, cars = source(2)
        populate(cars, "boost")
        for start in (30, 170, 300, 420, 800, 1300):
            frames[start:start+2] = shot(2)[0]
            frames[start:start+2, 0] += start/30.
        for targeted, expected in ((True, 2), (False, 4)):
            _, info = branches.prepare(frames, 11, "cpu", focus="boost", targeted=targeted, defense=True)
            self.assertEqual(len(info.origins), branches.GROUPS)
            self.assertEqual(info.review_kinds.count("replayDefense"), expected)
            self.assertEqual(info.review_kinds.count("ground"), branches.GROUPS-expected)
            self.assertGreaterEqual(np.diff(np.sort(frames[list(info.origins), 0])).min(), 2.)
            self.assertIn(True, info.observed)
            self.assertIn(False, info.observed)
            rows = simulated(info)
            adjustment, stats = branches.analyze(rows, info)
            self.assertFalse(adjustment.any())
            self.assertEqual(stats["replayDefense"], expected)
            self.assertEqual(stats["observed"]+stats["contrasts"]+expected, stats["groups"])


class ReplayChances(TestCase):
    def test_contested_chance_identifies_both_roles_preserving_reset_and_split(self):
        # Held-out probes occur every four matches. Neither side should be
        # locked out by the cadence, even if there is only one chance.
        for mode in (1, 2, 3):
            for team in (0, 1):
                frames, cars, shooter, cover = chance(mode, team)
                expected = {"replayAttack": shooter, "replayPressure": cover}
                kinds = set()
                for seed in range(901023, 901039, 4):
                    probe = Handover(frames, seed, "cpu", "alternatives", None, held_out=True)
                    self.assertTrue(probe.held_out)
                    (state, _), info = probe.prepared
                    kind, = info.review_kinds
                    kinds.add(kind)
                    self.assertEqual(info.actors, (expected[kind],))
                    self.assertEqual(info.origins, (1,))
                    self.assertEqual(info.observed, (None,))
                    torch.testing.assert_close(state, state[:1].expand_as(state))
                    np.testing.assert_array_equal(frames[1, 7:16], state[0, :9].numpy())
                    np.testing.assert_array_equal(cars[1, :, :6], state[0, 9:].reshape(-1, 19)[:, :6].numpy())
                    second = Handover(frames, seed, "cpu", "alternatives", None, held_out=False)
                    self.assertEqual(second.prepared[1], info)
                    self.assertFalse(second.held_out)
                self.assertEqual(kinds, expected.keys())

    def test_guard_cost_does_not_hide_a_later_reachable_intercept(self):
        row = chance()[0][1]
        car = next(tactics._cars(row, 0))
        path = ((0., (0., 3410., 93.), (0., 65., 0.)),
                (1/3, (0., 3432.7, 93.), (0., 65., 0.)),
                (11/30, (0., 3434.9, 93.), (0., 65., 0.)))
        self.assertGreater(tactics.intercept(car, path)[1], 105.)
        miss, hit = tactics._meeting(car, path)
        self.assertLessEqual(miss, 105.)
        self.assertEqual(hit.time, 11/30)

    def test_reject_free_goals_wrong_way_unreachable_cuts_and_unsupported_poses(self):
        frames, _, _, _ = chance()
        for column, value in ((11, 1600.), (16+8, -.7071068), (16+1, -900.),
                              (2, 1.), (4, 1.), (6, 1.), (37+2, 350.)):
            with self.subTest(column=column, value=value):
                f = frames.copy()
                f[1, column] = value
                result = branches.prepare(f, 901023, "cpu", defense=True)
                if column == 11:
                    self.assertEqual(result[1].review_kinds, ("replayDefense",))
                    self.assertIsNone(tactics._chance(f[1]))
                else:
                    self.assertIsNone(result)

    def test_unopposed_shot_cannot_train_the_distant_rival(self):
        frames, cars, shooter, cover = chance()
        cars[:, cover, 1] = -2900.
        _, info = branches.prepare(frames, 901023, "cpu", defense=True)
        self.assertEqual(info.actors, (shooter,))
        self.assertEqual(info.review_kinds, ("replayAttack",))

    def test_future_shot_does_not_retroactively_select_a_chance(self):
        frames, cars, *_ = chance(ticks=22)
        prepared, original = branches.prepare(frames, 32, "cpu", defense=True)
        frames[2:, 11] = 1650.
        cars[..., 14:] = 1.
        changed, after = branches.prepare(frames, 32, "cpu", defense=True)
        self.assertEqual(after, original)
        self.assertEqual(original.origins, (1,))
        torch.testing.assert_close(changed, prepared)

    def test_alternate_contested_chances_bounded_and_counted_separately(self):
        frames, cars = source()
        populate(cars, "jump")
        for start in range(12, 1400, 94):
            frames[start:start+2] = chance(mode=2)[0]
            frames[start:start+2, 0] += start/30.
        for targeted, count in ((True, 1), (False, 2)):
            _, info = branches.prepare(frames, 22, "cpu", targeted=targeted, defense=True)
            self.assertEqual(len(info.origins), branches.GROUPS)
            self.assertGreaterEqual(np.diff(np.sort(frames[list(info.origins), 0])).min(), 2.)
            _, stats = branches.analyze(simulated(info), info)
            self.assertEqual(stats["replayAttack"], count)
            self.assertEqual(stats["replayPressure"], count)
            self.assertNotIn("replayDefense", stats)
            self.assertEqual(stats["observed"]+stats["contrasts"]+2*count, stats["groups"])
