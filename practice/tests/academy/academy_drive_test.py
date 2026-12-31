import sys
import unittest
from unittest.mock import patch

import numpy as np

from academy_drive import CHANGE_FRAME, HOLD_TICKS, HZ, MAX_SPEED, RADIUS, TICKS, _Attempt, run_batch


def driver(states):
    """A slow independent steering fixture, used only to exercise the scorer."""
    x, y, v, _, spin = states.T
    gap = np.hypot(x, y)
    turn = np.arctan2(y, x)
    speed = np.minimum(900 - 125 * np.abs(turn), np.maximum(0, 3 * (gap - 80)))
    throttle = np.where(gap < 130, 0, (speed - v) / 200)
    return np.stack((throttle, 2 * turn - .25 * spin), axis=1)


class AcademyDriveTests(unittest.TestCase):
    def test_simulation_does_not_retain_native_arenas_between_drives(self):
        # Count references while each car is still alive. Windows only frees
        # the native field's committed memory when its last reference drops.
        opened = []
        original = _Attempt.open

        def track(run, config):
            original(run, config)
            opened.append((run, sys.getrefcount(run.arena)))

        with patch.object(_Attempt, "open", track):
            run_batch(73, 12, driver, collect=True, level=7, redirects=2)
        self.assertEqual(len(opened), 12)
        for run, before in opened:
            self.assertEqual(sys.getrefcount(run.arena), before)

    def test_staggered_timeouts_keep_actions_with_their_original_car_and_tick(self):
        # Mimic a full practice batch ending on sparse, nonadjacent rows.
        # Reuse a strided action buffer to catch aliasing between decisions.
        count = 192
        steps = 1 + np.arange(count) % 8
        steps[[13, 121, 190]] = (11, 13, 15)
        buffer = np.empty((count, 4), dtype=np.float32)[:, ::2]
        observed, applied, owners = [], [], []

        def policy(states):
            tick = len(observed)
            buffer[:, 0] = np.arange(count) / count
            buffer[:, 1] = tick / 8
            active = np.flatnonzero(steps > tick)
            observed.append(states[active].copy())
            applied.append(np.clip(buffer[active], -1., 1.))
            owners.append(active)
            return buffer

        result = run_batch(1798, count, policy, collect=True, level=7,
                           redirects=2, radius=2, max_speed=2, deadlines=steps / HZ)
        self.assertEqual(len(observed), steps.max())
        self.assertEqual(result["owners"].dtype, np.int32)
        np.testing.assert_array_equal(result["owners"], np.concatenate(owners))
        np.testing.assert_array_equal(result["states"], np.concatenate(observed))
        np.testing.assert_array_equal(result["actions"], np.concatenate(applied))
        np.testing.assert_array_equal(result["holding"], np.zeros(steps.sum(), dtype=bool))
        np.testing.assert_array_equal(result["holdBreaks"], np.zeros(count))
        np.testing.assert_array_equal(result["holdTicks"], np.zeros(count))

    def test_batch_shape_body_frame_balanced_courses_and_no_finished_padding(self):
        def policy(obs):
            self.assertEqual(obs.shape, (18, 5))
            self.assertEqual(obs.dtype, np.float32)
            self.assertTrue(obs.flags.c_contiguous)
            return driver(obs)

        result = run_batch(79, 18, policy, collect=True)
        self.assertEqual(result["groups"], {"straight": [6, 6], "turn": [6, 6], "reverse": [6, 6]})
        x, y, v, lateral, spin = result["states"][:18].T
        self.assertTrue(np.all((np.hypot(x, y) >= 900) & (np.hypot(x, y) <= 3900)))
        self.assertTrue(np.all((v >= 0) & (v <= 1200)))
        np.testing.assert_allclose([lateral, spin], 0, atol=.001)
        heading = np.abs(np.degrees(np.arctan2(y, x)))
        np.testing.assert_array_equal(np.histogram(heading, [0, 25, 105, 180])[0], [6, 6, 6])
        self.assertEqual(len(result["states"]), round(sum(result["durations"]) * HZ))
        self.assertTrue(np.all(result["errors"] <= RADIUS))
        np.testing.assert_array_equal(result["elapsed"], result["durations"])
        self.assertTrue(np.all(result["deadlines"] >= result["elapsed"]))
        np.testing.assert_array_equal(result["actions"], np.clip(driver(result["states"]), -1, 1))
        self.assertEqual(result["holding"].dtype, np.bool_)
        for i in range(18):
            held = result["holding"][result["owners"] == i]
            self.assertEqual(len(held), round(result["durations"][i] * HZ))
            self.assertEqual(held.sum(), HOLD_TICKS // TICKS)
            self.assertTrue(held[-HOLD_TICKS // TICKS:].all())

    def test_passing_through_center_fails_without_braking(self):
        def rush(obs):
            action = driver(obs)
            action[:, 0] = 1
            return action
        result = run_batch(2, 1, rush)
        trace = result["trace"]
        gaps = np.linalg.norm(np.asarray(trace["frames"])[:, :2] - trace["target"], axis=1)
        self.assertLess(min(gaps), 40)
        self.assertFalse(trace["passed"])
        self.assertEqual(result["passed"], 0)
        self.assertTrue(np.isinf(result["durations"][0]))
        self.assertAlmostEqual(result["errors"][0], gaps[-1], places=3)
        self.assertIsNone(result["states"])
        self.assertIsNone(result["actions"])
        self.assertIsNone(result["holding"])
        self.assertEqual(result["elapsed"][0], (len(trace["frames"]) - 1) / HZ)
        self.assertEqual(result["stability"][0], 0.)

    def test_fast_exam_changes_speed_without_teleporting_the_car(self):
        ordinary = run_batch(987, 15, driver, collect=True)["states"][:15]
        fast = run_batch(987, 15, driver, collect=True, fast=True)["states"][:15]
        np.testing.assert_allclose(ordinary[:, :2], fast[:, :2], atol=.001)
        self.assertTrue(np.all((fast[:, 2] >= 1200) & (fast[:, 2] <= 2300)))

    def test_hold_speed_is_checked_for_the_entire_precision_attempt(self):
        def creep(obs):
            return np.tile([.1, 0], (len(obs), 1))
        # Limit the comparison to the first hold interval, before a car can
        # come to rest against a wall later in this deliberately huge zone.
        options = dict(radius=20000, level=7, deadlines=np.ones(6))
        loose = run_batch(102, 6, creep, max_speed=3000, **options)
        strict = run_batch(102, 6, creep, max_speed=2, **options)
        self.assertEqual(loose["passed"], 6)
        self.assertEqual(strict["passed"], 0)
        self.assertTrue(np.all((loose["stability"] > 0) & (loose["stability"] < 1)))
        np.testing.assert_array_equal(strict["stability"], np.zeros(6))

    def test_progressive_starts_gain_signed_momentum_but_obey_speed_limit(self):
        n = 192
        for level, top, slip, yaw, short in ((2, 1800, 350, 1.25, 600),
                                             (3, 2150, 650, 2.75, 400),
                                             (4, 2300, 1000, 4.5, 260)):
            for fast in (False, True):
                batch = run_batch(156, n, driver, collect=True, deadlines=np.full(n, 1 / HZ),
                                  level=level, fast=fast)
                x, y, v, lateral, spin = batch["states"].T
                self.assertEqual(len(x), n)
                self.assertTrue(np.all(np.hypot(x, y) > RADIUS))
                self.assertGreater(max(np.hypot(v, lateral)), top - 25)
                self.assertLessEqual(max(np.hypot(v, lateral)), 2300 if fast else top)
                if fast:
                    self.assertGreaterEqual(min(v), 1200)
                else:
                    self.assertLess(min(v), 0)
                    self.assertLess(min(np.hypot(x, y)), short)
                for values, limit in ((lateral, slip), (spin, yaw)):
                    self.assertGreater(max(values), limit * .9)
                    self.assertLess(min(values), -limit * .9)
                    self.assertLessEqual(max(abs(values)), limit)

    def test_issued_deadlines_are_strict_and_never_reset_on_turns(self):
        kwargs = dict(seed=55, count=9, policy=driver, level=4, redirects=2)
        times = run_batch(**kwargs, deadlines=np.full(9, 15))["durations"]
        self.assertTrue(np.all(np.isfinite(times)))
        self.assertEqual(run_batch(**kwargs, deadlines=times)["passed"], 9)
        early = run_batch(**kwargs, deadlines=np.nextafter(times, 0), collect=True)
        self.assertEqual(early["passed"], 0)
        self.assertEqual(len(early["states"]), round(sum(times) * HZ) - 9)
        np.testing.assert_allclose(early["deadlines"], times - 1 / HZ)
        np.testing.assert_array_equal(early["elapsed"], early["deadlines"])
        np.testing.assert_array_equal(early["stability"], np.zeros(9))
        np.testing.assert_array_equal(early["holdTicks"], np.full(9, HOLD_TICKS - TICKS))
        self.assertTrue(np.issubdtype(early["holdTicks"].dtype, np.integer))
        self.assertTrue(np.issubdtype(early["holdBreaks"].dtype, np.integer))

    def test_path_efficiency_only_rewards_car_motion_toward_each_active_target(self):
        result = run_batch(55, 1, driver, level=4, redirects=2, deadlines=[15], collect=True)
        points = np.array(result["trace"]["frames"])[:, :2]
        distance = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        progress = 0.
        targets = result["trace"]["targets"]
        for i, (start, x, y) in enumerate(targets):
            end = targets[i+1][0] if i+1 < len(targets) else -1
            progress += np.linalg.norm(points[start] - [x, y]) - np.linalg.norm(points[end] - [x, y])
        self.assertTrue(0 < progress < distance)
        self.assertAlmostEqual(result["efficiency"][0], progress / distance)
        np.testing.assert_array_equal(result["actions"], np.array(result["trace"]["frames"])[1:, 3:5])

    def test_two_changes_are_planned_at_spawn_and_only_final_stop_counts(self):
        trace = run_batch(55, 1, driver, level=4, redirects=2, deadlines=[15])["trace"]
        self.assertTrue(trace["passed"])
        targets = trace["targets"]
        self.assertEqual(len(targets), 3)
        self.assertEqual(targets[0], [0, *trace["initialTarget"]])
        self.assertEqual(targets[-1][1:], trace["target"])
        for before, after in zip(targets, targets[1:]):
            self.assertGreater(after[0], before[0])
            self.assertGreater(np.linalg.norm(np.subtract(before[1:], after[1:])), 1400)
            self.assertLessEqual(abs(after[1]), 3150)
            self.assertLessEqual(abs(after[2]), 4050)
        short = run_batch(55, 1, lambda _: [[0, 0]], level=4, redirects=2, deadlines=[.2])
        self.assertEqual(short["trace"]["targets"], targets)
        self.assertEqual(len(short["trace"]["frames"]), 4)
        # An oversized test target permits stopping anywhere, but no part of
        # the hold before the final change may count toward the requirement.
        last = targets[-1][0]
        incomplete = run_batch(55, 1, lambda _: [[0, 0]], level=4, redirects=2, radius=10000,
                               deadlines=[(last + HOLD_TICKS // TICKS - 1) / HZ])
        self.assertFalse(incomplete["passed"])
        self.assertEqual(incomplete["trace"]["targets"], targets)
        narrow = run_batch(55, 1, driver, level=4, redirects=2, radius=40, deadlines=[15])
        self.assertEqual(narrow["passed"], 0)

    def test_reject_invalid_progression_or_deadlines(self):
        for args in (dict(level=0), dict(level=8), dict(level=1.5), dict(redirects=-1),
                     dict(redirects=3), dict(redirects=True), dict(radius=0), dict(radius=np.inf),
                     dict(max_speed=-1), dict(max_speed=True), dict(max_speed=np.nan),
                     dict(radius=-10), dict(radius=np.nan)):
            with self.assertRaises(ValueError):
                run_batch(2, 1, driver, **args)
        for times in (1, [], [1, 2], [[1]], [np.nan], [np.inf], [-1], [0], [True], ["1"]):
            with self.assertRaises(ValueError):
                run_batch(2, 1, driver, deadlines=times)

    def test_interrupting_hold_resets_clock(self):
        duration = run_batch(2, 1, driver)["durations"][0]
        step = 0

        def interrupt(obs):
            nonlocal step
            step += 1
            if step == round(duration * HZ) - HOLD_TICKS // TICKS + 2:
                return [[1, 0]]
            return driver(obs)

        speeds = []
        qualifies = _Attempt.qualifies
        def observe_speed(run, state, speed=None):
            if speed is not None:
                speeds.append(speed)
            return qualifies(run, state, speed)
        with patch.object(_Attempt, "qualifies", observe_speed):
            result = run_batch(2, 1, interrupt, collect=True)
        self.assertGreater(len(speeds), HOLD_TICKS)
        self.assertAlmostEqual(result["stability"][0], 1 - np.mean(speeds[-HOLD_TICKS:]) / MAX_SPEED)
        self.assertTrue(result["holding"][round(duration * HZ) - HOLD_TICKS // TICKS + 1])
        self.assertFalse(result["holding"][round(duration * HZ) - HOLD_TICKS // TICKS + 2])
        self.assertEqual(result["passed"], 1)
        self.assertEqual(result["holdBreaks"][0], 1)
        self.assertEqual(result["holdTicks"][0], HOLD_TICKS)
        self.assertGreater(result["durations"][0], duration)
        frames = np.asarray(result["trace"]["frames"])
        samples = HOLD_TICKS // TICKS + 1
        self.assertGreater(frames[-samples - 1, 5], MAX_SPEED)
        self.assertTrue(np.all(frames[-samples:, 5] <= MAX_SPEED))
        self.assertEqual(result["durations"][0], (len(frames) - 1) / HZ)
        # The same interruption just before a deadline cannot retain credit
        # for any valid physics ticks from the first hold.
        step = 0
        deadline = (round(duration * HZ) - HOLD_TICKS // TICKS + 2) / HZ
        cutoff = run_batch(2, 1, interrupt, deadlines=[deadline])
        self.assertEqual(cutoff["holdBreaks"][0], 1)
        self.assertEqual(cutoff["holdTicks"][0], 0)
        self.assertEqual(cutoff["passed"], 0)

    def test_transfer_shares_start_but_defeats_recorded_inputs(self):
        original = run_batch(55, 1, driver)["trace"]
        changed = run_batch(55, 1, driver, retarget=True)["trace"]
        self.assertTrue(original["passed"] and changed["passed"])
        self.assertEqual(original["target"], changed["initialTarget"])
        self.assertEqual(changed["retargetFrame"], CHANGE_FRAME)
        self.assertEqual(original["frames"][:CHANGE_FRAME + 1], changed["frames"][:CHANGE_FRAME + 1])
        self.assertGreater(np.linalg.norm(np.subtract(original["target"], changed["target"])), 1400)

        def playback(retarget):
            commands = iter(row[3:5] for row in original["frames"][1:])
            return run_batch(55, 1, lambda _: [next(commands, [0, 0])], retarget=retarget)["trace"]

        self.assertTrue(playback(False)["passed"])
        blind = playback(True)
        self.assertEqual(blind["target"], changed["target"])
        self.assertFalse(blind["passed"])

    def test_blind_controls_and_invalid_actions(self):
        for pair in ([0, 0], [1, 0], [1, 1], [-1, -.5]):
            self.assertEqual(run_batch(79, 18, lambda obs: [pair] * len(obs))["passed"], 0)
        with self.assertRaises(ValueError):
            run_batch(1, 0, driver)
        for bad in ([[np.nan, 0]], [[1]], [[1, 0], [1, 0]]):
            with self.assertRaises(ValueError):
                run_batch(1, 1, lambda _: bad)
