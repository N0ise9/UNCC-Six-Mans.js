import json
from concurrent.futures import Future
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Car, Frame
from neural_data import ReplayData, _compile, _movement, held_scenes
from neural_features import History, INPUTS, PLAY, PLAYERS, WIDTH
from neural_memory import EVENTS, TRAITS
from scenes import valid_scene


def recording(size=1, slot=0, source="pro"):
    frames = []
    for i in range(8):
        cars = [{
            "p": [500 * (seat + 1), i, 17], "v": [100, i, 0], "q": [0, 0, 0, 1],
            "omega": [0, 0, 0], "boost": 20 + seat, "controls": {},
        } for seat in range(2 * size)]
        frames.append({"ball": [0, 20 * i, 200], "ballVelocity": [0, 160, 0],
                       "ballSpin": [1, 2, 3], "cars": cars})
    frames[1]["cars"][slot]["controls"] = {"throttle": 1, "steer": -1, "boost": False, "jump": True}
    frames[3]["cars"][slot].update(v=[1150, -575, 230], omega=[3, -1.5, 0.6])
    frames[3]["ballVelocity"] = [3000, -1500, 600]
    return {"size": size, "source": source, "frames": frames}


def sequence(length=128):
    clip = recording()
    frames = []
    for i in range(length):
        frame = recording()["frames"][0]
        frame["ball"][1] = i * 10
        frame["cars"][0]["controls"] = {"throttle": 1.}
        frames.append(frame)
    return dict(clip, frames=frames)


class ReplayDataTests(TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "neural-replays.json"
        self.rng = Random(37)

    def write(self, train, check):
        replacement = self.path.with_suffix(".new")
        replacement.write_text(json.dumps({"version": 1, "train": train, "check": check}), "utf-8")
        replacement.replace(self.path)

    def test_refresh_in_background_keeps_previous_tables_until_both_are_ready(self):
        self.write([recording()], [])
        data = ReplayData(self.path)
        self.addCleanup(data.close)
        data.background = True
        self.write([recording(), recording()], [recording()])
        self.assertFalse(data.refresh())
        self.assertEqual((data.clips, data.held_clips), (1, 0))
        data._job.result(timeout=30)
        self.assertTrue(data.refresh())
        self.assertEqual((data.clips, data.held_clips), (2, 1))
        self.assertFalse(data.refresh())
        self.assertIsNone(data._job)
        self.write([], [])
        self.assertFalse(data.refresh())
        data._job.result(timeout=30)
        self.write([recording()], [])
        self.assertFalse(data.refresh())  # Discard stale result.
        self.assertEqual((data.clips, data.held_clips), (2, 1))

    def test_failed_cache_worker_preserves_live_table(self):
        self.write([recording()], [recording()])
        data = ReplayData(self.path)
        data.background = True
        data._job = Future()
        data._job.set_exception(RuntimeError("worker interrupted"))
        self.assertFalse(data.refresh())
        self.assertEqual((data.clips, data.held_clips), (1, 1))
        self.assertIsNotNone(data.sample(4, self.rng))

    def test_team_normalization_current_first_and_masked_labels(self):
        for slot, direction in [(0, 1), (1, -1)]:
            self.write([recording(slot=slot)], [])
            data = ReplayData(self.path)
            x, y, future = data.sample(4, self.rng)
            self.assertEqual((x.shape, y.shape, future.shape), ((4, INPUTS), (4, 8), (4, 14)))
            self.assertEqual((x.dtype, y.dtype, future.dtype), (np.float32, np.int64, np.float32))
            np.testing.assert_array_equal(y[0], [2, 0, -1, -1, -1, 1, 0, -1])
            np.testing.assert_allclose(future[0, :9], [0.5 * direction, -0.25 * direction, 0.1] * 3)
            np.testing.assert_array_equal(future[0, 9:], [-1, -1, 1, -1, -1])
            history = History()
            for tick, values in [(0, x[0, WIDTH:]), (1, x[0, :WIDTH])]:
                cars = [Car(i, i, (500 * (i + 1), tick, 17), (100, tick, 0), 0, 20 + i) for i in (0, 1)]
                frame = Frame(tick / 8, cars[slot], (cars[1-slot],), (0, 20 * tick, 200),
                              (0, 160, 0), spin=(1, 2, 3))
                np.testing.assert_array_equal(values, history.observe(frame))

    def test_changing_future_motion_only_changes_the_auxiliary_target(self):
        clip = recording(3, 5)
        self.write([clip], [])
        data = ReplayData(self.path)
        x, y, future = data.sample(3, self.rng)
        clip["frames"][3]["cars"][5]["v"] = [0, 0, 0]
        clip["frames"][3]["ballVelocity"] = [1, 0, 0]
        self.write([clip], [])
        self.assertTrue(data.refresh())
        later_x, later_y, later_future = data.sample(3, self.rng)
        np.testing.assert_array_equal(x, later_x)
        np.testing.assert_array_equal(y, later_y)
        self.assertFalse(np.array_equal(future, later_future))

    def test_replay_reaches_fifteen_seconds_of_real_history_and_masks_future(self):
        clip = sequence()
        links = []
        _, (x, _, future) = _compile([clip], links=links)
        self.assertEqual(links, list(range(-1, 124)))
        row = 119  # The first decision is at tick 1 and this one is at tick 120.
        np.testing.assert_array_equal(x[row, PLAY][::EVENTS], 1.)
        # The first four seconds matter even with identical recent motion.
        for frame in clip["frames"][:32]:
            frame["ball"][0] -= 100
        _, (early, _, _) = _compile([clip])
        self.assertFalse(np.array_equal(x[row, PLAY], early[row, PLAY]))
        np.testing.assert_array_equal(x[row, :PLAY.start], early[row, :PLAY.start])
        clip["frames"][122]["ballVelocity"][0] = 500
        _, (later, _, changed) = _compile([clip])
        np.testing.assert_array_equal(early[:row + 1], later[:row + 1])
        self.assertFalse(np.array_equal(future[row], changed[row]))
        clip["frames"][70]["cars"][0]["p"][0] += 1000
        self.assertEqual(_compile([clip, sequence(129)]), (0, None))

    def test_only_ordered_same_game_clips_keep_player_tendencies_across_cuts(self):
        clips = [sequence(32), sequence(8)]
        _, (separate, _, _) = _compile(clips)
        _, (ordered, _, _) = _compile(clips, same_game=True)
        # A new play starts with empty tactical bins. Only the anonymous
        # opponent profile can carry experience over from a previous play.
        i = 29
        np.testing.assert_array_equal(ordered[i, PLAY], separate[i, PLAY])
        rival = PLAYERS.start + 2 * TRAITS
        self.assertGreater(ordered[i, rival], separate[i, rival])
        _, (alone, _, _) = _compile(clips[1:], same_game=True)
        np.testing.assert_array_equal(alone, separate[i:])

    def test_half_second_movement_is_masked_without_dropping_other_targets(self):
        clip = recording(2, slot=3)
        for frame in clip["frames"]:
            frame["cars"][3]["controls"] = {"throttle": 1}
        self.write([recording()], [clip])
        data = ReplayData(self.path)
        self.assertEqual((data.clips, data.held_clips), (1, 1))
        x, future = data.intent_check()
        self.assertEqual((x.shape, future.shape), ((5, INPUTS), (5, 14)))
        np.testing.assert_array_equal(future[:3, 9:], [[1, -1, 1, 1, -1]] * 3)
        self.assertTrue((future[3:, 9:] == -1).all())
        self.assertTrue((future[3:, 0] != 0).all())
        self.write([clip], [])
        data.refresh()
        self.assertIsNone(data.intent_check())

    def test_half_second_labels_follow_seats_when_players_cross(self):
        clip = recording(3, slot=5)
        for i, frame in enumerate(clip["frames"]):
            phase = min(1., max(0., (i - 1) / 4))
            for slot, dx in enumerate((0, 700, 900, -700, -900, 0)):
                frame["cars"][slot]["p"] = [500 * (slot + 1) + dx * phase, slot * 100, 17]
        self.write([], [clip])
        x, future = ReplayData(self.path).intent_check()
        # Observer 5 sees teammates 3, 1 then rivals 4, 2, 0. Both pairs
        # switch distance ranks, but their target slots must not switch.
        np.testing.assert_array_equal(future[0, 9:], [0, 2, 0, 2, 1])
        for frame in clip["frames"][5:]:
            frame["cars"][0]["p"][0] = 250
            frame["ball"][0] = 420
        self.write([], [clip])
        changed_x, changed_future = ReplayData(self.path).intent_check()
        np.testing.assert_array_equal(x, changed_x)
        np.testing.assert_array_equal(future[:, :13], changed_future[:, :13])
        self.assertEqual(changed_future[0, 13], 0)

    def test_half_second_projection_requires_speed_and_direction(self):
        start = (0, 0, 100)
        ball = (1000, 0, 100)
        self.assertEqual(_movement(start, ball, (150, 0, 100)), 0)
        self.assertEqual(_movement(start, ball, (-150, 0, 100)), 2)
        self.assertEqual(_movement(start, ball, (100, 0, 100)), 1)
        self.assertEqual(_movement(start, ball, (200, 600, 100)), 1)
        self.assertEqual(_movement(start, (0, 0, 900), (0, 0, 480)), 0)

    def test_held_examples_are_separate_and_starts_contain_no_actions(self):
        held = [recording(size, 2 * size - 1, "elite") for size in (1, 2, 3)]
        for clip in held:
            clip["frames"][1]["cars"][-1]["controls"] = {"throttle": -1}
        self.write([recording()], held)
        data = ReplayData(self.path)
        self.assertEqual((data.clips, data.held_clips), (1, 3))
        self.assertTrue((data.sample(128, self.rng)[1][:, 0] == 2).all())
        self.assertTrue((data.sample(128, self.rng, held=True)[1][:, 0] == 0).all())
        for size, starts in held_scenes(self.path).items():
            self.assertEqual(len(starts), 1)
            self.assertTrue(valid_scene(starts[0], size))
            self.assertEqual(starts[0]["source"], "elite")
            self.assertNotIn("controls", json.dumps(starts[0]))
        self.write([], held)
        data.refresh()
        self.assertIsNone(data.sample(32, self.rng))
        self.assertIsNotNone(data.sample(32, self.rng, held=True))

    def test_bad_physics_unknown_inputs_and_insufficient_history(self):
        invalid = [recording() for _ in range(7)]
        invalid[0]["frames"][2]["cars"].pop()
        invalid[1]["frames"][3]["cars"][0]["q"] = [0] * 4
        invalid[2]["frames"][2]["ball"][0] = float("nan")
        invalid[3]["frames"][3]["cars"][1]["p"][0] = 3000
        invalid[4]["size"] = True
        invalid[5]["frames"][0]["cars"][0]["id"] = "unwanted"
        invalid[6]["frames"] = invalid[6]["frames"][:4]
        unobserved = recording()
        unobserved["frames"][1]["cars"][0]["controls"] = {"steer": True, "jump": 0, "pitch": 2}
        for i in (0, 6, 7):
            unobserved["frames"][i]["cars"][0]["controls"] = {"boost": True}
        self.write([*invalid, unobserved], invalid)
        data = ReplayData(self.path)
        self.assertEqual((data.clips, data.held_clips), (0, 0))
        self.assertIsNone(data.sample(1, self.rng))
        self.assertIsNone(data.sample(1, self.rng, held=True))
        self.assertEqual(held_scenes(self.path), {1: [], 2: [], 3: []})

    def test_missing_unchanged_corrupt_and_replaced_snapshots(self):
        data = ReplayData(self.path)
        self.assertIsNone(data.sample(1, self.rng))
        self.write([recording()], [])
        self.assertTrue(data.refresh())
        with patch.object(Path, "open", side_effect=AssertionError("unnecessary read")):
            self.assertFalse(data.refresh())
        self.path.write_bytes(b"{")
        self.assertFalse(data.refresh())
        self.assertEqual(data.clips, 1)
        self.assertEqual(ReplayData(self.path).clips, 0)
        self.write([], [None] * 251)
        self.assertFalse(data.refresh())
        self.write([], [{"frames": [None] * 128}] * 20)
        self.assertFalse(data.refresh())
        with self.path.open("wb") as stream:
            stream.truncate(32_000_001)
        with patch.object(Path, "open", side_effect=AssertionError("oversized read")):
            self.assertFalse(data.refresh())
        self.write([], [])
        self.assertTrue(data.refresh())
        self.assertEqual(data.clips, 0)
