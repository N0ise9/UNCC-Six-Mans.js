"""Check the same causal observation in training, replays and deployed inference."""
from dataclasses import replace
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from arena import Car, Controls, Frame
from neural_data import _compile
from tests.neural.neural_data_test import recording
from neural_features import History, PLAYERS, V3_WIDTH, V4_WIDTH, WIDTH, observe
from neural_live import NeuralSeat, driver_path, load_approved, logits
from neural_model import Agent, NeuralTeam


def state(t=0.):
    me = Car(20, 0, (0., 800 * t, 17.), (0., 800., 0.), 1.57, 18)
    first = replace(me, id=1, team=1, pos=(0., 650 + 900 * t, 17.))
    second = replace(first, id=5, pos=(0., 1150 - 900 * t, 17.))
    return Frame(t, me, (first, second), (0., 3200 + 300 * t, 93.), (0., 300., 0.))


class HistoryTests(TestCase):
    def test_physical_time_window_and_crossing_cars(self):
        memory = History()
        for tick in range(15):
            row = memory.observe(state(tick / 8), Controls(jump=tick < 14))
        extra = row[V3_WIDTH:]
        np.testing.assert_allclose(extra[11:19], [-.25, 1., 0., .05, 0., 0., 400/1150, 0.])
        self.assertLessEqual(len(memory.frames), 5)
        memory = History()
        for tick in range(5):
            row = memory.observe(state(tick / 8), Controls(steer=-1., jump=True, boost=True))
        np.testing.assert_array_equal(row[V3_WIDTH:V3_WIDTH+12], [0,-1,0,0,0,1,1,-1,1,1,1,1])
        # The nearer rival now has ID 5. It was retreating all along.
        retreat = hypot(3200 - 1150, 76) - hypot(3200 - 700, 76)
        advance = hypot(3200 - 650, 76) - hypot(3200 - 1100, 76)
        np.testing.assert_allclose(row[V4_WIDTH-5:V4_WIDTH], [0., 0., retreat/1150, advance/1150, 0.])

    def test_boundaries_reset_play_and_only_same_match_retains_tendencies(self):
        for boundary in (state(2.), state(0.), replace(state(.2), kickoff=True),
                         replace(state(.2), scores=(1, 0)),
                         replace(state(.2), me=replace(state().me, id=8)),
                         replace(state(.2), me=replace(state().me, demolished=True))):
            memory = History()
            memory.observe(state())
            memory.observe(state(.1), Controls(jump=True))
            actual = memory.observe(boundary, Controls(jump=True))
            self.assertTrue(memory.fresh)
            np.testing.assert_array_equal(actual[:PLAYERS.start], observe(boundary)[:PLAYERS.start])
            continued = boundary.time > .1 and boundary.me.id == 20 and boundary.me.team == 0
            self.assertEqual(actual[PLAYERS].any(), continued)
            if boundary.me.demolished:
                restarted = memory.observe(state(.3), Controls(boost=True))
                np.testing.assert_array_equal(restarted[:PLAYERS.start], observe(state(.3))[:PLAYERS.start])
                self.assertTrue(restarted[PLAYERS].any())

    def test_replay_observations_hide_current_controls_and_reset_between_clips(self):
        clip = recording()
        for tick in range(6):
            clip["frames"][tick]["cars"][0]["controls"] = {"steer": 0., "jump": True}
        _, (rows, _, _) = _compile([clip, clip])
        # Mask both unavailable axes and buttons. Only grounded steering and
        # jump were reported. The first slice starts at replay tick one.
        np.testing.assert_allclose(rows[0, V3_WIDTH:V3_WIDTH+12], [0,0,0,0,0,1,0,0,0,1,0,.25])
        np.testing.assert_array_equal(rows[0, WIDTH + V3_WIDTH:WIDTH + PLAYERS.stop], 0.)
        np.testing.assert_array_equal(rows[:5], rows[5:])
        clip["frames"][2]["cars"][0]["controls"] = {"steer": -1., "jump": False}
        _, (changed, _, _) = _compile([clip])
        np.testing.assert_array_equal(rows[:2], changed[:2])
        self.assertEqual(changed[2, V3_WIDTH + 1], -1.)
        self.assertEqual(changed[2, V3_WIDTH + 11], -.25)

    def test_export_is_versioned_and_cpu_and_driver_use_the_same_history(self):
        from neural_train import export_driver
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / "approved-1.npz"
        path.write_bytes(b"untouched old export")
        model = Agent().eval()
        export_driver(path, 34, model.state_dict(), 1)
        self.assertEqual(path.read_bytes(), b"untouched old export")
        loaded = load_approved(driver_path(path))
        self.assertEqual(loaded[0], 34)
        wrong = driver_path(root / "approved-2.npz")
        wrong.write_bytes(driver_path(path).read_bytes())
        with self.assertRaises(ValueError):
            load_approved(wrong)
        team = NeuralTeam(model)
        seat = NeuralSeat(type("Live", (), {"path": root / "matches.json"})())
        seat.approved.folder = root
        with patch.object(model, "action_logits", wraps=model.action_logits) as infer, \
                patch("neural_live.logits", wraps=logits) as drive:
            for i in range(17):
                frame = state(i / 15)
                frame = replace(frame, others=frame.others[:1])
                action = team([frame], i == 0)[0]
                self.assertEqual(seat.step(frame), action)
                np.testing.assert_array_equal(infer.call_args.args[0][0].numpy(), drive.call_args.args[1])
            self.assertEqual(drive.call_count, 17)
            self.assertGreater(drive.call_args.args[1][V3_WIDTH+12], .85)
