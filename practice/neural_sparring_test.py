"""Small in-memory opponent tests. No third-party files required."""
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch

from arena import Controls
from neural_sparring import NextoTeam, _opponent, available
import neural_teacher_pilot as pilot
from simulation import Simulation


class _Builder:
    _boost_locations = ()

    def batched_build_obs(self, encoded):
        # Use car numbers as both entities and mask to check the reordering.
        ids = encoded[:, 21::38]
        return [(np.zeros((1, 1, 8)), ids[..., None], ids) for _ in ids[0]]

    def add_actions(self, views, previous, index=None):
        if index is not None:
            views[index][0][:] = previous
        else:
            for view, action in zip(views, previous, strict=True):
                view[0][:] = action


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(2))
        self.calls = []

    def forward(self, inputs):
        history, entities, mask = inputs
        self.calls.append((history[:, 0].tolist(), entities[:, :, 0].tolist(), mask.tolist()))
        # Each seat alternates its move based on the previous decision.
        turn = history[:, 0, 1] + entities[:, 0, 0] - 1
        return torch.stack([-turn, turn], dim=-1) + self.bias, None


def _vendor():
    module = SimpleNamespace(NextoObsBuilder=_Builder, rotation_to_quaternion=lambda rot: (1, 0, 0, 0))
    actions = SimpleNamespace(make_lookup_table=lambda: np.array([
        [1, 1, 0, 0, 0, 0, 1, 0], [1, -1, 0, 0, 0, 1, 0, 0]]))
    return module, actions, _Model()


class SparringTests(TestCase):
    def setUp(self):
        self.sim = Simulation(1024, 3, reference=True)
        self.sim.reset("kickoff")
        self.frames = [self.sim.neural_frame(i) for i in range(6)]
        self.addCleanup(_opponent.cache_clear)

    def test_available_only_verifies_all_pinned_files(self):
        with patch.object(pilot, "verified_source") as verify, patch.object(pilot, "vendor") as load:
            self.assertTrue(available("."))
            self.assertEqual([call.args[1] for call in verify.call_args_list], list(pilot.NEXTO_FILES))
            for error in (FileNotFoundError, ValueError):
                verify.side_effect = error
                self.assertFalse(available("."))
            load.assert_not_called()

    def test_one_frozen_batch_per_team_with_independent_order_and_history(self):
        with patch.object(pilot, "vendor", return_value=_vendor()) as load:
            blue = NextoTeam(".", self.sim, [4, 0])
            orange = NextoTeam(".", self.sim, [1, 5, 3])
            load.assert_called_once()
        self.assertIs(blue.model, orange.model)
        self.assertFalse(blue.model.bias.requires_grad)
        self.assertFalse(blue.lookup.flags.writeable)
        frames = [self.frames[i] for i in blue.slots]
        moves = blue(frames, True)
        self.assertEqual(moves, [Controls(1., -1., jump=True), Controls(1., 1., boost=True)])
        self.assertEqual(len(blue.model.calls), 1)
        order = [[4, 0, 2, 1, 3, 5], [0, 2, 4, 1, 3, 5]]
        self.assertEqual(blue.model.calls[0], ([[0]*8]*2, order, order))
        history = blue.previous.copy()
        orange([self.frames[i] for i in orange.slots], False)
        self.assertEqual(blue.model.calls[1][0], [[0]*8]*3)
        self.assertEqual(blue.model.calls[1][1][1], [5, 1, 3, 0, 2, 4])
        blue(frames, False)
        self.assertEqual(blue.model.calls[2][0], history.tolist())
        self.assertEqual(blue(frames, True), moves)
        self.assertEqual(blue.model.calls[3][0], [[0]*8]*2)

    def test_single_teacher_reset_does_not_erase_last_move(self):
        with patch.object(pilot, "vendor", return_value=_vendor()):
            seat = pilot.Nexto(Path("."))
        before = seat.lookup.copy()
        cmd = seat.step(self.sim, 2)
        seat.reset()
        np.testing.assert_array_equal(seat.lookup, before)
        self.assertEqual(cmd, seat.step(self.sim, 2))

    def test_mixed_sides_invalid_slots_and_misordered_frames_rejected(self):
        for slots in ((), (0, 1), (-1,), (6,), (2, 2), (True,)):
            with self.assertRaises(ValueError):
                NextoTeam(".", self.sim, slots)
        with patch.object(pilot, "vendor", return_value=_vendor()):
            team = NextoTeam(".", self.sim, (0, 4))
        for frames in ([self.frames[0]], [self.frames[4], self.frames[0]]):
            with self.assertRaises(ValueError):
                team(frames, True)
        with torch.no_grad():
            team.model.bias[1] = float("nan")
        with self.assertRaises(ValueError):
            team([self.frames[0], self.frames[4]], True)

    @skipUnless(os.environ.get("NORM_TEST_NEXTO"), "Set NORM_TEST_NEXTO to the pinned source directory")
    def test_local_opponent_matches_independent_drivers(self):
        source = Path(os.environ["NORM_TEST_NEXTO"])
        self.assertTrue(available(source))
        scalar = [pilot.Nexto(source) for _ in range(6)]
        teams = [NextoTeam(source, self.sim, slots) for slots in ((4, 0, 2), (3, 5, 1))]
        for start in ("kickoff", "midfield"):
            self.sim.reset(start)
            for seat in scalar:
                seat.reset()
            for tick in range(16):
                actions = [seat.step(self.sim, i) for i, seat in enumerate(scalar)]
                for team in teams:
                    frames = [self.sim.neural_frame(i) for i in team.slots]
                    self.assertEqual(team(frames, tick == 0), [actions[i] for i in team.slots])
                if self.sim.step_neural(*actions):
                    break
