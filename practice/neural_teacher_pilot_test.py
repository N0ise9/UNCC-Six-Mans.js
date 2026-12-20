"""No vendor download or live-runtime dependencies in the test suite."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import neural_teacher_pilot as pilot


class Teachers(unittest.TestCase):
    def test_only_useful_contested_improvements_become_examples(self):
        self.assertTrue(pilot.earned(True, "retained", True, False, False))
        self.assertTrue(pilot.earned(True, "received", True, False, False))
        for args in ((False, "scored", True, False, False),
                     (True, "neutral", True, False, False),
                     (True, "recovered", True, False, False),
                     (True, "turnover", True, False, False),
                     (True, "retained", False, False, False),
                     (True, "retained", True, True, False),
                     (True, "retained", True, False, True)):
            self.assertFalse(pilot.earned(*args), args)

    def test_disabled_or_replaced_vendor_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "agent.py").write_text("anything other than the pinned publisher file")
            with self.assertRaisesRegex(ValueError, "pinned"):
                pilot.verified_source(folder, "agent.py")

    def test_specialization_gate_counts_distinct_examples_not_attempts(self):
        counts = {'2/air/necto_examples': 4, '1/air/nexto_examples': 3, '3/ground/attempts': 90}
        self.assertEqual(pilot.eligible_teachers(counts), {'2/air/necto_examples'})

    def test_axis_order_preserved_and_invalid_labels_refused(self):
        action = pilot.translated(np.array([1, -1, 0, -1, 1, 0, 1, 0]))
        self.assertEqual((action.throttle, action.steer, action.pitch, action.yaw, action.roll), (1,-1,0,-1,1))
        self.assertEqual((action.jump, action.boost, action.handbrake), (False, True, False))
        for invalid in ([1]*7, [.2]*8, [float("nan")]*8, [0]*7+[2]):
            with self.assertRaises(ValueError):
                pilot.translated(np.asarray(invalid))

    def test_starts_never_use_same_geometry_in_both_splits(self):
        scene = dict(ball=[0, 0, 93], ballVelocity=[200, 0, 0],
                     cars=[dict(p=[-550, 0, 18], boost=50), dict(p=[600, 0, 18], boost=33)])
        row = {"size": 1}
        with patch.object(pilot, "_snapshot", return_value=(None, {"train": [row], "check": [row]})), \
                patch.object(pilot, "_scenes", return_value=[scene]*6):
            a = pilot.replay_starts(Path("not-opened"), 20)
        self.assertEqual(len(a["check"][1]), 1)
        self.assertEqual(a["train"][1], [])

    def test_teacher_actions_run_against_same_initial_state(self):
        no = (False, None, False, None)
        yes = (True, "received", True, 4)
        t = SimpleNamespace()
        source = object()
        arena_start = {"scene": "frozen"}
        examples = [(np.zeros(8), [0]*8)]
        calls = []
        def run(sim, size, kind, seed, style, baseline, teacher=None, idle=False, case=None):
            calls.append((size, kind, seed, style, baseline, case))
            return (yes if teacher is t and not idle else no), examples
        with patch.object(pilot, "Simulation"), patch.object(pilot, "rollout", side_effect=run):
            rows, _, counts = pilot.lessons(source, {"specialist": t}, {2: [("ground", arena_start)]}, True)
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls, [calls[0]]*3)
        self.assertEqual(counts["2/ground/specialist_examples"], 1)
        self.assertEqual(rows[0][:2], ("2/ground", "specialist"))


if __name__ == "__main__":
    unittest.main()
