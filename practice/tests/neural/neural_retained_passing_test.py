"""The live trainer never rehearses a team pass scored on touch alone."""
from collections import Counter
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import neural_curriculum as curriculum
import neural_demonstrations as archive
from arena import Controls
from drill_audit import PROBES, probe
from neural_examples import Examples
from neural_features import INPUTS
from neural_play import Arena
from neural_trials import SKILLS


class RetainedPassingTests(unittest.TestCase):
    def test_touch_only_team_setup_is_not_selected_by_training(self):
        # The old wiggle seed misses the lane on the current field. Reproduce
        # the legacy false positive with a fixed turn, then no inputs at all.
        # The accidental receiver touch sends the ball back toward its own net.
        self.assertFalse(probe("pass_play", 3, 5, .6, PROBES["wiggle"]))
        def coast(tick):
            return Controls(1., .65) if tick < 9 else Controls()
        self.assertTrue(probe("pass_play", 3, 2, .6, coast))
        for size in (1, 2, 3):
            field = Arena(size, Random(98), "fundamentals")
            config = dict.fromkeys(SKILLS, .45) | {"retained_team_passes": True}
            with patch.object(field.schedule, "next", return_value="pass_play"):
                field.cycle.start(field, config)
            self.assertEqual(field.exercise, "pass_play" if size == 1 else "ground_dribble")

    def test_team_focus_proposes_only_verified_joint_examples(self):
        examples = Examples(42, retained_team_passes=True)
        with patch.object(examples, "passing", return_value=True) as verify:
            self.assertTrue(examples.specialist("pass_play", team_only=True))
            self.assertIn(verify.call_args.args[0], (2, 3))
        with patch.object(examples, "_verify_specialist", return_value=True) as verify:
            self.assertTrue(examples.specialist("pass_play"))
            self.assertEqual(verify.call_args.args[1], 1)

    def test_discard_only_legacy_team_pass_examples(self):
        def path(mode):
            x = np.zeros((2, INPUTS), dtype=np.float32)
            x[:,4] = mode
            return x, np.zeros((2,8), dtype=np.int64)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive.save(root / "specialist-demonstrations.bin",
                         ({"pass_play": [path(0), path(.5), path(1)],
                           "low_boost_save": [path(.5)]}, {}))
            archive.save(root / "team-demonstrations.bin",
                         ({"2-control": [path(.5)]}, {"2-control": [path(.5)]}), paired=True)
            ex = Examples(5, root=root, retained_team_passes=True)
            self.assertEqual(len(ex.specialists["pass_play"]), 1)
            self.assertEqual(ex.specialists["pass_play"][0][0][0,4], 0)
            self.assertIn("low_boost_save", ex.specialists)
            self.assertEqual(len(ex.pairs[0]["2-control"]), 1)
            self.assertTrue(ex.dirty)
            ex.save(force=True)
            self.assertFalse(Examples(5, root=root, retained_team_passes=True).dirty)


if __name__ == "__main__":
    unittest.main()
