"""Regression tests for the read-only encoder comparison."""
from pathlib import Path
import tempfile
import unittest

import torch

import gpu_parity as parity
from gpu_actor import Actor


class ParityTest(unittest.TestCase):
    def test_shuffled_pads_with_small_geometry_differences(self):
        layout = [(x + (2 if i % 8 == 0 else 0), y, i >= 28)
                  for i, (x, y) in enumerate(parity.PADS)]
        self.assertEqual(parity._pad_order(tuple(reversed(layout))), list(reversed(range(34))))
        layout[1] = layout[0]
        with self.assertRaises(ValueError):
            parity._pad_order(tuple(layout))

    def test_early_finish_excludes_unused_history_rows(self):
        driver = Actor(0, "cpu", None).driver.export()
        rows, fields, length = parity._window((driver, driver), 2, 617, "kickoff", 1)
        cpu, batch = parity._encode([(rows, fields, length), (rows.copy(), fields.copy(), 4)], "cpu")
        self.assertEqual(len(cpu), (length+4)*4)
        torch.testing.assert_close(cpu[:, :21], batch[:, :21], atol=2e-6, rtol=0.)
        torch.testing.assert_close(cpu[:, -17:], batch[:, -17:])
        torch.testing.assert_close(cpu[:, 26], batch[:, 26])

    def test_identical_weights_and_read_only_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "snapshot.pt"
            torch.save(dict(generation=17, model=Actor(17, "cpu", None).model.state_dict()), path)
            before = path.read_bytes()
            report = parity.evaluate(path, path, seeds=1, seconds=1, device="cpu")
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(tmp).iterdir()), [path])
        self.assertEqual(report["windows"], 2)
        self.assertEqual(report["decisions"], 2*6*15)
        for name in ("weightChangeCpu", "weightChangeBatched"):
            self.assertTrue(all(v == 0. for v in report[name].values()))
        self.assertLess(report["candidateScale04"]["expectedButtonMismatchPct"],
                        report["candidateScale1"]["expectedButtonMismatchPct"])


if __name__ == "__main__":
    unittest.main()
