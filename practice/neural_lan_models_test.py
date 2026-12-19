"""The dashboard may inspect a moving learner. Every LAN seat gets one exact snapshot."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

import lan_models as lan
from neural_live import driver_path, load_approved
from neural_model import Agent, save_tensors
from neural_train import export_driver


class LanModelsTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.local = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.local / "Norm Practice" / "neural"
        self.root.mkdir(parents=True)
        self.agent = Agent().state_dict()

    def checkpoint(self, name, generation, **fields):
        save_tensors(self.root / name, dict(generation=generation, agent=self.agent, **fields))

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-B", str(Path(lan.__file__)), *args],
                              env={**os.environ, "LOCALAPPDATA": str(self.local)},
                              capture_output=True, text=True)

    def test_list_deduplicates_rotating_archived_and_backup_sources(self):
        for path, gen in (("opponents/1.pt", 25), ("league/0.pt", 10), ("training.pt", 27),
                          ("candidate.pt", 25), ("testing.pt", 21), ("pre-upgrade.pt", 13)):
            self.checkpoint(path, gen)
        export_driver(self.root / "exhibition.npz", 25, self.agent)
        export_driver(self.root / "approved-2.npz", 11, self.agent, 2)
        export_driver(self.root / "approved-3.npz", 11, self.agent, 3)
        (self.root / "opponents" / "2.pt").write_bytes(b"corrupt")
        self.checkpoint("opponents/3.pt", True)
        self.checkpoint("opponents/4.pt", 2**53)
        self.checkpoint("unknown.pt", 5)
        self.checkpoint("champions/7.pt", 7)
        (self.root / "champions" / "7.json").write_text(
            json.dumps({"generation": 7, "approvedModes": [1], "passed": False}))
        old = {f: f.read_bytes() for f in self.root.rglob("*") if f.is_file()}
        rows = lan.catalog(self.root)
        self.assertEqual([r["generation"] for r in rows], [27, 25, 21, 13, 11, 10, 7])
        self.assertEqual(rows[1]["sources"], ["Candidate", "Exhibition", "Recent"])
        self.assertEqual(rows[1]["sizes"], [1, 2, 3])
        self.assertEqual(rows[4]["sizes"], [2, 3])
        self.assertEqual(rows[-1]["sizes"], [1])
        self.assertEqual({f: f.read_bytes() for f in old}, old)
        self.assertFalse((self.root / "lan" / "pins").exists())

    def test_selection_freezes_listed_live_weights_even_after_rotation(self):
        self.checkpoint("training.pt", 99, counts={"steps": 1000}, optimizer={"private": True})
        self.checkpoint("opponents/4.pt", 100)
        original = self.agent["actor.bias"].detach().numpy().copy()
        self.assertEqual(len(lan.catalog(self.root)), 2)
        self.agent["actor.bias"].fill_(7)
        self.checkpoint("training.pt", 101)
        self.checkpoint("opponents/4.pt", 400)
        with self.assertRaises(ValueError):
            lan.pin(self.root, 99, 98)
        self.assertFalse((self.root / "lan" / "pins").exists())
        result = self.run_cli("pin", "99", "100")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([r["generation"] for r in json.loads(result.stdout)], [100, 99])
        with patch.object(lan, "CACHE", 2):
            rows = lan.catalog(self.root)
        self.assertEqual([r["generation"] for r in rows], [400, 101, 100, 99])
        self.assertEqual(len(list((self.root / "lan" / "cache").iterdir())), 2)
        for gen in (99, 100):
            actual, weights = lan.load_pinned(self.root, gen, 3)
            self.assertEqual(actual, gen)
            self.assertNotIn("optimizer", weights)
            self.assertNotIn("counts", weights)
            np.testing.assert_array_equal(weights["actor.bias"], original)
        self.assertFalse(lan.ready(self.root, 101, 3))

    def test_modes_and_approved_only_setting_always_apply_at_spawn(self):
        for size in (1, 3):
            export_driver(self.root / f"approved-{size}.npz", 12, self.agent, size)
        export_driver(self.root / "exhibition.npz", 25, self.agent)
        lan.catalog(self.root)
        lan.pin(self.root, 25, 12)
        self.assertEqual([lan.ready(self.root, 12, n) for n in (1, 2, 3)], [True, False, True])
        self.assertTrue(lan.ready(self.root, 25, 3))
        (self.root / "exhibition.disabled").touch()
        self.assertFalse(lan.ready(self.root, 25, 3))
        with self.assertRaises(ValueError):
            lan.pin(self.root, 25)
        export_driver(self.root / "approved-3.npz", 42, self.agent, 3)
        self.assertFalse(lan.ready(self.root, 12, 3))
        self.assertTrue(lan.ready(self.root, 12, 1))
        self.assertEqual([(row["generation"], row["sizes"]) for row in lan.catalog(self.root)],
                         [(42, [3]), (12, [1])])

    def test_pins_survive_history_eviction_and_ignore_invalid_file_names(self):
        with patch.object(lan, "MILESTONES", 2):
            lan.retain(self.root, 2500, self.agent)
            lan.retain(self.root, 5000, self.agent)
            lan.pin(self.root, 2500)
            history = self.root / "lan" / "history"
            (history / "local.npz").write_bytes(b"unrelated")
            lan.retain(self.root, 7500, self.agent)
        self.assertEqual({p.name for p in history.iterdir()}, {"local.npz", "5000.npz", "7500.npz"})
        self.assertTrue(lan.ready(self.root, 2500, 1))
        pin = self.root / "lan" / "pins" / "2500.npz"
        pin.write_bytes((history / "5000.npz").read_bytes())
        self.assertFalse(lan.ready(self.root, 2500, 1))
        self.assertEqual([r["generation"] for r in lan.catalog(self.root)], [7500, 5000])

    def test_rejects_paths_unknown_generations_and_non_integer_modes(self):
        self.assertFalse(lan.ready(self.root, 1, True))
        self.assertFalse(lan.ready(self.root, "../../invalid", 1))
        for args in ((), (1, 2, 3), (False,), (4.5,), (0,), ("1",)):
            with self.assertRaises(ValueError):
                lan.pin(self.root, *args)
        result = self.run_cli("pin", "../training")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "lan").exists())

    def test_cache_and_mode_files_are_checked_by_the_regular_live_loader(self):
        export_driver(self.root / "approved-1.npz", 250, self.agent, 1)
        source = driver_path(self.root / "approved-1.npz")
        lan.catalog(self.root)
        self.assertEqual(lan.pin(self.root, 250, 250)[0]["sizes"], [1])
        pinned = self.root / "lan" / "pins" / "250-1.npz"
        self.assertEqual(load_approved(pinned, 1)[0], 250)
        self.assertEqual(load_approved(source)[0], 250)
        with self.assertRaises(ValueError):
            load_approved(pinned, 2)
