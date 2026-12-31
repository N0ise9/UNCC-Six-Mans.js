"""Preserve verified v6 and v7 demonstrations across the field upgrade."""
from hashlib import sha256
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import neural_demonstrations as archive
from neural_features import INPUTS, V6_WIDTH, VERSION, WIDTH


def legacy_path(kind, name, seed):
    # Deliberately different observations on either side of the old boundary.
    rng = np.random.default_rng(seed)
    states = rng.uniform(-1, 1, (4, 2, 368)).astype("<f4")
    states[:, :, 4] = .5
    actions = rng.integers(0, 2, (4, 8), dtype="u1")
    actions[:, 0] = 2
    return kind, name, states, actions


def legacy_archive(paired, paths, version=6, columns=736):
    # Independent of the current save function and its format constants.
    magic = b"NORMDUO2" if paired else b"NORMSEQ2"
    data = bytearray(pack("<8sHH", magic, version, columns))
    for kind, name, x, y in paths:
        data.extend(pack("<BBH", kind, len(name), len(x)))
        data.extend(name.encode("ascii"))
        data.extend(x.tobytes())
        data.extend(y.tobytes())
    return bytes(data) + sha256(data).digest()


class DemonstrationUpgradeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_v7_routes_survive_in_both_slices_without_inventing_field_history(self):
        path = self.root / "routes.bin"
        kind, name, x, y = legacy_path(0, "wave_dash", 19)
        routes = np.zeros((4, 2, 32), dtype="<f4")
        routes[:, 0, -1] = .7
        routes[:, 1, -1] = .25
        original = np.concatenate((x, routes), axis=2)
        path.write_bytes(legacy_archive(False, [(kind, name, original, y)], version=7, columns=800))
        (states, actions), = archive.load(path)[0][name]
        expanded = states.reshape(4, 2, WIDTH)
        np.testing.assert_array_equal(expanded[:, :, :400], original)
        np.testing.assert_array_equal(expanded[:, :, 400:], 0)
        np.testing.assert_array_equal(actions, y)

    def test_both_banks_retain_every_slice_and_action_across_a_v8_save(self):
        self.assertEqual((VERSION, V6_WIDTH, WIDTH, INPUTS), (8, 368, 640, 1280))
        for paired, names in ((False, ("wave_dash", "lix_jump")), (True, ("2-back", "2-back"))):
            with self.subTest(paired=paired):
                paths = [legacy_path(i, name, i) for i, name in enumerate(names)]
                old = self.root / "legacy.bin"
                current = self.root / "current.bin"
                original = legacy_archive(paired, paths)
                old.write_bytes(original)
                banks = archive.load(old, paired=paired)
                self.assertEqual(old.read_bytes(), original)
                archive.save(current, banks, paired=paired)
                self.assertEqual(current.read_bytes()[8:12], pack("<HH", 8, 1280))
                for loaded in (banks, archive.load(current, paired=paired)):
                    for kind, name, x, y in paths:
                        (states, actions), = loaded[kind][name]
                        self.assertEqual(states.shape, (len(x), INPUTS))
                        self.assertEqual(states.dtype, np.float32)
                        self.assertEqual(actions.dtype, np.int64)
                        frames = states.reshape(len(x), 2, WIDTH)
                        np.testing.assert_array_equal(frames[:, :, :V6_WIDTH], x)
                        np.testing.assert_array_equal(frames[:, :, V6_WIDTH:], 0)
                        np.testing.assert_array_equal(actions, y)

    def test_corrupt_legacy_records_invalidate_the_whole_archive(self):
        file = self.root / "broken.bin"
        single = [legacy_path(0, "wave_dash", 0)]
        pair = [legacy_path(i, "2-back", i) for i in range(2)]
        valid = legacy_archive(False, single)
        bad_action = legacy_path(1, "lix_jump", 3)
        bad_action[3][-1, 6] = 2
        bad_frame = legacy_path(1, "lix_jump", 4)
        bad_frame[2][-1, 1, -1] = np.nan
        cases = (
            ("checksum", False, valid[:-1]+bytes([valid[-1] ^ 1])),
            ("wrong width", False, legacy_archive(False, single, columns=800)),
            ("wrong version", False, legacy_archive(False, single, version=5)),
            ("wrong archive", True, valid),
            ("invalid action", False, legacy_archive(False, single+[bad_action])),
            ("invalid observation", False, legacy_archive(False, single+[bad_frame])),
            ("missing receiver", True, legacy_archive(True, pair[:1])),
        )
        pair[1][2][0, 0, 4] = 1.
        for name, paired, data in (*cases, ("wrong team size", True, legacy_archive(True, pair))):
            with self.subTest(problem=name):
                file.write_bytes(data)
                with self.assertRaises(ValueError):
                    archive.load(file, paired=paired)
                self.assertEqual(file.read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
