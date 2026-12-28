import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from arena import Frame
from match_replays import ReplayLessons, _car, _lessons, _scenes, _skill


def car(x, y, vy=0):
    return dict(p=[x, y, 17], v=[0, vy, 0], q=[0, 0, 0, 1], omega=[0] * 3, boost=52)


def clip(source="elite", *, challenge=False):
    return dict(size=1, source=source, frames=[
        dict(ball=[0, 200, 93], ballVelocity=[0, 0, 0], ballSpin=[0, 0, 0],
             cars=[car(0, -1100 + i * 160, 1280), car(0, 1200 - i * 120, -960)
                   if challenge else car(1200, 3500)]) for i in range(8)])


def perspective(rows):
    row = rows[0]
    cars = [_car(i, c) for i, c in enumerate(row["cars"])]
    return Frame(0, cars[0], tuple(cars[1:]), tuple(row["ball"]), tuple(row["ballVelocity"]),
                 spin=tuple(row["ballSpin"]))


class ReplayLessonsTests(unittest.TestCase):
    def test_evidence_is_not_an_input(self):
        approach = clip()
        original = list(_lessons([approach]))
        self.assertTrue(original)
        self.assertEqual(original[0][1], "pathing")
        rows = approach["frames"]
        frame = perspective(rows)
        for i in range(4, 8):
            rows[i]["cars"][0]["boost"] += 12
        revised = list(_lessons([approach]))
        # Depending on policy feasibility this pickup may be excluded.
        self.assertEqual(_skill(frame, rows), "small_pads")
        self.assertTrue(all(f.me.boost == 52 for f, _, _ in revised))
        self.assertEqual(original[0][0], perspective(rows))
        self.assertEqual(original[0][0].ball, (0, 200, 93))
        self.assertFalse(original[0][0].touched)

    def test_contest_requires_both_cars(self):
        rows = _scenes(clip(challenge=True))
        self.assertEqual(_skill(perspective(rows), rows), "challenge")
        for row in rows:
            row["cars"][0]["p"][1] = -1100
        self.assertIsNone(_skill(perspective(rows), rows))

    def test_pass_needs_reception_and_no_interception(self):
        rows = clip()["frames"]
        for i, row in enumerate(rows):
            row["cars"] = [car(0, 40), car(-1400, 400), car(1300, 240), car(1450, 2100)]
            if i > 0:
                row["ball"][0] = 180 * i
                row["ballVelocity"][0] = 1440
        self.assertEqual(_skill(perspective(rows), rows), "pass_play")
        rows[3]["cars"][1]["p"] = [560, 400, 17]
        self.assertNotEqual(_skill(perspective(rows), rows), "pass_play")
        for row in rows:
            row["cars"][1] = car(-1400, 400)
            row["cars"][2] = car(3100, 240)
        self.assertNotEqual(_skill(perspective(rows), rows), "pass_play")

    def test_shot_needs_a_real_impulse(self):
        rows = clip()["frames"]
        for i, row in enumerate(rows):
            row["cars"][0] = car(0, 40)
            if i > 0:
                row["ball"][1] += 300 * i
                row["ballVelocity"][1] = 2400
        self.assertEqual(_skill(perspective(rows), rows), "power_shot")
        rows[0]["ballVelocity"][1] = 2400
        self.assertNotEqual(_skill(perspective(rows), rows), "power_shot")

    def test_bad_clip_and_missing_library_are_not_credited(self):
        bad = clip()
        bad["frames"][3]["cars"][1]["p"][0] = -2200
        self.assertEqual(list(_lessons([bad, {}, None])), [])
        with tempfile.TemporaryDirectory() as folder:
            replay = ReplayLessons(folder)
            self.assertEqual(replay.batch(1), [])
            self.assertEqual(replay.metrics()["used"], 0)
            self.assertEqual(list(Path(folder).iterdir()), [])
            replay.close()

    def test_train_only_priorities_resume_and_accounting(self):
        with tempfile.TemporaryDirectory() as folder:
            data = dict(version=1, train=[clip(k) for k in ("pro", "ssl", "elite")],
                        check=[clip("pro") for _ in range(25)])
            path = Path(folder) / "neural-replays.json"
            path.write_text(json.dumps(data))
            replay = ReplayLessons(folder)
            first = replay.batch(1, limit=1)
            saved = json.loads(json.dumps(replay.state))
            rest = replay.batch(2, limit=2)
            again = ReplayLessons(folder, saved)
            self.assertEqual(rest, again.batch(2, limit=2))
            self.assertEqual(sorted(v[2] for v in first + rest), [.65, .95, 1.])
            self.assertEqual(replay.metrics()["available"], 3)
            self.assertEqual(again.metrics()["used"], 3)
            self.assertEqual(again.metrics()["archiveUsed"], 0)
            self.assertEqual(again.metrics()["pro"], 1)
            self.assertEqual(json.loads(path.read_text()), data)

    def test_unacknowledged_prefetch_never_advances_cursor(self):
        from queue import Queue
        with tempfile.TemporaryDirectory() as folder:
            replay = ReplayLessons(folder)
            replay._proc = object()
            replay._reply = Queue()
            replay._reply.put({"cursor": {"entry": 1}, "clips": [clip()]})
            self.assertIsNone(replay.state["cursor"])
            with patch.object(replay, "_request"):
                self.assertEqual(len(replay.batch(1)), 1)
                replay._reply.put({"cursor": {"entry": 2}, "held": True})
                self.assertEqual(replay.batch(2), [])
            self.assertEqual(replay.state["cursor"], {"entry": 2})
            self.assertEqual(replay.metrics()["scanned"], 2)
            self.assertEqual(replay.metrics()["accepted"], 1)
            self.assertEqual(replay.metrics()["held"], 1)
            self.assertEqual(replay.metrics()["archiveUsed"], 1)

    @unittest.skipUnless(shutil.which("node"), "Node sidecar unavailable")
    def test_one_match_one_split_and_metadata_verification(self):
        script = """
        import assert from "node:assert/strict";
        import {gameKey, sourceFor} from "./scripts/match-replays.mjs";
        const a = "abcd0123-1234-1234-1234-123456789abc";
        const b = a.toUpperCase().replaceAll("-", "");
        assert.equal(gameKey(a, Buffer.from("a")), gameKey(b, Buffer.from("b")));
        assert.notEqual(gameKey(null, Buffer.from("a")), gameKey(null, Buffer.from("b")));
        const pro = {size: 3, matchId: a, ranked: false, source: "pro"};
        assert.equal(sourceFor(pro, {...pro, matchId: b}), "pro");
        assert.equal(sourceFor(pro, {...pro, ranked: true}), "elite");
        assert.equal(sourceFor(pro, {...pro, matchId: "other"}), "elite");
        assert.equal(sourceFor(undefined, pro), "elite");
        """
        subprocess.run(["node", "--input-type=module", "-e", script], check=True, timeout=15,
                       cwd=Path(__file__).resolve().parents[1])

    @unittest.skipUnless(shutil.which("node"), "Node sidecar unavailable")
    def test_labeled_archive_resume_is_read_only_and_no_names_escape(self):
        script = """
        import assert from "node:assert/strict";
        import {walkReplayFiles} from "./scripts/practice-archives.mjs";
        const collect = async cursor => {
          const result = [];
          for await (const row of walkReplayFiles(process.argv[1], cursor, () => false, true)) {
            assert.equal(JSON.stringify(row.cursor).includes("private"), false);
            result.push(row);
          }
          return result;
        };
        const first = await collect(null);
        assert.equal(first.length, 2);
        assert.equal(first[0].meta.source, "elite");
        const rest = await collect(first[0].cursor);
        assert.deepEqual(rest, [first[1]]);
        assert.deepEqual(await collect(rest[0].cursor), []);
        """
        with tempfile.TemporaryDirectory() as folder:
            drop = Path(folder) / "Replay Training"
            drop.mkdir()
            path = drop / "private.zip"
            match = "abcd0123-1234-1234-1234-123456789abc"
            record = dict(id=match, data=dict(blue=dict(players=[{}]), orange=dict(players=[{}])))
            with ZipFile(path, "w") as archive:
                archive.writestr("private/" + match + ".replay", b"sample-a")
                archive.writestr("private/other.replay", b"sample-b")
                archive.writestr("private/metadata.json", json.dumps(record))
            original = path.read_bytes()
            subprocess.run(["node", "--input-type=module", "-e", script, folder],
                           check=True, timeout=15, cwd=Path(__file__).resolve().parents[1])
            self.assertEqual(list(drop.iterdir()), [path])
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
