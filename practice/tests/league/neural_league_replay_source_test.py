import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import league_replay_source as library


def sample(guid, replay_id):
    def field(name, value):
        return ((len(name)+1).to_bytes(4, "little") + name + b"\0\x0c\0\0\0StrProperty\0"
                b"%\0\0\0\0\0\0\0!\0\0\0" + value.encode() + b"\0")
    header = field(b"Id", replay_id) + field(b"MatchGUID", guid)
    return len(header).to_bytes(4, "little") + b"\0"*4 + header


class LibraryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.drop = self.home / "bot" / "Replay Training"
        self.drop.mkdir(parents=True)
        (self.home / "competitive").mkdir()
        self.library = self.home / "library"
        self.library.mkdir()
        (self.home / "bot-home.txt").write_text(str(self.drop.parent))
        (self.drop / "Sources.txt").write_text(f'# comment\n"{self.library}"\n{self.library}\nrelative\n', encoding="utf-8-sig")

    def test_game_identity(self):
        key = library.game_key
        self.assertEqual(key(sample("a"*32, "b"*32)), key(sample("A"*32, "c"*32)))
        self.assertNotEqual(key(sample("0"*32, "b"*32)), key(sample("0"*32, "c"*32)))
        raw = b"opaque"
        self.assertEqual(key(raw), hashlib.sha256(raw).hexdigest())

    def test_neural_sources_resume_same_library_independently_of_bot(self):
        for name in ("a", "b"):
            (self.library / f"{name}.replay").write_bytes(name.encode())
        games = list(library.stream(self.home))
        cursor = games[0][0]
        discord = self.drop / "Sources.txt"
        discord.write_text("# disabled")
        with self.assertRaises(FileNotFoundError):
            list(library.stream(self.home, cursor))
        sources = self.home / "competitive" / "league" / "Sources.txt"
        sources.parent.mkdir()
        sources.write_text(f'# separate\n"{self.library}"\n', encoding="utf-8")
        (self.drop / "bot-only.replay").write_bytes(b"bot")
        self.assertEqual(list(library.stream(self.home, cursor)), games[1:])
        self.assertEqual(discord.read_text(), "# disabled")
        sources.write_text("# empty")
        with self.assertRaises(FileNotFoundError):
            list(library.stream(self.home, cursor))

    def test_mode_metadata_zip64_resume_and_cache(self):
        def ssl(player):
            return {"id": {"platform":"steam", "id":player}, "rank":{"id":"supersonic-legend", "tier":22}}
        row = {"id":"game", "blue":{"players":[ssl("1")]}, "orange":{"players":[ssl("2")]},
               "playlist_id":"ranked-duels"}
        with zipfile.ZipFile(self.library / "high_level.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            with archive.open("1v1/game.replay", "w", force_zip64=True) as out:
                out.write(b"ranked")
            archive.writestr("1v1_ballchasing_info.jsonl", json.dumps(row))
            archive.writestr("2v2/game.replay", b"wrong mode")
            archive.writestr("2v2/metadata.json", json.dumps({"id":"game","data":row}))
            archive.writestr("3v3/broken.replay", b"")
        with zipfile.ZipFile(self.library / "RLCS 2026.zip", "w") as archive:
            archive.writestr("final.replay", b"final")
        (self.drop / "loose.replay").write_bytes(b"ranked")
        runs = list(library.stream(self.home))
        self.assertEqual(len(runs), 5)
        self.assertEqual(runs[-1][0]["total"], 5)
        self.assertEqual({r[2]:r[3] for r in runs if r[2] != "elite"}, {"ssl":b"ranked","pro":b"final"})
        self.assertEqual(len({r[1] for r in runs}), 4)
        self.assertEqual(sum(r[-1] is None for r in runs), 1)
        with patch.object(library, "_metadata", side_effect=AssertionError("unexpected metadata read")):
            self.assertEqual(list(library.stream(self.home, runs[1][0])), runs[2:])
        (self.drop / "added.replay").write_bytes(b"new")
        self.assertEqual(len(list(library.stream(self.home, runs[-1][0]))), 6)
        self.library.rename(self.home / "disconnected")
        with self.assertRaises(OSError):
            list(library.stream(self.home, runs[-1][0]))

    def test_conflicting_metadata(self):
        with zipfile.ZipFile(self.library / "high_level.zip", "w") as archive:
            archive.writestr("1v1/game.replay", b"one")
            row = {"id":"game", "blue":{"players":[{"id":{"platform":"steam","id":"1"}}]},
                   "orange":{"players":[{"id":{"platform":"steam","id":"2"}}]}, "playlist_id":"private",
                   "server":{"name":"RLCS-Final"}}
            archive.writestr("1v1/metadata.json", json.dumps({"id":"game","data":row})+"\n"+json.dumps({"id":"game"}))
        self.assertEqual(list(library.stream(self.home))[0][2], "elite")

    def test_modified_archive_does_not_advance_cursor(self):
        path = self.library / "changing.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("game.replay", b"one")
            archive.writestr("extra.replay", b"two")
        reader = library.stream(self.home)
        self.addCleanup(reader.close)
        next(reader)
        with path.open("ab") as file:
            file.write(b"changed")
        with self.assertRaises(OSError):
            next(reader)


if __name__ == "__main__":
    unittest.main()
