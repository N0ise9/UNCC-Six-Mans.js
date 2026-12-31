"""Bounded game recording and recovery, without a trainer or GPU."""
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import league_brain_store as cache


def packet(game, start=0, ticks=2, *, mode=2, before=(0, 0), after=(0, 0), done=True):
    return dict(version=1, source="training", architecture="large", rival="self",
                side=1, mode=mode, updated=game+start, leagueUpdate=1000+start,
                match=dict(id=game, start=start, done=done, score=list(after)),
                frames=[dict(tick=i, score=list(before), leagueUpdate=1000+start,
                             network="activity", overtime=start > 96) for i in range(ticks)])


class GameStorage(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "match"
        self.games = self.folder / "brain-games"

    def record(self, *packets):
        writer = cache.GameStore(self.folder)
        try:
            for part in packets:
                self.assertTrue(writer.append(part))
        finally:
            writer.close()
        self.assertFalse(writer.worker.is_alive())
        self.assertFalse(writer.append(packet(999)))

    def manifest(self, game):
        return json.loads((self.games / str(game) / "manifest.json").read_bytes())

    def test_windows_are_independently_readable_through_last_overtime_goal(self):
        parts = [packet(44, ticks=13, done=False), packet(44, 13, ticks=96, done=False),
                 packet(44, 109, ticks=1, after=(1, 0))]
        self.record(*parts)
        self.assertEqual(self.manifest(44),
                         dict(version=1, id=44, mode=2, side=1, updated=153, length=110,
                              score=[1, 0], done=True, starts=[0, 13, 109]))
        for start, part in zip([0, 13, 109], parts, strict=True):
            data = (self.games / "44" / f"{start}.json.gz").read_bytes()
            self.assertEqual(json.loads(gzip.decompress(data)), part)

    def test_closed_brain_records_a_full_match_and_preserves_the_next_kickoff(self):
        import torch
        from gpu_match import SECONDS, HZ
        from league_brain import MatchFeed, watch
        from league_large import Policy
        from league_memory import SHAPE
        from match_freedom import INPUTS, PRESSES

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            student = SimpleNamespace(model=Policy().eval(), bias=torch.as_tensor(PRESSES))
        clock = SimpleNamespace(left=torch.tensor([SECONDS*HZ]), paused=torch.tensor([0]),
                                kickoff=torch.tensor([True]), scores=torch.zeros(1, 2))
        feed = MatchFeed(self.folder)
        self.addCleanup(feed.close)
        state = SimpleNamespace(ball=torch.zeros(1, 9), cars=torch.zeros(1, 2, 19),
                                scores=torch.zeros(1, 2), events=torch.zeros(1, 2, 7))
        state.cars[:, :, 9] = state.cars[:, :, 14] = 1
        credits = SimpleNamespace(credits=torch.zeros(1, 2, 8))

        def rollout(scene, scores, final, end=None):
            viewer = watch(self.folder.parent, 11, 50+scene, record=True)
            self.assertFalse(viewer.previewing)
            trace = feed.select(viewer, 1, clock, scene)
            self.assertEqual(trace.car, 0)
            rows = []
            for i, score in enumerate(scores):
                state.scores[0] = torch.tensor(score)
                state.ball[0, 0] = scene*100+i
                row = SimpleNamespace(x=torch.zeros(2, INPUTS), past=torch.zeros(2, *SHAPE),
                                      a=torch.zeros(2, 8), earned=torch.zeros(2), value=torch.zeros(2))
                trace.before(state, torch.zeros(1, 3))
                trace.after(state, credits, row.a[None])
                trace.overtime.append(torch.tensor(score == [1, 1]))
                rows.append(row)
            trace.end = end
            trace.match.update(done=end is not None, score=final)
            trace.final_score = [0, 0] if end is not None else final
            trace.publish(student, rows)
            self.assertTrue(trace.recorded)
            feed.advance(trace)
            return trace.recording.identity

        first = rollout(0, [[0, 0], [0, 0]], [0, 1])
        next_game = rollout(3, [[0, 1], [1, 1], [1, 1], [0, 0], [0, 0]], [2, 1], end=3)
        feed.close()
        self.assertNotEqual(first, next_game)
        self.assertFalse((self.folder / "brain-training.json").exists())
        self.assertTrue(self.manifest(first)["done"])
        self.assertEqual(self.manifest(first)["starts"], [0, 2])
        self.assertEqual(self.manifest(first)["length"], 5)
        self.assertEqual(self.manifest(first)["score"], [2, 1])
        self.assertFalse(self.manifest(next_game)["done"])
        self.assertEqual(self.manifest(next_game)["length"], 2)
        self.assertEqual(self.manifest(next_game)["score"], [0, 0])
        for game, start, balls, update in [(first, 0, [0, 1], 50), (first, 2, [300, 301, 302], 53),
                                           (next_game, 0, [303, 304], 53)]:
            blob = (self.games / str(game) / f"{start}.json.gz").read_bytes()
            frames = json.loads(gzip.decompress(blob))["frames"]
            self.assertEqual([f["ball"][0] for f in frames], balls)
            self.assertEqual([f["tick"] for f in frames], list(range(len(balls))))
            self.assertTrue(all(f["leagueUpdate"] == update and f["network"] for f in frames))

    def test_interleaved_modes_roll_over_without_splicing(self):
        self.record(packet(1, mode=1, done=False), packet(2, mode=2, done=False),
                    packet(3, mode=1, done=False))
        self.assertFalse((self.games / "1").exists())
        self.assertFalse(self.manifest(2)["done"])
        self.assertFalse(self.manifest(3)["done"])
        # A restarted process cannot continue either simulation.
        self.record(packet(2, start=2), packet(4))
        self.assertEqual([p.name for p in self.games.iterdir()], ["4"])

    def test_gap_score_reset_and_malformed_ticks_do_not_finish_a_match(self):
        for bad in (packet(1, start=3, before=(0, 1), after=(0, 1)),
                    packet(1, start=2), packet(1, start=2, before=(0, 1), after=(0, 3))):
            self.record(packet(1, after=(0, 1), done=False), bad, packet(2))
            self.assertFalse((self.games / "1").exists())
        bad = packet(1)
        bad["frames"][0]["tick"] = 2
        self.record(bad, dict(packet(3), source="lan"), packet(4))
        self.assertEqual({p.name for p in self.games.iterdir()}, {"2", "4"})

    def test_preserve_recent_games_and_active_lease_then_reap_expired(self):
        self.record(packet(1), packet(2), packet(3))
        watch = self.games / "1" / "watch"
        watch.touch()
        self.record(packet(4), packet(5))
        self.assertEqual({p.name for p in self.games.iterdir()}, {"1", "3", "4", "5"})
        os.utime(watch, (1, 1))
        self.record(packet(6))
        self.assertEqual({p.name for p in self.games.iterdir()}, {"4", "5", "6"})

    def test_only_managed_files_can_be_removed(self):
        self.record(packet(11, mode=1, done=False), packet(12, mode=2, done=False))
        unexpected = self.games / "11" / "my-notes.txt"
        unexpected.write_text("keep", encoding="utf8")
        (self.games / "12" / "manifest.json").write_bytes(b'{"version":')
        foreign = self.games / "13"
        foreign.mkdir()
        (foreign / "0.json.gz").touch()
        self.record(packet(13))
        self.assertEqual(unexpected.read_text(encoding="utf8"), "keep")
        self.assertEqual((foreign / "0.json.gz").stat().st_size, 0)
        self.assertFalse((self.games / "12").exists())

    def test_linked_root_is_never_followed(self):
        self.folder.mkdir()
        target = self.folder.parent / "other"
        target.mkdir()
        if os.name == "nt":
            # Junctions are Windows reparse points that require no admin
            # rights, unlike symbolic links on a normal desktop.
            import _winapi
            _winapi.CreateJunction(str(target), str(self.games))
        else:
            self.games.symlink_to(target, target_is_directory=True)
        self.record(packet(1))
        self.assertEqual(list(target.iterdir()), [])

    def test_disk_failure_cannot_advertise_partial_game_or_poison_next_one(self):
        publish = cache._publish

        def interrupted(folder, name, data):
            if folder.name == "1" and name == "manifest.json":
                raise PermissionError("locked")
            publish(folder, name, data)

        with patch.object(cache, "_publish", interrupted):
            self.record(packet(1, done=False), packet(1, start=2), packet(2))
        self.assertFalse((self.games / "1").exists())
        self.assertTrue(self.manifest(2)["done"])
        with patch.object(cache, "MIN_FREE", 2**64):
            self.record(packet(3))
        self.assertFalse((self.games / "3").exists())

    def test_slow_disk_drops_backlog_and_does_not_retain_mutable_preview_ticks(self):
        entered, release = Event(), Event()
        writer = cache.GameStore(self.folder)
        original = writer._write

        def stalled(snapshot):
            entered.set()
            release.wait(5)
            original(snapshot)

        try:
            with patch.object(writer, "_write", stalled):
                part = packet(1)
                self.assertTrue(writer.append(part))
                self.assertTrue(entered.wait(2))
                part["match"]["start"] = 100
                part["frames"][0]["tick"] = 100
                for i in range(2, 5):
                    self.assertTrue(writer.append(packet(i, done=False)))
                self.assertFalse(writer.append(packet(5)))
        finally:
            release.set()
            writer.close()
        self.assertTrue(self.manifest(1)["done"])
        self.assertFalse((self.games / "5").exists())
