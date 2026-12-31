"""Small rolling cache of complete GPU self-play games for the Brain viewer."""
from collections import deque
import gzip
import json
from pathlib import Path
import re
import shutil
import stat
from threading import Condition, Thread
from time import sleep, time


MAX_CHUNK = 16 << 20
MAX_GAME = 640 << 20
MIN_FREE = 1 << 30
KEEP = 3
EXTRA_LEASES = 2
MARKER = ".norm-brain"
OWN_FILES = {"manifest.json", ".pending", "watch", MARKER}


def _regular(path, *, directory=False):
    """Reject links, including Windows junctions and file hard links."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return False
    if directory:
        return stat.S_ISDIR(info.st_mode)
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1


def _owned(folder):
    return (_regular(folder, directory=True) and _regular(folder / MARKER)
            and (folder / MARKER).stat().st_size == 0)


def _remove(folder):
    # Only a directory created by this writer and containing exclusively
    # its own ordinary files can be retired. Never recursively delete.
    if not _owned(folder):
        return
    files = list(folder.iterdir())
    for path in files:
        if not _regular(path) or (path.name not in OWN_FILES and
                                  not re.fullmatch(r"[0-9]{1,5}\.json\.gz", path.name)):
            return
    (folder / "manifest.json").unlink(missing_ok=True)
    for path in files:
        if path.name not in (MARKER, "manifest.json"):
            path.unlink(missing_ok=True)
    (folder / MARKER).unlink()
    folder.rmdir()


def _publish(folder, name, payload):
    path = folder / name
    temp = folder / ".pending"
    with temp.open("xb") as stream:
        stream.write(payload)
    # The dashboard may momentarily hold a Windows read handle.
    for retry in range(5):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if retry == 4:
                raise
            sleep(.01 * (retry + 1))


def _manifest(packet, previous):
    match = packet["match"]
    start, frames = match["start"], packet["frames"]
    length = start + len(frames)
    starts = previous["starts"] if previous else []
    if (type(start) is not int or start != (previous["length"] if previous else 0)
            or not 1 <= len(frames) <= 96 or length > 15000 or len(starts) >= 1024
            or type(packet["side"]) is not int or packet["side"] not in (0, 1)
            or type(match["done"]) is not bool or type(packet["updated"]) is not int
            or (previous and (previous["side"] != packet["side"] or
                              previous["updated"] > packet["updated"]))):
        raise ValueError("Discontinuous Brain game")
    # All displayed scores precede physics except the window's final result.
    # A lost window, reset or abrupt score change invalidates the entire game.
    score = previous["score"] if previous else [0, 0]
    if frames[0]["score"] != score:
        raise ValueError("Brain game restarted")
    for i, frame in enumerate(frames):
        after = frames[i+1]["score"] if i+1 < len(frames) else match["score"]
        if (frame["tick"] != i or frame["leagueUpdate"] != packet["leagueUpdate"]
                or len(after) != 2 or any(type(v) is not int for v in after)
                or after[0] < score[0] or after[1] < score[1] or sum(after)-sum(score) > 1):
            raise ValueError("Invalid Brain game frame")
        score = after
    return dict(version=1, id=match["id"], mode=packet["mode"], side=packet["side"],
                updated=packet["updated"], length=length, score=score, done=match["done"],
                starts=[*starts, start])


class GameStore:
    """One writer. The trainer only queues CPU snapshots, never waits for disk."""
    def __init__(self, folder):
        self.root = Path(folder) / "brain-games"
        self.active = {}
        self.ready = Condition()
        self.pending = deque()
        self.closed = False
        self.worker = Thread(target=self._run, name="Norm Brain recordings", daemon=True)
        try:
            self.worker.start()
        except RuntimeError:
            self.closed = True

    def append(self, packet):
        try:
            with self.ready:
                if (self.closed or len(self.pending) >= 3 or not isinstance(packet, dict)
                        or not isinstance(packet.get("match"), dict)
                        or not 1 <= len(packet["frames"]) <= 96):
                    return False
                # The short preview may renumber ticks on the same frames.
                # Share only the immutable nested readings with the writer.
                self.pending.append(dict(packet, match=packet["match"].copy(),
                                         frames=[frame.copy() for frame in packet["frames"]]))
                self.ready.notify()
                return True
        except (KeyError, TypeError, AttributeError, MemoryError):
            return False

    def close(self):
        with self.ready:
            if self.closed:
                return
            self.closed = True
            self.ready.notify()
        self.worker.join()

    def _run(self):
        try:
            self._prepare()
            self._prune()
        except OSError:
            pass
        while True:
            with self.ready:
                self.ready.wait_for(lambda: self.pending or self.closed)
                if not self.pending:
                    return
                packet = self.pending.popleft()
            try:
                self._write(packet)
            except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError,
                    MemoryError, RecursionError):
                # Discard only the affected match. Any later chunks from it
                # will be ignored until a new kickoff supplies offset zero.
                for mode, (current, _) in list(self.active.items()):
                    if packet["match"].get("id") == current["id"]:
                        del self.active[mode]
                        try:
                            self._prepare()
                            _remove(self.root / str(current["id"]))
                        except OSError:
                            pass
            finally:
                del packet

    def _prepare(self):
        self.root.parent.mkdir(parents=True, exist_ok=True)
        if not _regular(self.root.parent, directory=True):
            raise OSError("Invalid match folder")
        self.root.mkdir(exist_ok=True)
        if not _regular(self.root, directory=True):
            raise OSError("Invalid Brain cache")

    def _prune(self):
        live = {str(m["id"]) for m, _ in self.active.values()}
        finished = []
        for folder in self.root.iterdir():
            if folder.name in live or not re.fullmatch(r"[1-9][0-9]{0,14}", folder.name):
                continue
            try:
                if not _owned(folder):
                    continue
                path = folder / "manifest.json"
                if _regular(path) and path.stat().st_size <= 16384:
                    try:
                        data = json.loads(path.read_bytes())
                    except (ValueError, RecursionError):
                        # An interrupted write cannot count as a finished
                        # match or leave its unplayable segments behind.
                        data = None
                    if (isinstance(data, dict) and data.get("done") is True
                            and data.get("id") == int(folder.name) and type(data.get("updated")) is int):
                        finished.append((data["updated"], folder))
                        continue
                _remove(folder)
            except OSError:
                continue
        # Paused viewers refresh a lease so a long pause can outlive several
        # newer games. Bound even the exceptional case of many open viewers.
        leased = 0
        for _, folder in sorted(finished, reverse=True)[KEEP:]:
            try:
                watch = folder / "watch"
                if leased < EXTRA_LEASES and _regular(watch) and 0 <= time()-watch.stat().st_mtime < 60:
                    leased += 1
                    continue
                _remove(folder)
            except OSError:
                continue

    def _write(self, packet):
        mode, match = packet["mode"], packet["match"]
        game = match["id"]
        if (type(mode) is not int or mode not in (1, 2, 3)
                or type(game) is not int or not 0 < game < 10**15
                or packet["source"] != "training" or packet["rival"] != "self"
                or packet["architecture"] != "large"):
            return
        self._prepare()
        folder = self.root / str(game)
        if match["start"] == 0:
            self.active.pop(mode, None)
            self._prune()
            previous, size = None, 0
        else:
            previous, size = self.active.get(mode, (None, 0))
            if not previous or previous["id"] != game or not _owned(folder):
                return
        manifest = _manifest(packet, previous)
        if shutil.disk_usage(self.root).free < MIN_FREE:
            raise OSError("Insufficient space for Brain recording")
        raw = json.dumps(packet, allow_nan=False, separators=(",", ":")).encode()
        if len(raw) > MAX_CHUNK:
            raise ValueError("Oversized Brain chunk")
        payload = gzip.compress(raw, compresslevel=1, mtime=0)
        size += len(payload)
        if len(payload) > MAX_CHUNK or size > MAX_GAME:
            raise ValueError("Oversized Brain game")
        if previous is None:
            folder.mkdir()
            (folder / MARKER).touch(exist_ok=False)
        _publish(folder, f'{match["start"]}.json.gz', payload)
        _publish(folder, "manifest.json", json.dumps(manifest, separators=(",", ":")).encode())
        if manifest["done"]:
            self.active.pop(mode, None)
            self._prune()
        else:
            self.active[mode] = manifest, size
