"""Resumable replay stream. Archives and metadata stay on their original drive."""
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
import re
import stat
import tempfile
import zipfile
import zlib


MAX_REPLAY = 32 << 20
MAX_ROW = 1 << 20
MAX_METADATA = 12 << 30
MODE = re.compile(r"([123])v\1", re.I)
RANKED = {"ranked-duels": 1, "ranked-doubles": 2, "ranked-standard": 3, "ranked-solo-standard": 3}
HEADER_ID = re.compile(rb"(?:\x0a\0\0\0(MatchGUID)|\x03\0\0\0(Id))\0\x0c\0\0\0StrProperty\0"
                       rb".{8}(?:\x21|\x25)\0\0\0([a-f0-9-]{32,36})\0", re.I | re.S)


def game_key(raw):
    """Keep all POVs of a match on the same side of the split across archives."""
    header_size = int.from_bytes(raw[:4], "little")
    fallback = None
    if 0 < header_size <= len(raw) - 8:
        for match in HEADER_ID.finditer(raw, 8, 8 + header_size):
            value = match[3].replace(b"-", b"").lower()
            if len(value) != 32 or value == b"0" * 32:
                continue
            if match[1]:
                return hashlib.sha256(b"game:" + value).hexdigest()
            fallback = hashlib.sha256(b"replay:" + value).hexdigest()
    return fallback or hashlib.sha256(raw).hexdigest()


def _linked(info):
    return stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT


def _roots(home):
    # A dedicated list lets the learner read an archive without enabling
    # ingestion of the same games by the Discord bot.
    config = Path(home) / "competitive" / "league" / "Sources.txt"
    roots = []
    try:
        info = config.lstat()
    except FileNotFoundError:
        drop = Path((Path(home) / "bot-home.txt").read_text(encoding="utf-8-sig").strip()) / "Replay Training"
        config = drop / "Sources.txt"
        roots.append(drop)
        try:
            info = config.lstat()
        except FileNotFoundError:
            return roots
    if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 65536:
        raise ValueError("Invalid Replay Training Sources.txt")
    for line in config.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r'^"(.+)"$', r'\1', line)
        if os.name == "nt" and (not re.match(r"^[a-z]:[\\/]", line, re.I) or re.search(r'[<>:"|?*]', line[2:])):
            continue
        path = Path(os.path.normpath(line))
        if path.is_absolute() and path.parent != path and not re.search(r"[\x00-\x1f]", line):
            roots.append(path)
    return sorted({path for path in roots if not any(parent in roots for parent in path.parents)})


def _files(root):
    if _linked(root.lstat()):
        raise ValueError("Replay source must be a regular directory")
    with os.scandir(root) as directory:
        for entry in sorted(directory, key=lambda item: item.name):
            info = entry.stat(follow_symlinks=False)
            if _linked(info):
                continue
            if stat.S_ISDIR(info.st_mode):
                yield from _files(Path(entry.path))
            elif stat.S_ISREG(info.st_mode) and entry.name.lower().endswith((".zip", ".replay", ".jsonl", "metadata.json")):
                yield Path(entry.path), info


def _rank(row, mode):
    # HL-RL-24 uses a flat Ballchasing record. HL-RL-26 nests it in data.
    data = row.get("data", row)
    blue, orange = data["blue"]["players"], data["orange"]["players"]
    size = len(blue)
    if (size not in (1, 2, 3) or size != len(orange) or (mode and size != mode)
            or data.get("id") != row["id"] or data.get("status", "ok") != "ok"
            or data.get("team_size", size) != size or row.get("gameplay_duration", 90) < 90):
        return "elite"
    roster = blue + orange
    ids = set()
    for player in roster:
        ident = player["id"]
        if (player.get("bot") or player.get("is_bot") or player.get("player_number")
                or ident.get("player_number") or not ident["platform"].strip() or not ident["id"].strip()):
            return "elite"
        ids.add((ident["platform"] + ":" + ident["id"]).lower())
    if len(ids) != len(roster) or ("players" in row and sorted(p.lower() for p in row["players"]) != sorted(ids)):
        return "elite"
    playlist = data["playlist_id"]
    match_type = data.get("match_type", "Online")
    if (data.get("server") or {}).get("name", "").lower().startswith("rlcs"):
        if playlist in ("private", "tournament", "local-lobby") and match_type in ("Online", "Private", "Tournament", "LAN", "Lan"):
            return "pro"
    elif (RANKED.get(playlist) == size and match_type in ("Online", "Ranked")
          and all(p["rank"]["id"] == "supersonic-legend" and p["rank"].get("tier", 22) == 22 for p in roster)):
        return "ssl"
    return "elite"


def _metadata(reader, mode):
    ranks = {}
    for _ in range(200_000):
        line = reader.readline(MAX_ROW + 1)
        if not line:
            break
        if len(line) > MAX_ROW:
            while line and not line.endswith(b"\n"):
                line = reader.readline(MAX_ROW)
            continue
        try:
            row = json.loads(line)
            key = row["id"].lower()
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            continue
        try:
            ranks[key] = _rank(row, mode) if key not in ranks else "elite"
        except (ValueError, KeyError, TypeError, AttributeError):
            ranks[key] = "elite"
    return ranks


def _mode(folder):
    match = MODE.fullmatch(folder.rsplit("/", 1)[-1])
    return int(match[1]) if match else 0


def _labels(items, archive, cache):
    # Only keep anonymous classification bytes in archive order. Re-reading
    # gigabytes of JSON on every restart can otherwise delay the first report.
    if cache:
        try:
            with cache.open("rb") as reader:
                checksum, encoded = reader.read(32), reader.read(len(items) + 1)
            if (len(encoded) == len(items) and hashlib.sha256(encoded).digest() == checksum
                    and max(encoded, default=0) < len(LABELS)):
                return encoded
        except OSError:
            pass
    ranks = {}
    for path, item, size in items:
        if not path.lower().endswith((".json", ".jsonl")):
            continue
        folder, _, filename = path.rpartition("/")
        old = re.fullmatch(r"(([123])v\2)_ballchasing_info\.jsonl", filename, re.I)
        if old:
            folder = (folder + "/" if folder else "") + old[1]
        elif filename.lower() not in ("metadata.json", "metadata.jsonl"):
            continue
        if archive and item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            continue
        if 0 < size <= MAX_METADATA:
            try:
                with (archive.open(item) if archive else item.open("rb")) as reader:
                    ranks[folder] = _metadata(reader, _mode(folder))
            except (zipfile.BadZipFile, EOFError, RuntimeError, zlib.error):
                ranks[folder] = {}
    encoded = bytearray(len(items))
    for i, (path, item, size) in enumerate(items):
        if path.lower().endswith(".replay"):
            folder, _, filename = path.rpartition("/")
            encoded[i] = LABELS.index(ranks.get(folder, {}).get(filename[:-7].lower(), "elite"))
    if cache and ranks:
        try:
            cache.parent.mkdir(exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as out:
                out.write(hashlib.sha256(encoded).digest() + encoded)
            Path(out.name).replace(cache)
        except OSError:
            pass  # Caching is optional, including on a read-only AI directory.
    return encoded


LABELS = ("elite", "ssl", "pro")


def _groups(items, archive, name, groups, cache=None):
    rlcs = re.fullmatch(r"RLCS 20\d\d", name, re.I)
    for (path, item, size), label in zip(items, _labels(items, archive, cache), strict=True):
        if path.lower().endswith(".replay"):
            rank = "pro" if rlcs else LABELS[label]
            groups[name, _mode(path.rpartition("/")[0]), rank].append((archive, item, size))


def _read(archive, item, size):
    if not 0 < size <= MAX_REPLAY:
        return None
    if archive and (item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or item.compress_size > MAX_REPLAY + (1 << 20) or item.flag_bits & 1):
        return None
    try:
        with (archive.open(item) if archive else item.open("rb")) as reader:
            data = reader.read(MAX_REPLAY + 1)
        return data if len(data) == size else None
    except (zipfile.BadZipFile, EOFError, RuntimeError, zlib.error):
        return None


def stream(home, cursor=None, *, cache_labels=True):
    """Yield (JSON cursor after this item, opaque game key, rank, replay bytes).

    The learner owns the processed-key set. A changed library restarts at zero
    to avoid overlooking newly inserted members. Missing drives raise OSError.
    """
    signature = hashlib.sha256(b"replay-library-v1")
    groups = defaultdict(list)
    fingerprints = {}
    with ExitStack() as stack:
        for root in _roots(home):
            loose = []
            for path, info in _files(root):
                stamp = repr((str(path), info.st_size, info.st_mtime_ns, info.st_ino)).encode()
                signature.update(stamp)
                if path.suffix.lower() != ".zip":
                    loose.append((path.as_posix(), path, info.st_size))
                    continue
                archive = stack.enter_context(zipfile.ZipFile(path))
                fingerprints[archive] = info.st_size, info.st_mtime_ns
                if len(archive.filelist) > 500_000:
                    raise ValueError("Too many entries in replay archive")
                items = [(entry.filename.replace("\\", "/"), entry, entry.file_size)
                         for entry in archive.filelist if not entry.is_dir() and not entry.filename.startswith("__MACOSX/")
                         and stat.S_IFMT(entry.external_attr >> 16) in (0, stat.S_IFREG)]
                cache_key = hashlib.sha256(b"labels-v1" + stamp).hexdigest()
                cache = Path(home) / "competitive" / "replay-labels" / cache_key if cache_labels else None
                _groups(items, archive, path.stem, groups, cache)
                del items
            _groups(loose, None, "", groups)
        # Shuffle within each bucket, then spread its examples throughout
        # the whole epoch. Small RLCS sets don't get exhausted on day one.
        order = []
        rng = random.Random(735121)
        for (_, _, rank), group in sorted(groups.items()):
            rng.shuffle(group)
            order.extend((i / len(group), rank, record) for i, record in enumerate(group))
        order.sort(key=lambda row: row[0])
        groups.clear()
        if not order and cursor and cursor.get("total", 0):
            # A missing library is not evidence of finishing the first pass.
            raise FileNotFoundError("No replays available to resume. Check the replay folders in Sources.txt.")
        digest = signature.hexdigest()
        start = int(cursor["index"]) if cursor and cursor.get("signature") == digest else 0
        for i in range(start, len(order)):
            _, rank, record = order[i]
            data = _read(*record)
            archive = record[0]
            if archive:
                current = os.fstat(archive.fp.fileno())
                if (current.st_size, current.st_mtime_ns) != fingerprints[archive]:
                    raise OSError("Replay archive changed during training")
            key = game_key(data) if data is not None else hashlib.sha256(f"{digest}:{i}".encode()).hexdigest()
            yield {"index": i + 1, "total": len(order), "signature": digest}, key, rank, data
