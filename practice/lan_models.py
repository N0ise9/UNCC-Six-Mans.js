"""Saved LAN generations. Only the dashboard catalog needs the training runtime."""
import json
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

from neural_features import VERSION
from neural_live import MODE_FILES, SHAPES, controller_files, load_approved
from policy import HOME, publish_checkpoint


MILESTONES = 96
CACHE = 64
NAME = re.compile(r"([1-9][0-9]{0,15})(?:-([123]))?\.npz")


def _valid(generation):
    return type(generation) is int and 0 < generation < 2**53


def _path(root, bank, generation, size):
    suffix = f"-{size}" if size else ""
    return root / "lan" / bank / f"{generation}{suffix}.npz"


def save_export(destination, generation, weights, size=None):
    """Validate the complete, non-pickled file before making it visible to a car."""
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        with temp.open("wb") as f:
            np.savez(f, version=np.int64(VERSION), generation=np.int64(generation),
                     **({"size": np.int64(size)} if size is not None else {}), **weights)
        load_approved(temp, size)
        publish_checkpoint(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def _read(path, size, expected=None):
    try:
        generation, weights = load_approved(path, size)
        if expected is None or generation == expected:
            return generation, weights
    except Exception:
        # A corrupt or rotated file must never select a different generation.
        pass
    return None


def load_pinned(root, generation, size):
    """Runtime path. No Torch, training checkpoint access, or substitute generation."""
    if not _valid(generation) or type(size) is not int or size not in MODE_FILES:
        raise ValueError("Invalid LAN generation or team size")
    for mode in (size, None):
        result = _read(_path(root, "pins", generation, mode), mode, generation)
        if result is None:
            continue
        if not (root / "exhibition.disabled").exists():
            return result
        # An exhibition opt-out also applies to lineups saved earlier.
        for path, preview in controller_files(root, (size, size)):
            if not preview:
                approved = _read(path, None, generation)
                if approved is not None:
                    return approved
        break
    raise ValueError("This generation is unavailable for the selected mode")


def ready(root, generation, size):
    try:
        load_pinned(root, generation, size)
        return True
    except ValueError:
        return False


def _files(root, bank):
    for path in (root / "lan" / bank).glob("*.npz"):
        match = NAME.fullmatch(path.name)
        if match and _valid(int(match[1])):
            yield path, int(match[1]), int(match[2]) if match[2] else None


def retain(root, generation, state):
    """Bounded long history, separate from training opponents and explicit pins."""
    if not _valid(generation):
        raise ValueError("Invalid LAN generation")
    path = _path(root, "history", generation, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _read(path, None, generation) is None:
        save_export(path, generation, {k: t.detach().cpu().numpy() for k, t in state.items()})
    history = sorted(_files(root, "history"), key=lambda f: f[1], reverse=True)
    for old, _, _ in history[MILESTONES:]:
        old.unlink(missing_ok=True)


def recent_milestones(root, generation, since, count=5):
    """Use only consecutive, unpinned, all-mode exports from the same revision."""
    latest = generation - generation % 2500
    for offset in range(count):
        expected = latest - 2500 * offset
        if expected < max(1, since):
            break
        record = _read(_path(root, "history", expected, None), None, expected)
        if record is None:
            break
        yield record


def _checkpoints(root):
    # These paths are never supplied by the dashboard. Read training files
    # with the same weights-only loader and legacy projection upgrades as PPO.
    import torch
    from neural_model import load_tensors
    torch.set_num_threads(1)
    files = [(root / name, label) for name, label in (
        ("candidate.pt", "Candidate"), ("testing.pt", "Under review"),
        ("training.pt", "Training"), ("champion.pt", "Champion"))]
    for bank, label in (("opponents", "Recent"), ("league", "League"), ("champions", "Champion")):
        files.extend((p, label) for p in (root / bank).glob("*.pt") if p.stem.isdecimal())
    files.extend((p, "Checkpoint") for p in root.glob("pre-*.pt"))
    expected = {k: s for k, s in SHAPES.items() if s}
    for path, label in files:
        try:
            record = load_tensors(path)
            generation, state = record["generation"], record.get("playing", record["agent"])
            if (not _valid(generation) or state.keys() != expected.keys()
                    or any(t.dtype != torch.float32 or t.shape != expected[k] for k, t in state.items())):
                continue
            sizes = (None,)
            if path.parent.name == "champions":
                # A partial champion retains its original mode restrictions.
                receipt = json.loads(path.with_suffix(".json").read_bytes())
                if receipt["generation"] != generation or path.stem != str(generation):
                    continue
                if receipt.get("passed") is not True:
                    sizes = tuple(n for n in receipt["approvedModes"] if type(n) is int and n in MODE_FILES)
            weights = {k: t.detach().numpy() for k, t in state.items()}
        except Exception:
            # A checkpoint may be unavailable or may predate compatible formats.
            continue
        for size in sizes:
            yield generation, size, label, weights


def _exports(root):
    if (root / "exhibition.disabled").exists():
        for size in MODE_FILES:
            for path, preview in controller_files(root, (size, size)):
                result = _read(path, None) if not preview else None
                if result:
                    yield result[0], size, f"Approved {size}v{size}", result[1]
        return
    for bank, label in (("pins", "Pinned"), ("history", "Milestone")):
        for path, gen, size in _files(root, bank):
            result = _read(path, size, gen)
            if result:
                yield gen, size, label, result[1]
    for name, size, label in (
            *((name, n, f"Approved {n}v{n}") for n, name in MODE_FILES.items()),
            ("approved.npz", None, "Approved"), ("exhibition.npz", None, "Exhibition")):
        for version in (*range(VERSION, 0, -1), None):
            path = root / name
            if version:
                path = path.with_suffix(f".v{version}.npz")
            result = _read(path, size)
            if result:
                yield result[0], size, label, result[1]
    yield from _checkpoints(root)


def _rows(entries):
    rows = {}
    for (generation, mode), labels in entries.items():
        row = rows.setdefault(generation, dict(generation=generation, sizes=[], sources=[]))
        row["sizes"] = sorted(set(row["sizes"]).union((mode,) if mode else MODE_FILES))
        row["sources"] = sorted(set(row["sources"]).union(labels))
    return [rows[n] for n in sorted(rows, reverse=True)]


def catalog(root):
    """Keep listed snapshots selectable even as the trainer overwrites its slots."""
    entries, keep = {}, set()
    for generation, size, label, weights in _exports(root):
        key = generation, size
        if key not in entries and label not in ("Pinned", "Milestone"):
            path = _path(root, "cache", generation, size)
            keep.add(path)
            if not _read(path, size, generation):
                path.parent.mkdir(parents=True, exist_ok=True)
                save_export(path, generation, weights, size)
        entries.setdefault(key, set()).add(label)
    old = [path for path, _, _ in _files(root, "cache") if path not in keep]
    old.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for path in old[max(0, CACHE - len(keep)):]:
        path.unlink(missing_ok=True)
    return _rows(entries)


def pin(root, *generations):
    """Validate both selections before publishing. Pins survive cache rotation."""
    if not 1 <= len(generations) <= 2 or not all(map(_valid, generations)):
        raise ValueError("Select one or two saved generations")
    selected = {}
    for gen in set(generations):
        for mode in (None, *MODE_FILES):
            for bank in ("pins", "history", "cache"):
                result = _read(_path(root, bank, gen, mode), mode, gen)
                if result:
                    selected[gen, mode] = bank, result[1]
                    break
    if (root / "exhibition.disabled").exists():
        allowed = {(g, n) for g, n, _, _ in _exports(root)}
        selected = {key: value for key, value in selected.items() if key in allowed}
    if set(generations) != {gen for gen, _ in selected}:
        raise ValueError("Generation unavailable. Refresh saved generations and select again.")
    for (gen, mode), (bank, weights) in selected.items():
        if bank != "pins":
            path = _path(root, "pins", gen, mode)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_export(path, gen, weights, mode)
    return _rows({key: {"Pinned"} for key in selected})


if __name__ == "__main__":
    folder = HOME / "neural"
    args = sys.argv[1:]
    try:
        if args == ["list"]:
            rows = catalog(folder)
        elif args[:1] == ["pin"] and all(re.fullmatch(r"[1-9][0-9]{0,15}", g) for g in args[1:]):
            rows = pin(folder, *map(int, args[1:]))
        else:
            raise ValueError("Expected list or pin followed by generation numbers")
        print(json.dumps(rows, separators=(",", ":")))
    except ValueError as error:
        sys.exit(str(error))
    except OSError:
        sys.exit("Could not access saved LAN generations")
