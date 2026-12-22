"""Small local archive of verified RocketSim sequences, separate from optimizer state."""
from hashlib import sha256
from pathlib import Path
from stat import S_ISREG
from struct import Struct
from tempfile import NamedTemporaryFile

import numpy as np

from neural_drills import SPECIALISTS, neural_freestyle
from neural_features import INPUTS, V6_WIDTH, V7_WIDTH, VERSION, WIDTH
from policy import publish_checkpoint


_HEADER = Struct("<8sHH")
_ENTRY = Struct("<BBH")
# Revision 13 requires new physical evidence, which old sequences lack.
# Refill only these bounded teaching caches. The optimizer lives separately.
_SIGNATURE = _HEADER.pack(b"NORMSEQ2", VERSION, INPUTS)
_PAIRED = _HEADER.pack(b"NORMDUO2", VERSION, INPUTS)
_PLAYS = tuple(f"{size}-{kind}" for size in (2, 3)
               for kind in ("control", "short", "long", "back", "wall"))
_LIMIT = 3
_FRAMES = 90
_BANKS = (SPECIALISTS, neural_freestyle.STAGED)


def retain(bank, name, x, y):
    """Keep different sizes when possible, and refresh older examples."""
    paths = bank.setdefault(name, [])
    if any(np.array_equal(x, old) and np.array_equal(y, controls) for old, controls in paths):
        return False
    if len(paths) == _LIMIT:
        sizes = [states[0, 4] for states, _ in paths]
        # Keep the only example of any other mode. A size already seen can
        # still acquire several distinct examples while the others warm up.
        replace = next(i for i, size in enumerate(sizes) if size == x[0, 4] or sizes.count(size) > 1)
        paths.pop(replace)
    paths.append((x, y))
    return True


def retain_pair(banks, name, sender, receiver):
    """Rotate both paths together. Losing one side invalidates the example."""
    if name not in _PLAYS:
        raise ValueError("Unknown team play")
    paths = [bank.setdefault(name, []) for bank in banks]
    if any(all(np.array_equal(x, a) and np.array_equal(y, b)
               for (x, y), (a, b) in zip(pair, (sender, receiver)))
           for pair in zip(*paths, strict=True)):
        return False
    for bank, example in zip(paths, (sender, receiver), strict=True):
        if len(bank) == _LIMIT:
            bank.pop(0)
        bank.append(example)
    return True


def load(path, *, paired=False):
    # No executable serialization, compressed members or variable tensor
    # dimensions from a file. Entire archive is accepted or discarded.
    info = path.lstat()
    names = (_PLAYS, _PLAYS) if paired else _BANKS
    limit = len(_SIGNATURE) + 32 + (_ENTRY.size + 32 + _FRAMES * (INPUTS * 4 + 8)) * (
        _LIMIT * sum(map(len, names)))
    if not S_ISREG(info.st_mode) or not len(_SIGNATURE) + 32 <= info.st_size <= limit:
        raise ValueError("Invalid sequence archive")
    with path.open("rb") as f:
        data = f.read(info.st_size + 1)
    end = len(data) - 32
    signature = _PAIRED if paired else _SIGNATURE
    # Earlier verified plays have no route observations. Keep the physical
    # sequence and both temporal slices intact without guessing old routes.
    previous = _HEADER.pack(signature[:8], 6, 2*V6_WIDTH)
    routes = _HEADER.pack(signature[:8], 7, 2*V7_WIDTH)
    if (not data.startswith((signature, previous, routes)) or len(data) != info.st_size
            or sha256(memoryview(data)[:end]).digest() != data[end:]):
        raise ValueError("Incompatible or incomplete sequence archive")
    columns = 2*V6_WIDTH if data.startswith(previous) else 2*V7_WIDTH if data.startswith(routes) else INPUTS
    banks = ({}, {})
    offset = len(_SIGNATURE)
    while offset < end:
        if offset + _ENTRY.size > end:
            raise ValueError("Truncated sequence")
        kind, n, ticks = _ENTRY.unpack_from(data, offset)
        offset += _ENTRY.size
        if (kind > 1 or not 1 <= n <= 32 or not 1 <= ticks <= _FRAMES
                or offset + n + ticks * (columns * 4 + 8) > end):
            raise ValueError("Invalid sequence dimensions")
        name = data[offset:offset+n].decode("ascii")
        offset += n
        if name not in names[kind] or len(banks[kind].get(name, ())) >= _LIMIT:
            raise ValueError("Unknown or excess sequence")
        x = np.frombuffer(data, "<f4", ticks * columns, offset).reshape(ticks, columns)
        offset += x.nbytes
        actions = np.frombuffer(data, "u1", ticks * 8, offset).reshape(ticks, 8)
        offset += actions.nbytes
        if (not np.isfinite(x).all() or np.abs(x).max() > 100 or
                (actions[:, :5] > 2).any() or (actions[:, 5:] > 1).any()):
            raise ValueError("Invalid sequence data")
        if paired and not np.all(x[:, 4] == (int(name[0]) - 1) / 2):
            raise ValueError("Inconsistent team size")
        if columns != INPUTS:
            expanded = np.zeros((ticks, 2, WIDTH), np.float32)
            expanded[:, :, :columns//2] = x.reshape(ticks, 2, columns//2)
            x = expanded.reshape(ticks, INPUTS)
        else:
            x = x.copy()
        banks[kind].setdefault(name, []).append((x, actions.astype(np.int64)))
    if paired and any(len(banks[0].get(k, ())) != len(banks[1].get(k, ())) for k in _PLAYS):
        raise ValueError("Missing teammate path")
    return banks


def save(path, banks, *, paired=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    f = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(f.name)
    try:
        with f:
            def write(data):
                digest.update(data)
                f.write(data)

            write(_PAIRED if paired else _SIGNATURE)
            for kind, bank in enumerate(banks):
                for name, paths in bank.items():
                    for x, actions in paths:
                        write(_ENTRY.pack(kind, len(name), len(x)))
                        write(name.encode("ascii"))
                        write(x.astype("<f4", copy=False).tobytes())
                        write(actions.astype("u1").tobytes())
            f.write(digest.digest())
        publish_checkpoint(temp, path)
    finally:
        temp.unlink(missing_ok=True)
