"""Small local archive of verified RocketSim sequences, separate from optimizer state."""
from hashlib import sha256
from pathlib import Path
from stat import S_ISREG
from struct import Struct
from tempfile import NamedTemporaryFile

import numpy as np

from neural_drills import SPECIALISTS, neural_freestyle
from neural_features import INPUTS, VERSION, V5_WIDTH, WIDTH
from policy import publish_checkpoint


_HEADER = Struct("<8sHH")
_ENTRY = Struct("<BBH")
_SIGNATURE = _HEADER.pack(b"NORMSEQ1", VERSION, INPUTS)
_V5 = _HEADER.pack(b"NORMSEQ1", 5, 2 * V5_WIDTH)
_LIMIT = 3
_FRAMES = 90
_MAX_BYTES = len(_SIGNATURE) + 32 + (_ENTRY.size + 32 + _FRAMES * (INPUTS * 4 + 8)) * (
    _LIMIT * (len(SPECIALISTS) + len(neural_freestyle.STAGED)))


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


def load(path):
    # No executable serialization, compressed members or variable tensor
    # dimensions from a file. Entire archive is accepted or discarded.
    info = path.lstat()
    if not S_ISREG(info.st_mode) or not len(_SIGNATURE) + 32 <= info.st_size <= _MAX_BYTES:
        raise ValueError("Invalid sequence archive")
    with path.open("rb") as f:
        data = f.read(info.st_size + 1)
    end = len(data) - 32
    if (not data.startswith((_SIGNATURE, _V5)) or len(data) != info.st_size
            or sha256(memoryview(data)[:end]).digest() != data[end:]):
        raise ValueError("Incompatible or incomplete sequence archive")
    columns = 2 * V5_WIDTH if data.startswith(_V5) else INPUTS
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
        if name not in (SPECIALISTS, neural_freestyle.STAGED)[kind] or len(banks[kind].get(name, ())) >= _LIMIT:
            raise ValueError("Unknown or excess sequence")
        x = np.frombuffer(data, "<f4", ticks * columns, offset).reshape(ticks, columns)
        offset += x.nbytes
        if columns != INPUTS:
            # Old demonstrations lack long histories. Preserve both frames
            # and mark the new temporal features as unavailable.
            padded = np.zeros((ticks, 2, WIDTH), np.float32)
            padded[:, :, :V5_WIDTH] = x.reshape(ticks, 2, V5_WIDTH)
            x = padded.reshape(ticks, INPUTS)
        actions = np.frombuffer(data, "u1", ticks * 8, offset).reshape(ticks, 8)
        offset += actions.nbytes
        if (not np.isfinite(x).all() or np.abs(x).max() > 100 or
                (actions[:, :5] > 2).any() or (actions[:, 5:] > 1).any()):
            raise ValueError("Invalid sequence data")
        banks[kind].setdefault(name, []).append((x.copy(), actions.astype(np.int64)))
    return banks


def save(path, banks):
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    f = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(f.name)
    try:
        with f:
            def write(data):
                digest.update(data)
                f.write(data)

            write(_SIGNATURE)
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
