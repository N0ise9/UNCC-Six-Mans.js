"""Portable CPU inference export of the latest frozen league champion.

The LAN environment has NumPy and never imports Torch or deserializes a
training checkpoint. Pair the small inference file with the exact champion
publication so a partial update cannot quietly select the previous winner.
"""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np

from match_controls import MOVE_ARRAYS, _moves, _validate
from match_freedom import Direct, SHAPES
from match_policy import N
from policy import publish_checkpoint


FILE = "champion.npz"
LAYERS = ("0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias")


def _array(t):
    # The publisher receives CPU tensors. Never allow an implicit dtype cast.
    return t.copy() if isinstance(t, np.ndarray) else t.detach().cpu().numpy().copy()


def _actor(arrays, precision=False, direct_spawns=0):
    weights = tuple(arrays[:len(SHAPES)])
    _validate(weights)
    if len(arrays) != len(SHAPES) + MOVE_ARRAYS:
        raise ValueError("Incomplete league movement library")
    moves = _moves(arrays[len(SHAPES):])
    if type(direct_spawns) is not int or (direct_spawns and not precision):
        raise ValueError("Invalid champion kickoff selection")
    if direct_spawns:
        moves = replace(moves, direct_spawns=direct_spawns)
    for w in weights:
        w.flags.writeable = False
    return Direct(weights, moves, precision=precision)


def publish(folder, snapshot, generation, academy):
    """Call after committing champion.pt, never from the learner's save path."""
    update = snapshot.get("leagueUpdate", snapshot.get("update"))
    metadata = (generation, update, academy["run"], academy["generation"], academy["count"])
    if (any(type(n) is not int or not 0 <= n < 2**63 for n in metadata) or generation+update >= 2**63
            or academy["count"] != N or set(snapshot["model"]) != set(LAYERS)
            or snapshot.get("generation", generation) != generation or snapshot.get("academy", academy) != academy):
        raise ValueError("Invalid league champion metadata")
    arrays = [_array(snapshot["model"][k]) for k in LAYERS] + [_array(v) for v in snapshot["moves"]]
    fast = snapshot.get("precision", False)
    if type(fast) is not bool:
        raise ValueError("Invalid champion control cadence")
    mask = snapshot.get("directSpawns", 0)
    _actor(arrays, fast, mask)
    # v3 extends the precision header only when a learned kickoff is selected.
    header = np.asarray((3, *metadata, mask) if mask else (2 if fast else 1, *metadata), np.int64)
    digest = np.frombuffer(sha256((folder/"champion.pt").read_bytes()).digest(), np.uint8)
    handle = tempfile.NamedTemporaryFile(dir=folder, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            np.savez(handle, *arrays, header=header, digest=digest)
            handle.flush()
            os.fsync(handle.fileno())
        publish_checkpoint(temporary, folder/FILE)
    finally:
        temporary.unlink(missing_ok=True)


def load(home, generation):
    from match_skills import Skills
    folder = home/"competitive/league"
    # Close Windows handles before decoding, leaving the trainer free to
    # replace files. A mismatched pair is unavailable until both are ready.
    try:
        with np.load(BytesIO((folder/FILE).read_bytes()), allow_pickle=False) as archive:
            header, digest = archive["header"], archive["digest"]
            if (header.dtype != np.int64
                    or not ((header.shape == (6,) and header[0] in (1, 2))
                            or (header.shape == (7,) and header[0] == 3 and header[6] > 0))
                    or (header < 0).any() or header[5] != N or header[1] > generation
                    or int(header[1])+int(header[2]) >= 2**63 or digest.dtype != np.uint8
                    or digest.shape != (32,) or len(archive.files) != len(SHAPES)+MOVE_ARRAYS+2):
                raise ValueError("Invalid league champion export")
            arrays = [archive[f"arr_{i}"] for i in range(len(SHAPES)+MOVE_ARRAYS)]
        if digest.tobytes() != sha256((folder/"champion.pt").read_bytes()).digest():
            raise ValueError("Champion and LAN export do not match")
        motors = Skills(home/"academy", export=home/"match/skills").rows
        if header[3] != motors["run"][0] or header[4] != motors["generation"][-1]:
            raise ValueError("League champion and Academy do not match")
        mask = int(header[6]) if header[0] == 3 else 0
        return int(header[1]), int(header[2]), _actor(arrays, precision=bool(header[0] >= 2), direct_spawns=mask)
    except (OSError, KeyError, IndexError, TypeError, AttributeError, BadZipFile, EOFError, OverflowError) as exc:
        raise ValueError("League champion unavailable") from exc


def available(home):
    from match_live import load as standard
    try:
        return load(home, standard(home)[0])[:2]
    except (ValueError, OSError, KeyError, TypeError, IndexError, BadZipFile, EOFError):
        return None
