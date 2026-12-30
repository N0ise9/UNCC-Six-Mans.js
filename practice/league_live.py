"""Portable CPU inference export of the latest frozen league champion.

The LAN environment has NumPy and never imports Torch or deserializes a
training checkpoint. Pair the inference file with the exact champion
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
DESIGN_FILE = "design-champion.npz"
LARGE_FILE = "large-champion.npz"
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


def _design(packet):
    """Validate a CPU training export or an unpickled numeric LAN packet."""
    if not isinstance(packet, dict) or not isinstance(packet.get("weights"), dict):
        raise ValueError("Incomplete design packet")
    if packet.get("name") == "large":
        from league_large_cpu import Policy
    else:
        from league_design_cpu import Policy
    try:
        return Policy(dict(version=packet.get("version"), name=packet.get("name"),
                           weights={k: _array(a) for k, a in packet["weights"].items()}))
    except (TypeError, AttributeError) as exc:
        raise ValueError("Invalid design weights") from exc


def publish(folder, snapshot, generation, academy):
    """Call after committing champion.pt, never from the learner's save path."""
    if "design" in snapshot:
        raise ValueError("Design champions require a separate publication")
    _publish(folder, snapshot, generation, academy, None)


def publish_design(folder, snapshot, generation, academy):
    """Publish only a confirmed winner, preserving the legacy champion pair."""
    if snapshot.get("precision") is not True:
        raise ValueError("A design champion requires midpoint controls")
    _publish(folder, snapshot, generation, academy, _design(snapshot.get("design")))


def _verify_archive(data, snapshot):
    """Publisher only. A reused archive ID cannot bless different weights."""
    import torch
    saved = torch.load(BytesIO(data), map_location="cpu", weights_only=True)

    def same(left, right):
        if isinstance(left, dict):
            return (isinstance(right, dict) and left.keys() == right.keys()
                    and all(same(v, right[k]) for k, v in left.items()))
        if isinstance(left, (list, tuple)):
            return (isinstance(right, (tuple, list)) and len(left) == len(right)
                    and all(same(a, b) for a, b in zip(left, right)))
        if isinstance(left, torch.Tensor):
            return (isinstance(right, torch.Tensor) and left.dtype == right.dtype
                    and torch.equal(left, right.detach().cpu()))
        return type(left) is type(right) and left == right

    if not same(saved, snapshot):
        raise ValueError("Large champion does not match the archived approval")


def _digest(folder, large, update, snapshot=None):
    # The large driver has its own immutable archive. Bind the packet to both
    # the source league and the tested driver without unpickling on LAN.
    digest = sha256((folder/"champion.pt").read_bytes())
    if large:
        data = (folder/"champions"/f"large-{update}.pt").read_bytes()
        if snapshot is not None:
            _verify_archive(data, snapshot)
        digest.update(sha256(data).digest())
    return digest.digest()


def _publish(folder, snapshot, generation, academy, design):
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
    extra = {}
    large = design is not None and design.name == "large"
    if design is not None:
        header = np.asarray((5 if large else 4, *metadata, mask), np.int64)
        extra = {"design."+key: value for key, value in design.w.items()}
        extra["architecture"] = np.asarray(design.name)
    digest = np.frombuffer(_digest(folder, large, update, snapshot), np.uint8)
    name = LARGE_FILE if large else DESIGN_FILE if design is not None else FILE
    handle = tempfile.NamedTemporaryFile(dir=folder, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            np.savez(handle, *arrays, header=header, digest=digest, **extra)
            handle.flush()
            os.fsync(handle.fileno())
        publish_checkpoint(temporary, folder/name)
    finally:
        temporary.unlink(missing_ok=True)


def load(home, generation):
    from match_skills import Skills
    folder = home/"competitive/league"
    large = (folder/"large.enabled").is_file() and (folder/LARGE_FILE).is_file()
    design = large or ((folder/"design.enabled").is_file() and (folder/DESIGN_FILE).is_file())
    path = folder/(LARGE_FILE if large else DESIGN_FILE if design else FILE)
    # Close Windows handles before decoding, leaving the trainer free to
    # replace files. A mismatched pair is unavailable until both are ready.
    try:
        with np.load(BytesIO(path.read_bytes()), allow_pickle=False) as archive:
            header, digest = archive["header"], archive["digest"]
            valid_header = ((header.shape == (7,) and header[0] == (5 if large else 4)) if design else
                            (header.shape == (6,) and header[0] in (1, 2)) or
                            (header.shape == (7,) and header[0] == 3 and header[6] > 0))
            extra, policy = 0, None
            if design:
                weights = {k.removeprefix("design."): archive[k] for k in archive.files
                           if k.startswith("design.")}
                name = archive["architecture"].item()
                if (name == "large") != large:
                    raise ValueError("Architecture does not match the selected champion family")
                version = (3 if large and "memory_pool.weight" in weights else
                           2 if large and "plan.weight" in weights else 1)
                policy = _design(dict(name=name, version=version, weights=weights))
                extra = 1+len(weights)
            if (header.dtype != np.int64 or not valid_header
                    or (header < 0).any() or header[5] != N or header[1] > generation
                    or int(header[1])+int(header[2]) >= 2**63 or digest.dtype != np.uint8
                    or digest.shape != (32,) or len(archive.files) != len(SHAPES)+MOVE_ARRAYS+2+extra):
                raise ValueError("Invalid league champion export")
            arrays = [archive[f"arr_{i}"] for i in range(len(SHAPES)+MOVE_ARRAYS)]
        if digest.tobytes() != _digest(folder, large, int(header[2])):
            raise ValueError("Champion and LAN export do not match")
        motors = Skills(home/"academy", export=home/"match/skills").rows
        if header[3] != motors["run"][0] or header[4] != motors["generation"][-1]:
            raise ValueError("League champion and Academy do not match")
        mask = int(header[6]) if header[0] >= 3 else 0
        actor = _actor(arrays, precision=bool(header[0] >= 2), direct_spawns=mask)
        if design:
            actor = replace(actor, design=policy)
        return int(header[1]), int(header[2]), actor
    except (OSError, KeyError, IndexError, TypeError, AttributeError, BadZipFile, EOFError, OverflowError) as exc:
        raise ValueError("League champion unavailable") from exc


def available(home):
    from match_live import load as standard
    try:
        return load(home, standard(home)[0])[:2]
    except (ValueError, OSError, KeyError, TypeError, IndexError, BadZipFile, EOFError):
        return None
