"""Publish an inference-only learner and its fixed reference for local LAN play."""
from io import BytesIO
import json
import os
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from match_freedom import Direct, SHAPES
from match_moves import Moves, SHAPES as MOVE_SHAPES
from policy import publish_checkpoint

LEAGUE_MODES = ("champion", "league")
MODES = (*LEAGUE_MODES, "learner", "protected", "standard")
FILE = "controls.npz"
FROZEN = b"norm-lan-generation="
MOVE_ARRAYS = 3+len(MOVE_SHAPES)  # launches, matching states, commands and selector


def selection(folder):
    try:
        mode = json.loads((folder/"lan-teams.json").read_bytes()).get("controlMode")
    except (OSError, ValueError, AttributeError):
        mode = None
    if mode in MODES:
        return mode
    return "champion" if (folder.parent/"competitive/league/champion.npz").is_file() else "learner"


def _validate(actor):
    if (tuple(w.shape for w in actor) != SHAPES or
            any(w.dtype != np.float32 or not np.isfinite(w).all() for w in actor)):
        raise ValueError("Invalid independent control weights")


def _moves(arrays):
    launches, starts, actions, *network = arrays
    return Moves(launches, starts, actions, tuple(network))


def publish_controls(folder, report, reference, actor):
    from match_live import _validate as check_reference
    check_reference(reference)
    autonomous = isinstance(actor, Direct)
    arrays = actor.weights if autonomous else actor
    _validate(arrays)
    r, academy = report["freedom"], report["academy"]
    updates = r["autonomous"]["updates"] if autonomous else r["updates"]
    # The base actors use identical shapes. Only explicit v2/v3 tags can
    # select absolute controls. Older readers safely reject the entire v3
    # bundle instead of loading a driver without its learned selector.
    metadata = (report["generation"], r["foundationGeneration"], updates,
                academy["run"], academy["generation"])
    if autonomous and actor.moves is not None:
        if not isinstance(actor.moves, Moves):
            raise ValueError("Invalid movement library")
        moves = _moves(actor.moves.arrays())
        arrays = (*arrays, *moves.arrays())
        header = np.array((3, *metadata, 1, len(moves.starts)), np.int64)
    else:
        header = np.array((2, *metadata, 1) if autonomous else (1, *metadata), np.int64)
    # Keep v1-v3 arrays readable by a LAN process already playing. The
    # archive comment binds the actual driver generation to this same
    # atomic publication. Older readers identify it by publication time.
    promotion = r.get("autonomous", {}).get("promotion")
    if promotion:
        snapshot = promotion["generation"]
        if (not r["foundationGeneration"] <= snapshot <= report["generation"]
                or autonomous != r["autonomous"]["selected"]
                or not 0 <= promotion["updates"] <= snapshot-r["foundationGeneration"]):
            raise ValueError("Invalid frozen learner metadata")
        header[3] = promotion["updates"]
    # Do not mix two generations or copy optimizer states into LAN play.
    handle = tempfile.NamedTemporaryFile(dir=folder, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            np.savez(handle, *reference, *arrays, header=header)
            if promotion:
                with ZipFile(handle, "a") as bundle:
                    bundle.comment = FROZEN+str(snapshot).encode("ascii")
            handle.flush()
            os.fsync(handle.fileno())
        publish_checkpoint(temp, folder/FILE)
    finally:
        temp.unlink(missing_ok=True)


def lineup(home, generation, standard, *, mode=None, publication=None):
    from match_live import SHAPES as REFERENCE, _validate as check_reference
    folder = home/"match"
    default = generation, standard, None, "standard", 0, generation
    if mode is None:
        mode = selection(folder)
    if mode not in MODES:
        raise ValueError("Unknown match controller")
    if mode == "standard":
        return default
    if mode in LEAGUE_MODES:
        # An explicit league choice must never fall back to a legacy actor.
        from league_live import load
        base, update, actor = load(home, generation, learner=mode == "league")
        if publication is not None:
            publication.update(generation=generation, driver=base+update)
        return base+update, standard, actor, mode, update, base
    try:
        from match_skills import Skills
        with np.load(BytesIO((folder/FILE).read_bytes()), allow_pickle=False) as saved:
            header = saved["header"]
            if header.dtype != np.int64:
                return default
            driver_generation = generation
            if saved.zip.comment:
                raw = saved.zip.comment.removeprefix(FROZEN)
                if not saved.zip.comment.startswith(FROZEN) or not raw.isdigit():
                    return default
                driver_generation = int(raw)
            guided = header.shape == (8,) and header[0] == 3 and header[6] == 1
            autonomous = guided or (header.shape == (7,) and header[0] == 2 and header[6] == 1)
            residual = header.shape == (6,) and header[0] == 1
            end = len(REFERENCE)+len(SHAPES)
            if (not (autonomous or residual)
                    or header[1] != generation or not 0 <= header[2] <= driver_generation <= generation
                    or not 0 <= header[3] <= driver_generation-header[2]
                    or len(saved.files) != end+1+(MOVE_ARRAYS if guided else 0)):
                return default
            foundation, updates = map(int, header[2:4])
            motors = Skills(home/"academy", export=folder/"skills").rows
            if header[4] != motors["run"][0] or header[5] != motors["generation"][-1]:
                return default
            arrays = tuple(saved[f"arr_{i}"] for i in range(len(saved.files)-1))
        reference, actor = arrays[:len(REFERENCE)], arrays[len(REFERENCE):end]
        check_reference(reference)
        for w in arrays:
            w.flags.writeable = False
        if mode == "protected":
            return foundation, reference, None, mode, 0, foundation
        _validate(actor)
        moves = _moves(arrays[end:]) if guided else None
        if moves is not None and len(moves.starts) != header[7]:
            return default
        if publication is not None:
            publication.update(generation=generation, driver=driver_generation)
        return driver_generation, reference, Direct(actor, moves) if autonomous else actor, mode, updates, foundation
    except (OSError, ValueError, KeyError, TypeError, IndexError, BadZipFile, EOFError):
        # A missing or incomplete optional export mustn't strand the roster.
        return default
