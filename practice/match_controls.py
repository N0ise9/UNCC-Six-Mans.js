"""Publish an inference-only learner and its fixed reference for local LAN play."""
from io import BytesIO
import json
import os
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from match_freedom import Direct, SHAPES
from policy import publish_checkpoint

MODES = ("learner", "protected", "standard")
FILE = "controls.npz"


def selection(folder):
    try:
        mode = json.loads((folder/"lan-teams.json").read_bytes()).get("controlMode")
    except (OSError, ValueError, AttributeError):
        mode = None
    return mode if mode in MODES else "learner"


def _validate(actor):
    if (tuple(w.shape for w in actor) != SHAPES or
            any(w.dtype != np.float32 or not np.isfinite(w).all() for w in actor)):
        raise ValueError("Invalid independent control weights")


def publish_controls(folder, report, reference, actor):
    from match_live import _validate as check_reference
    check_reference(reference)
    autonomous = isinstance(actor, Direct)
    arrays = actor.weights if autonomous else actor
    _validate(arrays)
    r, academy = report["freedom"], report["academy"]
    updates = r["autonomous"]["updates"] if autonomous else r["updates"]
    # Both policies have the same six shapes. Keep the original v1 file
    # for residual control. Only an explicit v2 tag can select absolute
    # controls, and an older reader will safely reject the new file.
    metadata = (report["generation"], r["foundationGeneration"], updates,
                academy["run"], academy["generation"])
    header = np.array((2, *metadata, 1) if autonomous else (1, *metadata), np.int64)
    # Do not mix two generations or copy optimizer states into LAN play.
    handle = tempfile.NamedTemporaryFile(dir=folder, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            np.savez(handle, *reference, *arrays, header=header)
            handle.flush()
            os.fsync(handle.fileno())
        publish_checkpoint(temp, folder/FILE)
    finally:
        temp.unlink(missing_ok=True)


def lineup(home, generation, standard, *, mode=None):
    from match_live import SHAPES as REFERENCE, _validate as check_reference
    folder = home/"match"
    default = generation, standard, None, "standard", 0, generation
    if mode is None:
        mode = selection(folder)
    if mode not in MODES:
        raise ValueError("Unknown match controller")
    if mode == "standard":
        return default
    try:
        from match_skills import Skills
        with np.load(BytesIO((folder/FILE).read_bytes()), allow_pickle=False) as saved:
            header = saved["header"]
            if header.dtype != np.int64:
                return default
            autonomous = header.shape == (7,) and header[0] == 2 and header[6] == 1
            residual = header.shape == (6,) and header[0] == 1
            if (not (autonomous or residual)
                    or header[1] != generation or not 0 <= header[2] <= generation
                    or not 0 <= header[3] <= generation-header[2]
                    or len(saved.files) != len(REFERENCE)+len(SHAPES)+1):
                return default
            foundation, updates = map(int, header[2:4])
            motors = Skills(home/"academy", export=folder/"skills").rows
            if header[4] != motors["run"][0] or header[5] != motors["generation"][-1]:
                return default
            arrays = tuple(saved[f"arr_{i}"] for i in range(len(saved.files)-1))
        reference, actor = arrays[:len(REFERENCE)], arrays[len(REFERENCE):]
        check_reference(reference)
        for w in arrays:
            w.flags.writeable = False
        if mode == "protected":
            return foundation, reference, None, mode, 0, foundation
        _validate(actor)
        return generation, reference, Direct(actor) if autonomous else actor, mode, updates, foundation
    except (OSError, ValueError, KeyError, TypeError, IndexError, BadZipFile, EOFError):
        # A missing or incomplete optional export mustn't strand the roster.
        return default
