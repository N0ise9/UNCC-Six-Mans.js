"""Identify the code loaded at startup and the replay model accepted in play."""
import json
import os
from hashlib import sha256
from pathlib import Path
from time import time_ns


def components(root: Path):
    try:
        groups = json.loads((root / "components.json").read_bytes())
        if not isinstance(groups, dict) or not groups:
            return None
        hashes = {}
        for group, files in groups.items():
            if not isinstance(files, list) or not files:
                return None
            lines = []
            for name in files:
                if not isinstance(name, str) or not name.endswith(".py") or not name[:-3].isidentifier():
                    return None
                lines.append(name + ":" + sha256((root / name).read_bytes()).hexdigest())
            hashes[group] = sha256("\n".join(lines).encode("utf-8")).hexdigest()
        return hashes
    except (OSError, ValueError, RecursionError):
        # Never claim that an incomplete set of files is the running version.
        return None


# Reading source again later could credit this process with the next build.
STARTED = time_ns() // 1_000_000
COMPONENTS = components(Path(__file__).parent)


def receipt(replays):
    if COMPONENTS is not None:
        return {"version": 1, "pid": os.getpid(), "started": STARTED,
                "components": COMPONENTS, "replays": replays}
