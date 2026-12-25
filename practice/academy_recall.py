"""Select the complete certified Academy policy for a previously mastered task."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from academy_model import Driver
from academy_suite import curriculum
from neural_features import OBJECTIVES


@dataclass(frozen=True)
class Certificate:
    path: Path
    run: int
    generation: int


def objective(row):
    """Use explicit Academy task flags only. Ordinary match frames have none."""
    matches = [key for key, (family, task) in OBJECTIVES.items() if row[family] and row[task]]
    if len(matches) != 1:
        return None
    key = matches[0]
    return "joint_pass" if key in ("receive_pass", "support_pass") else key


@lru_cache(maxsize=2)
@torch.inference_mode(False)
def _load(key, ref, modified):
    # Keep the cache outside Player, so checkpoint, deepcopy and worker jobs
    # contain no duplicate neural weights. Certificates are read-only.
    from academy_mechanics import DEVELOPMENT, EXAM, FORMAT, Player, _upgrade
    data = torch.load(ref.path, map_location="cpu", weights_only=True)
    report = data["report"]
    stage = report["curriculum"]
    skill = curriculum(key)
    if (data["format"] != FORMAT or data["key"] != key or data["run"] != ref.run
            or report["generation"] != ref.generation or report["skill"] != skill.name
            or report.get("developmentGeneration") != ref.generation
            or stage["level"] != len(skill.levels)
            or [r["level"] for r in stage["cleared"]] != list(range(1, len(skill.levels)+1))
            or not skill.can_advance(stage, report["current"], None, report["blind"],
                                     report["exams"], DEVELOPMENT, EXAM)):
        raise ValueError(f"Invalid Academy certificate for {key}")
    with torch.random.fork_rng(devices=[]):
        model = Player(Driver(precision=True))
        model.load_state_dict(_upgrade(data["model"]))
    return model.eval().requires_grad_(False)


def select(actor, key):
    ref = getattr(getattr(actor, "actor", actor), "certificates", {}).get(key)
    if ref is None:
        return actor
    return _load(key, ref, ref.path.stat().st_mtime_ns)


class MixedDecisions:
    """Keep one clock per task, preserving original arena and teammate indices."""
    def __init__(self, controller, actor, args, originals, alternate):
        self.groups = {}
        self.members = {}
        for i, (key, *_) in enumerate(args):
            members = self.members.setdefault(key, {})
            members[i] = len(members)
        for key, members in self.members.items():
            cases = [args[i] for i in members]
            previous = None if originals is None else [originals[i] for i in members]
            self.groups[key] = controller(select(actor, key), cases, previous, alternate=alternate)

    def __call__(self, states, indices, sizes):
        spans, offset = {}, 0
        for i, size in zip(indices, sizes, strict=True):
            spans[i] = range(offset, offset+size)
            offset += size
        out = np.empty((offset, 8), dtype=np.float32)
        for key, members in self.members.items():
            active = [i for i in indices if i in members]
            if active:
                rows = [r for i in active for r in spans[i]]
                out[rows] = self.groups[key](states[rows], [members[i] for i in active])
        return out
