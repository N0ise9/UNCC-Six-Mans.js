"""Read-only paired pro replay transfer panel. Does not promote a controller."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

import torch

from arena import Controls
from neural_data import _scenes, _snapshot
from neural_model import load_tensors
from neural_play import Arena, frozen_teacher, ScriptedTeam
from neural_pro_replay import extract, KINDS, SOURCES
from neural_rollouts import arrays
from neural_watch import Driver


def run(weights, cases, mode, seed, style, idle):
    env = Arena(mode, Random(seed), lane="situations")
    env.reset(frozen_teacher() | {"league": []}, (), (), {}, pro_case=cases)
    env.rivals = ScriptedTeam(style)
    seats = [Driver(weights) for _ in range(mode)]
    while True:
        actions = [Controls() if idle and s.slot == cases.slot else seat.step(s.frame)
                   for seat, s in zip(seats, env.learners, strict=True)]
        _, done, _ = env.act_team(actions)
        if done:
            return int(env.pro.stage), int(env.succeeded)


def measure(weights, by_mode):
    rows = []
    for mode, cases in by_mode.items():
        for source in SOURCES:
            for kind in KINDS:
                starts = [c for c in cases if c.kind == kind and c.scene["source"] == source]
                for style in ("aggressive", "defensive"):
                    totals = Counter()
                    for i, case in enumerate(starts):
                        for label, idle in (("policy", False), ("idleActor", True)):
                            stage, success = run(weights, case, mode, i, style, idle)
                            totals[label+"Stage"] += stage
                            totals[label+"Completed"] += success
                    rows.append(dict(mode=mode, source=source, kind=kind, rival=style, starts=len(starts), **totals))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips", required=True, type=Path,
                   help="One frozen copy of the split replay-clips snapshot for all checkpoints")
    p.add_argument("--checkpoint", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    snapshot = _snapshot(args.clips)
    if snapshot is None:
        p.error("Cannot read a valid replay snapshot")
    weights = load_tensors(args.checkpoint)
    by_mode = extract(snapshot[1]["check"], _scenes)
    print(json.dumps(dict(generation=weights["generation"], rows=measure(arrays(weights["agent"]), by_mode))))


if __name__ == "__main__":
    main()
