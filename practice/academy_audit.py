"""Run independent instructor probes. No trainer, held-out seeds or checkpoints."""
import argparse
import json
from pathlib import Path

from academy_mechanics import Instruction, cases, measures
from academy_suite import ORDER, curriculum
from academy_workers import SimulationPool


def starts(key, level, seed, count):
    # Separate from practice, development, retention and graduation domains.
    if count < 9 or count % 9 or seed < 0:
        raise ValueError("Use complete sets of nine starts and a nonnegative seed")
    domain = (1 << 224) + (seed << 16) + (ORDER.index(key) << 8) + level
    return cases(key, domain, count, level, None)


def probe(key, level, seed, count, candidates=3, refine=False):
    skill = curriculum(key)
    spec = skill.levels[level-1]
    state = dict(level=level, practiceRadius=spec.radius)
    rows = []
    guide = Instruction(level, spec.radius, candidates, refine)
    for _, args in starts(key, level, seed, count):
        trial = guide.demonstrate(args)
        del trial["states"], trial["actions"]
        trial["corrected"] = trial.pop("hint", None) is not None
        rows.append(trial)
    result, _ = measures(skill, state, rows)
    return dict(skill=key, level=level, progress=sum(t["progress"] > 0 for t in rows),
                candidates=candidates, proposals=sum(t["proposals"] for t in rows),
                refine=refine, corrections=sum(t["corrected"] for t in rows),
                preserved=sum(bool(t.get("preserved")) for t in rows),
                meetsTarget=skill.passes(result, count, spec, skill.deadline), **result)


def audit(keys, levels, seed, count, candidates, refine=False):
    pool = SimulationPool()
    try:
        for level in levels:
            for i in range(0, len(keys), pool.workers):
                jobs = [(key, level, seed, count, candidates, refine) for key in keys[i:i+pool.workers]]
                yield from pool.wave(probe, jobs)
    finally:
        pool.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills", nargs="+", choices=ORDER[1:], default=ORDER[2:])
    parser.add_argument("--levels", nargs="+", type=int, choices=range(1, 8), default=range(1, 8))
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--count", type=int, default=9)
    parser.add_argument("--candidates", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--refine", action="store_true", help="Include scarce-example control edits")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8") as out:
        for row in audit(args.skills, args.levels, args.seed, args.count, args.candidates, args.refine):
            print(json.dumps(dict(seed=args.seed, **row)), file=out, flush=True)
            print(row["skill"], row["level"], row["passed"], "/", row["total"], flush=True)


if __name__ == "__main__":
    main()
