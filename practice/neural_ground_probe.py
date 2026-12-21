"""Measure uncued shot placement on fixed starts without correcting the driver."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

import torch

from neural_ground_lessons import _Start, _shoot
from neural_live import driver_path, load_approved
from neural_rollouts import rollout_actor
from policy import HOME
from simulation import Simulation


def starts(size, count):
    """Alternate colors, seats and loose-ball attacks independently of the policy."""
    rng = Random(f"independent shots-v1/{size}")
    for i in range(count):
        yield _Start(size, (1 << 98) | rng.getrandbits(62), i % (2*size),
                     i % 2 == (i // (2*size)) % 2, rng.uniform(.2, 1.),
                     rng.choice(("aggressive", "defensive", "control")),
                     rng.choice((5, 13, 60, 190, 300)))


@torch.inference_mode()
def benchmark(weights, cases=96):
    if type(cases) is not int or cases < 1:
        raise ValueError("Choose at least one start per team size")
    with torch.random.fork_rng(devices=[]):
        actor = rollout_actor()
        actor.load_state_dict({k: torch.as_tensor(t) for k, t in weights.items()})
    rows = []
    for size in (1, 2, 3):
        sim = Simulation(0, size, reference=True)
        results = Counter(_shoot(sim, case, actor, lambda: None)[0] for case in starts(size, cases))
        rows.append(dict(size=size, cases=cases, onTarget=results["shot"],
                         wide=results["wide"], other=results["other"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=driver_path(HOME/"neural"/"exhibition.npz"))
    parser.add_argument("--cases", type=int, default=96)
    args = parser.parse_args()
    torch.set_num_threads(1)
    generation, weights = load_approved(args.export)
    print(json.dumps(dict(generation=generation, rows=benchmark(weights, args.cases))))
