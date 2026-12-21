"""Measure closed-loop takeoff and first contact on winnable airborne races."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

import torch

from neural_air_execution import play as _play
from neural_air_lessons import HEIGHTS, _trial
from neural_live import driver_path, load_approved
from neural_match_probe import _factory
from policy import HOME
from simulation import Simulation


def _cases(sim, size, seed, count, *, height=0):
    """Fix the verified set independently of the model, balancing teams and seats."""
    rng = Random(f"high-air-v1/{seed}/{size}/{height}" if height else f"air-probe-v1/{seed}/{size}")
    accepted = 0
    # A safe climb near the ceiling is rare in traffic. Allow extra retries
    # even for a single case, but never return a partial denominator.
    budget = max(960, count * 320) if height else count * 80
    for _ in range(budget):
        slot = accepted % (size * 2)
        # Separate from training, approval and each other.
        key = (1 << (100 if height else 96)) | rng.getrandbits(63)
        high = _trial(sim, size, slot, key, height=height)
        if not high:
            continue
        contact, steps, _ = high
        launch = next(i for i, (frame, cmd) in enumerate(steps) if frame.me.grounded and cmd.jump)
        if len(steps)-launch < 6:
            continue
        if not height:
            lost = _trial(sim, size, slot, key, ground=True)
            if lost is None or not 2 <= lost-contact <= 17:
                continue
        yield slot, key, steps, launch
        accepted += 1
        if accepted == count:
            return
    raise RuntimeError(f"Only verified {accepted}/{count} starts for {size}v{size} at height {height}")


def benchmark(weights, *, cases=24, seed=81743, sizes=(1, 2, 3)):
    """Compare with the winning pilot on the same starts, never against qualification.

    These are selected opportunities where the pilot already succeeded and
    the opposing car won the grounded retry. Rates are conditional on those
    opportunities, not the rate at which such chances arise during a game.
    """
    return _benchmark(weights, cases, seed, sizes, (0,))


def benchmark_high(weights, *, cases=24, seed=81743, sizes=(1, 2, 3), heights=HEIGHTS):
    """Measure execution at each ball-height floor on verified, reachable starts.

    The pilot must win a useful touch at height. A grounded retry need not
    lose. First touches include late arrivals after the ball drops. High
    touches require a boosted flight and the ball still at height on both
    sides of the contact. Useful touches also require upfield progress.
    """
    heights = tuple(heights)
    if (not heights or any(type(z) is not int or z not in HEIGHTS for z in heights)
            or len(set(heights)) != len(heights)):
        raise ValueError(f"Choose distinct heights from {HEIGHTS}.")
    return _benchmark(weights, cases, seed, sizes, heights)


@torch.inference_mode()
def _benchmark(weights, cases, seed, sizes, heights):
    sizes = tuple(sizes)
    if (not sizes or any(type(n) is not int or n not in (1, 2, 3) for n in sizes)
            or type(seed) is not int or type(cases) is not int or cases < 1):
        raise ValueError("Use positive whole cases, an integer seed and valid team sizes.")
    make_driver = _factory(weights)
    rows = []
    for size in sizes:
        sim = Simulation(seed, size, reference=True)
        for height in heights:
            totals = Counter()
            for case in _cases(sim, size, seed, cases, height=height):
                totals.update(_play(sim, size, make_driver(), *case, height=height))
            fields = ("cases", "launched", "early", "onTime", "late", "firstTouches",
                      "highTouches", "useful", "lowBoost", "lowUseful")
            row = dict(size=size, pilotUseful=cases, **{k: totals[k] for k in fields},
                       highTouchRate=totals["highTouches"]/cases, usefulRate=totals["useful"]/cases)
            if height:
                row.update(height=height, boosted=totals["boosted"])
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=driver_path(HOME/"neural"/"exhibition.npz"))
    parser.add_argument("--cases", type=int, default=24, help="Verified starts per team size and height")
    parser.add_argument("--seed", type=int, default=81743)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--high", action="store_true", help="Measure high aerials instead of ordinary races")
    parser.add_argument("--heights", type=int, choices=HEIGHTS, nargs="+",
                        help="Select minimum ball heights in game units (implies --high)")
    options = parser.parse_args()
    torch.set_num_threads(1)
    generation, model = load_approved(options.export)
    if options.high or options.heights:
        result = benchmark_high(model, cases=options.cases, seed=options.seed, sizes=options.sizes,
                                heights=options.heights or HEIGHTS)
    else:
        result = benchmark(model, cases=options.cases, seed=options.seed, sizes=options.sizes)
    print(json.dumps(dict(generation=generation, seed=options.seed, rows=result)))
