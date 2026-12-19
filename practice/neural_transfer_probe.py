"""Measure drill execution with and without objective cues. Read-only, JSON to stdout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from zipfile import BadZipFile

from neural_live import MODE_FILES, driver_path, load_approved
from neural_watch import FOLDER, SKILLS, _play, _prepare
from simulation import Simulation


DEFAULT_SKILLS = ("joint_pass", "powerslide", "ground_dribble", "air_dribble")
LEVELS = (.10, .35, .70, .15, .55)
VERSION = 1


def fixture(skill, size, index):
    """Stable prefix per skill and mode, independent of generation and selection order."""
    key = f"transfer-v{VERSION}/{skill}/{size}/{index}".encode()
    # Separate from the trainer's 40/63-bit seeds, qualification and memory probes.
    seed = (1 << 120) | int.from_bytes(sha256(key).digest()[:8], "big")
    return seed, LEVELS[index % len(LEVELS)]


def _trial(weights, skill, size, seed, level, cued):
    # Fresh physics, controllers and opponent memory for each half of each pair.
    # Preserve demo mechanics but push random respawns beyond the longest trial.
    sim = Simulation(seed, size)
    config = sim._arena.get_mutator_config()
    config.respawn_delay = 10.
    sim._arena.set_mutator_config(config)
    if skill in ("aerial", "wall"):
        # Include the choice to launch or climb in this independent check.
        # The regular qualification and watch drills keep their original starts.
        from neural_entries import reset
        rng = Random(seed)
        reset(sim, size, 0, rng, level, kind=skill)
        start = sim, None, None, seed, level, rng
    else:
        start = _prepare(skill, size, seed, level, {}, sim)
    success, _, _ = _play(skill, size, start, weights, cued=cued, record=False)
    return success


def _score(weights, skill, size, pairs, stop=lambda: False):
    cued, uncued = set(), set()
    for index in range(pairs):
        seed, level = fixture(skill, size, index)
        for enabled, won in ((True, cued), (False, uncued)):
            if stop():
                raise InterruptedError("Transfer benchmark stopped")
            if _trial(weights, skill, size, seed, level, enabled):
                won.add(index)
    return dict(cued=len(cued), uncued=len(uncued), both=len(cued & uncued),
                cueOnly=len(cued - uncued), uncuedOnly=len(uncued - cued),
                neither=pairs - len(cued | uncued)), uncued


def _pin(path, sizes):
    # load_approved checks an export's embedded size against its filename.
    for size, name in MODE_FILES.items():
        if path.name.split(".")[0] == Path(name).stem and set(sizes) != {size}:
            raise ValueError(f"This export requires --sizes {size}")
    return load_approved(path)


def benchmark(export, skills=DEFAULT_SKILLS, sizes=(2, 3), pairs=10, *, previous=None):
    """Compare exact scenarios. Each model is loaded once even if the trainer keeps exporting."""
    if type(pairs) is not int or pairs < 1:
        raise ValueError("Pairs must be a positive integer")
    if (not skills or len(set(skills)) != len(skills) or any(s not in SKILLS for s in skills)
            or not sizes or len(set(sizes)) != len(sizes)
            or any(type(s) is not int or s not in MODE_FILES for s in sizes)):
        raise ValueError("Select distinct supported skills and team sizes")
    if "joint_pass" in skills and 1 in sizes:
        raise ValueError("Joint passes require teammates. Select --sizes 2 3 or omit joint_pass")
    generation, weights = _pin(export, sizes)
    rows = []
    report = dict(version=VERSION, generation=generation, levels=LEVELS, rows=rows)
    if previous is not None:
        report["previousGeneration"], baseline = _pin(previous, sizes)
    for skill in skills:
        for size in sizes:
            score, uncued = _score(weights, skill, size, pairs)
            row = dict(skill=skill, size=size, pairs=pairs, **score)
            if previous is not None:
                row["previous"], old = _score(baseline, skill, size, pairs)
                row.update(gained=len(uncued - old), lost=len(old - uncued))
            rows.append(row)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=driver_path(FOLDER / "exhibition.npz"),
                        help="Frozen .npz export. Defaults to the current exhibition candidate.")
    parser.add_argument("--previous", type=Path, help="Compare uncued gains and losses against this .npz.")
    parser.add_argument("--skills", nargs="+", choices=SKILLS, default=DEFAULT_SKILLS)
    parser.add_argument("--sizes", type=int, nargs="+", choices=(1, 2, 3), default=(2, 3))
    parser.add_argument("--pairs", type=int, default=10, help="Matched starts per skill and mode.")
    args = parser.parse_args()
    try:
        print(json.dumps(benchmark(**vars(args)), allow_nan=False))
    except (ValueError, OSError, BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
