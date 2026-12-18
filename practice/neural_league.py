"""Bounded self-play league. Only training games influence matchmaking."""
from collections import defaultdict
from pathlib import Path

STYLES = ("current", "aggressive", "defensive", "control")
GROUPS = (*STYLES, "recent", "archive", "champion")


def snapshots(root, rng, approved):
    """Sample a short rotation, longer history and accepted controllers."""
    from neural_model import load_tensors
    root = Path(root)
    recent = sorted((root / "opponents").glob("*.pt"))
    archive = sorted((root / "league").glob("*.pt"))
    champions = [root / "champions" / f"{n}.pt" for n in sorted(set(approved.values()))]
    if not champions and (root / "champion.pt").exists():
        champions.append(root / "champion.pt")
    seen = set()
    for name, files, limit in (("champion", champions, 3), ("archive", archive, 1), ("recent", recent, 3)):
        loaded = 0
        for file in rng.sample(files, len(files)):
            try:
                record = load_tensors(file)
                gen = int(record["generation"])
                if gen in seen:
                    continue
                weights = record["agent"]
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError):
                continue
            seen.add(gen)
            yield name, weights
            loaded += 1
            if loaded == limit:
                break


def key(size, style):
    return f"league_{size}_{style}"


def select(rng, size, labels, levels):
    """Give stronger opponents more play without starving familiar styles."""
    by_group = defaultdict(list)
    for index, label in enumerate(labels):
        by_group[label].append(index)
    choices = [*STYLES, *by_group]
    weights = []
    for name in choices:
        # Aim for an even mix of scripts and neural snapshots at equal strength.
        mass = 1 / (len(STYLES) if name in STYLES else len(by_group))
        difficulty = levels.get(key(size, name), .5)
        weights.append(mass * (.5 + difficulty))
    name = rng.choices(choices, weights=weights)[0]
    return name, rng.choice(by_group[name]) if name in by_group else None


def record(stats, size, style, diff):
    prefix = key(size, style)
    stats[prefix + ("_wins" if diff > 0 else "_losses" if diff < 0 else "_draws")] += 1


def adapt(counts, stats):
    for size in (1, 2, 3):
        for style in GROUPS:
            prefix = key(size, style)
            w, d, l = (stats.get(prefix + suffix, 0) for suffix in ("_wins", "_draws", "_losses"))
            n = w + d + l
            if n:
                old = counts.get(prefix, 5000)
                counts[prefix] = round(old + (1 - .94**n) * (10000 * (l + .5*d)/n - old))


def levels(counts):
    return {key(size, style): counts.get(key(size, style), 5000) / 10000
            for size in (1, 2, 3) for style in GROUPS}


def report(counts):
    rows = []
    for size in (1, 2, 3):
        for style in GROUPS:
            prefix = key(size, style)
            results = {suffix: counts.get(prefix + "_" + suffix, 0) for suffix in ("wins", "draws", "losses")}
            if sum(results.values()):
                rows.append(dict(size=size, style=style, **results))
    return rows
