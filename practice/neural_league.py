"""Bounded self-play league. Only training games influence matchmaking."""
from collections import defaultdict
from math import atan2, cos, dist, hypot, sin
from pathlib import Path
from arena import Controls

STYLES = ("current", "aggressive", "defensive", "control")
GROUPS = (*STYLES, "mixed", "recent", "archive", "champion")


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
    styles = (*STYLES, "mixed") if size > 1 else STYLES
    choices = [*styles, *by_group]
    weights = []
    for name in choices:
        # Aim for an even mix of scripts and neural snapshots at equal strength.
        mass = 1 / (len(styles) if name in styles else len(by_group))
        difficulty = levels.get(key(size, name), .5)
        # Pressure gets a minimum rotation even before enough losses are
        # recorded. A decline increases its share without crowding out rivals.
        pressure = 1.55 if name == "aggressive" else 1.25 if name == "mixed" else 1.
        weights.append(mass * pressure * (.35 + 1.3 * difficulty))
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


def disrupt(frame):
    """Off-ball opponent: take an available lane to a bump or steal a large pad."""
    me = frame.me
    if frame.kickoff or not me.grounded or me.demolished or frame.ball[1] * me.direction < -800:
        return None
    mates = [c for c in frame.others if c.team == me.team and not c.demolished]
    if not mates or min(dist(c.pos, frame.ball) for c in mates) + 200 >= dist(me.pos, frame.ball):
        return None
    fx, fy = cos(me.yaw), sin(me.yaw)
    targets = []
    for car in frame.others:
        if car.team == me.team or car.demolished or car.pos[2] > 120:
            continue
        gap = dist(me.pos, car.pos)
        if gap > 2000 or dist(car.pos, frame.ball) > 3200:
            continue
        t = min(.65, gap / max(1200, hypot(*me.vel[:2])))
        targets.append((car.pos[0] + t * car.vel[0], car.pos[1] + t * car.vel[1]))
    if me.boost < 55:
        for x, y, big, cooldown in frame.pads:
            if big and cooldown <= 0 and y * me.direction > 0:
                targets.append((x, y))
    for x, y in sorted(targets, key=lambda p: dist(p, me.pos[:2])):
        dx, dy = x - me.pos[0], y - me.pos[1]
        turn = atan2(fx * dy - fy * dx, fx * dx + fy * dy)
        if abs(turn) < .85 and 1 < hypot(dx, dy) < 2300:
            return Controls(throttle=1., steer=max(-1., min(1., 3 * turn)),
                            boost=abs(turn) < .23 and me.boost > 0 and hypot(*me.vel[:2]) < 2275)
    return None


class MixedTeam:
    """Independent rivals share a pitch. Each sees the complete roster."""
    def __init__(self, rng, size, make_script, opponents):
        partner = rng.choice(opponents)() if opponents and rng.random() < .65 else make_script("control")
        runner = make_script("aggressive")
        self.policies = [runner, partner]
        if size == 3:
            self.policies.append(make_script(rng.choice(("defensive", "control", "aggressive"))))
        rng.shuffle(self.policies)
        self.runner = self.policies.index(runner)

    def __call__(self, frames, reset):
        actions = []
        for i, (policy, frame) in enumerate(zip(self.policies, frames, strict=True)):
            normal = policy([frame], reset)[0]
            # Don't override neural controls, which would break the action
            # history used to predict the next turn.
            if i == self.runner:
                normal = disrupt(frame) or normal
            actions.append(normal)
        return actions
