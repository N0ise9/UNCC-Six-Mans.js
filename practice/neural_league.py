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


def key(size, style, *, match=False):
    return f"league_{size}_{style}" + ("_match" if match else "")


def _weights(size, snapshots, levels, match):
    """Allocate matches by opponent family, independently of its snapshot count."""
    styles = (*STYLES, "mixed") if size > 1 else STYLES

    def difficulty(style):
        full = levels.get(key(size, style, match=True), .5)
        if match:
            return full
        # A matchup that beats us in full games also deserves shorter
        # rehearsals. Easy goals in short scenarios cannot hide that weakness.
        short = levels.get(key(size, style), .5)
        return min(1., short + .6 * max(0., full - .5))

    losses = {name: difficulty(name) for name in (*styles, *snapshots)}
    neural = 0.
    if snapshots:
        # Rotate in more frozen policies as the learner masters scripts or
        # loses to its own history. Retain both types even at the extremes.
        script_loss = sum(losses[name] for name in styles) / len(styles)
        neural_loss = sum(losses[name] for name in snapshots) / len(snapshots)
        neural = max(.42, min(.60, .5 + .2 * (.5 - script_loss) + .08 * (neural_loss - .5)))

    # Keep a minimum rotation of immediate challenges and disrupted plays.
    # The remainder of each pool favours opponents we struggle to beat.
    weights = {"aggressive": .10 if size == 3 else .07}
    if size > 1:
        weights["mixed"] = .06 if size == 3 else .04
    for group, mass in ((styles, 1. - neural - sum(weights.values())), (snapshots, neural)):
        total = sum(.35 + 1.3 * losses[name] for name in group)
        for name in group:
            weights[name] = weights.get(name, 0.) + mass * (.35 + 1.3 * losses[name]) / total
    return weights


def select(rng, size, labels, levels, *, match=False):
    """Give stronger opponents more play without starving familiar styles."""
    by_group = defaultdict(list)
    for index, label in enumerate(labels):
        by_group[label].append(index)
    weights = _weights(size, by_group, levels, match)
    name = rng.choices(tuple(weights), weights=weights.values())[0]
    return name, rng.choice(by_group[name]) if name in by_group else None


def record(stats, size, style, diff, *, match=False):
    suffix = "_wins" if diff > 0 else "_losses" if diff < 0 else "_draws"
    # Preserve the original dashboard totals. Only completed full games
    # contribute to the separate full-match difficulty estimate.
    stats[key(size, style) + suffix] += 1
    if match:
        stats[key(size, style, match=True) + suffix] += 1


def adapt(counts, stats):
    def update(prefix, n, losses, decay):
        if n:
            old = counts.get(prefix, 5000)
            counts[prefix] = round(old + (1 - decay**n) * (10000 * losses / n - old))

    for size in (1, 2, 3):
        for style in GROUPS:
            prefix = key(size, style)
            full = key(size, style, match=True)
            suffixes = ("_wins", "_draws", "_losses")
            w, d, l = (stats.get(prefix + suffix, 0) for suffix in suffixes)
            if w + d + l == 0:
                continue
            fw, fd, fl = (stats.get(full + suffix, 0) for suffix in suffixes)
            matches = fw + fd + fl
            update(full, matches, fl + .5 * fd, .90)
            update(prefix, w + d + l - matches, l - fl + .5 * (d - fd), .94)


def levels(counts):
    return {name: counts.get(name, 5000) / 10000
            for size in (1, 2, 3) for style in GROUPS
            for name in (key(size, style), key(size, style, match=True))}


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
        self.size = size
        neural = bool(opponents) and rng.random() < .65
        partner = rng.choice(opponents)() if neural else make_script("control")
        runner = make_script("aggressive")
        seats = list(range(size))
        rng.shuffle(seats)
        self.runner = seats[0]
        self.groups = [(runner, seats[:1])]
        # A neural pair can respond to a scripted teammate's challenge or
        # bump. Batch both seats so their histories survive kickoff resets
        # and the extra car doesn't require another neural inference call.
        if size == 3 and not (neural and rng.random() < .5):
            third = make_script(rng.choice(("defensive", "control", "aggressive")))
            self.groups.append((third, seats[2:]))
            seats = seats[:2]
        self.groups.append((partner, seats[1:]))

    def __call__(self, frames, reset):
        if len(frames) != self.size:
            raise ValueError("Expected one observation for each opposing car")
        actions = [None] * len(frames)
        for policy, seats in self.groups:
            commands = policy([frames[i] for i in seats], reset)
            for i, command in zip(seats, commands, strict=True):
                actions[i] = command
        # Only the scripted runner may abandon its initial challenge.
        actions[self.runner] = disrupt(frames[self.runner]) or actions[self.runner]
        return actions
