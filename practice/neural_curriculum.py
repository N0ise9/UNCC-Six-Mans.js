"""Allocate practice from training outcomes only. Never read qualification starts."""
from dataclasses import replace
from random import Random

import neural_drills as drills
from neural_trials import SKILLS, reset_skill
from neural_variation import vary


NAMES = (*SKILLS, *drills.MODULES)
CORE = {"fundamentals": ("ground", "defense", "recovery"),
        "mechanics": ("aerial", "wall", "kickoff"), "mixed": SKILLS}
PROTECTED = ("defense", "kickoff")


def _key(name, size):
    return f"practice_{size}_{name}"


def _mean(counts, key, default, rate, successes, n):
    old = counts.get(key, default)
    counts[key] = round(old + (1 - (1 - rate)**n) * (10000 * successes / n - old))


def adapt(counts, stats):
    """Persist recent form and solved starting points with the optimizer."""
    generation = counts["generation"] + 1
    for size in (1, 2, 3):
        for name in NAMES:
            key = _key(name, size)
            n = stats[key]
            if n:
                won = stats[key + "_won"]
                # Both windows start from the same empirical rate. A hard
                # new skill mustn't look like a decline from a fictitious 50%.
                if counts[key] < 20:
                    initial = round(10000 * (counts[key + "_won"] + won) / (counts[key] + n))
                    counts[key + "_recent"] = counts[key + "_slow"] = initial
                else:
                    _mean(counts, key + "_recent", 5000, .05, won, n)
                    _mean(counts, key + "_slow", 5000, .006, won, n)
            if stats[key + "_review"]:
                _mean(counts, key + "_kept", 7500, .25, stats[key + "_retained"], stats[key + "_review"])
            # Packed seed and difficulty are identifiers, never additive counters.
            # Discard ambiguous candidates if several workers proposed the same skill.
            code = stats.pop(key + "_candidate", None)
            offered = stats.pop(key + "_offered", 0)
            if code and offered == 1 and generation - counts.get(key + "_since", -1500) >= 1500:
                counts[key + "_anchor"] = code
                counts[key + "_since"] = generation


def _priority(c, key):
    recent = c.get(key + "_recent", 5000) / 10000
    slow = c.get(key + "_slow", 5000) / 10000
    kept = c.get(key + "_kept", 7500) / 10000
    # Focus on learnable weaknesses. A drill with no successes still gets
    # its full rotation, without consuming the extra practice indefinitely.
    if c[key] < 20:
        return 1., "sampling"
    drop = max(0., slow - recent - .12, .6 - kept if c[key + "_review"] >= 3 else 0.)
    if drop > 0:
        return min(5., 2.4 + 8 * drop), "review"
    if recent < .01 and c[key] >= 90 and not c[key + "_won"]:
        return .65, "setup"
    return .4 + 1.8 * (1 - recent), "practice" if recent < .5 else "maintain"


def rehearsal_weights(counts):
    """Bias verified demonstrations toward weak modes using only training results."""
    weights = {}
    for name in PROTECTED:
        for size in (1, 2, 3):
            key = _key(name, size)
            gap = 0.
            if counts[key] >= 20:
                recent = counts[key + "_recent"] / 10000
                slow = counts[key + "_slow"] / 10000
                gap = max(0., .8 - recent, slow - recent - .04)
                if counts[key + "_review"] >= 3:
                    gap = max(gap, .75 - counts[key + "_kept"] / 10000)
            weights[name, size] = 1. + min(2., 10 * gap)
    return weights


def plan(counts):
    plans = {}
    for size in (1, 2, 3):
        priorities, core, anchors = {}, {}, {}
        for name in NAMES:
            key = _key(name, size)
            priorities[name] = _priority(counts, key)[0]
            if name in SKILLS and counts[key] >= 20:
                core[name] = counts[key + "_recent"] / 10000
            if key + "_anchor" in counts and counts["generation"] - counts[key + "_since"] >= 50:
                anchors[name] = counts[key + "_anchor"]
        plans[size] = priorities, core, anchors
    return plans


def report(c):
    rows = []
    for size in (1, 2, 3):
        focus = []
        prefix = f"cycle_{size}_"
        for name in NAMES:
            key = _key(name, size)
            weight, reason = _priority(c, key)
            if reason in ("review", "practice"):
                focus.append(dict(name=name, weight=round(weight, 2), reason=reason,
                                  recent=c[key + "_recent"] / 10000, attempts=c[key]))
        focus.sort(key=lambda row: -row["weight"])
        rows.append(dict(size=size, focus=focus[:4],
                         anchors=sum(_key(name, size) + "_anchor" in c for name in NAMES),
                         **{label: c[prefix + label] for label in
                            ("retries", "changed", "resolved", "reviews", "retained", "unmatched",
                             "setbacks", "paired", "corrected")}))
    return rows


def physical_start(frame):
    # Replacing native bodies gives them new IDs. Compare the physics of
    # each car in slot order, retaining teams, boost and orientation.
    return replace(frame, me=replace(frame.me, id=0),
                   others=tuple(replace(car, id=i) for i, car in enumerate(frame.others, 1)))


class Cycle:
    """One field owns at most one pending retry. All decisions remain on-policy."""
    def __init__(self):
        self.pending = None
        self.fresh = 0
        self.core_age = {}

    def _core(self, lane, rng, priorities, levels):
        # Keep the adaptive draw unless a skill has missed three rotations
        # of fresh core starts. Reviews and retries never clear that debt.
        choices = CORE[lane]
        weights = [priorities.get(k, 1.) * (1.4 - levels[k]) for k in choices]
        for skill, weight in zip(choices, weights):
            self.core_age[skill] = self.core_age.get(skill, 0) + 1 if weight else 0
        oldest = max(choices, key=self.core_age.get)
        name = oldest if self.core_age[oldest] >= 3 * len(choices) else rng.choices(choices, weights=weights)[0]
        self.core_age[name] = 0
        return name

    def start(self, field, levels):
        rng, size, lane = field.rng, field.size, field.lane
        priorities, core, anchors = levels.get("curriculum", {}).get(size, ({}, {}, {}))
        retry, self.pending = self.pending, None
        self.review = False
        if retry:
            name, code, self.original, self.actions, teams = retry
        else:
            self.fresh += 1
            teams = None
            solved = [name for name in (*CORE[lane], *drills.LANES[lane]) if name in anchors]
            self.review = bool(solved) and self.fresh % 8 == 0
            if self.review:
                name = rng.choices(solved, weights=[1 + priorities[n] for n in solved])[0]
                code = anchors[name]
            else:
                name = field.schedule.next(lane, rng, priorities)
                if name:
                    difficulty = drills.draw_level(name, levels, size, rng)
                else:
                    name = self._core(lane, rng, priorities, levels)
                    # Blend recent per-mode results with the long-run level;
                    # random starts continue covering the full range.
                    level = (levels[name] + core.get(name, levels[name])) / 2
                    difficulty = rng.random() if rng.random() < .25 else min(1., level + rng.uniform(0., .25))
                seed = 1 + rng.getrandbits(40)
                if levels.get("transfer"):
                    # The extra bit distinguishes new varied starts from
                    # previously saved anchors with their original geometry.
                    seed += 1 << 40
                    # Broaden the ordinary adaptive starts without removing
                    # easier repetitions of rare prerequisite movements.
                    if rng.random() < .3:
                        difficulty = rng.uniform(0., 1.)
                code = seed * 10001 + round(difficulty * 10000)
        # Team passing belongs in joint play, where the recipient must make
        # a useful follow-up. Preserve the solo wall-bank drill.
        if name == "pass_play" and size > 1 and levels.get("retained_team_passes"):
            name = "ground_dribble"
        self.key, self.code, self.name = _key(name, size), code, name
        self.retry = retry is not None
        self.track = bool(priorities) and not self.retry and not self.review and self.fresh % 4 == 2
        if self.track:
            self.actions = []
        self.changed = False
        seed, level = divmod(code, 10001)
        setup = Random(seed)
        field.slot = setup.randrange(2 * size)
        field.team = field.slot % 2
        # RocketSim kickoff assignment has a separate random source. Keep
        # it independent of the sampling stream, including across restarts.
        original = field.sim._random
        try:
            if priorities:
                field.sim.fresh_cars()
            field.sim._random = Random(seed)
            if name in SKILLS:
                field.skill, field.length = name, 75
                reset_skill(field.sim, size, field.slot, name, setup, level / 10000,
                            approaches=seed > 1 << 40)
            else:
                field.exercise, field.length = name, 90
                field.drill = drills.start(name, levels, field.sim, size, field.slot, setup,
                                           difficulty=level / 10000)
            if seed > 1 << 40:
                vary(field.sim, field.slot, name, Random(seed ^ 392081), field.drill)
                # Keep the same clock for retries. A fixed five seconds
                # remaining would itself identify a drill during training.
                field.clock = Random(seed ^ 129712).uniform(8., 300.)
        finally:
            field.sim._random = original
        if self.track:
            self.original = physical_start(field.read(field.slot))
        if self.retry and physical_start(field.read(field.slot)) != self.original:
            field.stats[f"cycle_{size}_unmatched"] += 1
            self.retry = False
            return None
        return teams

    def action(self, tick, control):
        if self.track:
            self.actions.append(control)
        elif self.retry and tick < len(self.actions) and self.actions[tick] != control:
            self.changed = True

    def finish(self, field):
        stats, key = field.stats, self.key
        prefix = f"cycle_{field.size}_"
        solved = field.succeeded and field.scores[1 - field.team] == 0
        if self.retry:
            stats[prefix + "retries"] += 1
            stats[prefix + "changed"] += int(self.changed)
            stats[prefix + "resolved"] += int(self.changed and solved)
        elif self.review:
            stats[prefix + "reviews"] += 1
            stats[prefix + "retained"] += int(solved)
            stats[key + "_review"] += 1
            stats[key + "_retained"] += int(solved)
        else:
            stats[key] += 1
            stats[key + "_won"] += int(solved)
            if solved:
                stats[key + "_candidate"] = self.code
                stats[key + "_offered"] = 1
            elif self.track:
                # Both reactive teams reset their memories on the next start.
                # They can respond differently if the learner changes its play.
                self.pending = (self.name, self.code, self.original, self.actions,
                                (field.rivals, getattr(field, "allies", None)))
