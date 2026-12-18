"""Practice scheduling and saved per-mode results, separate from qualification."""
from math import isfinite

import neural_air
import neural_attacks
import neural_awareness
import neural_freestyle
import neural_ground
import neural_movement
import neural_specials
import neural_tactics


GROUPS = (neural_ground, neural_awareness, neural_air, neural_movement, neural_tactics,
          neural_attacks, neural_specials, neural_freestyle)
MODULES = {name: module for module in GROUPS for name in module.SKILLS}
SPECIALISTS = tuple(name for module in GROUPS for name in module.DEMOS)
FOUNDATIONS = (*neural_ground.SKILLS, *neural_awareness.SKILLS, *neural_tactics.SKILLS,
               "diagonal_flip", "dodge", "double_jump", "power_shot", "flip_shot", "catch", "hook_shot")
MECHANICS = tuple(name for name in MODULES if name not in FOUNDATIONS)
LANES = {"fundamentals": FOUNDATIONS, "mechanics": MECHANICS, "mixed": tuple(MODULES)}
FOCUS = ("control", "ground_dribble", "boost", "pass_play")


class Schedule:
    """Alternate core and specialist work, with extra attempts on priority skills."""
    def __init__(self):
        self.basic = False
        self.pending = []
        self.focus = []
        self.rounds = 0

    def next(self, lane, rng):
        self.basic = not self.basic
        if self.basic:
            return None
        # Keep the complete rotation. Use every fourth advanced fundamentals
        # slot to revisit possession and resources. Mechanics keep their lane.
        if lane in ("fundamentals", "mixed"):
            self.rounds += 1
            if self.rounds % 4 == 0:
                if not self.focus:
                    self.focus = list(FOCUS)
                    rng.shuffle(self.focus)
                return self.focus.pop()
        if not self.pending:
            self.pending = list(LANES[lane])
            rng.shuffle(self.pending)
        return self.pending.pop()


class Attempt:
    """Guard against a pre-aligned spawn completing the exercise by inertia."""
    def __init__(self, task):
        self.task = task
        self.override = getattr(task, "override", None)
        self.active = self.passive_finish = False

    @property
    def finished(self):
        """Stop a focus attempt before unrelated play can dilute the result."""
        name = getattr(self.task, "skill", None)
        if name == "pass_play":
            return self.task.success or self.task.failed
        return name in FOCUS and self.task.closed

    def step(self, sim, before, after, command, done):
        if not self.active:
            if before.me.grounded:
                self.active = bool(command.throttle or command.steer or command.handbrake)
            else:
                self.active = bool(command.pitch or command.yaw or command.roll)
            self.active |= bool(command.jump or (command.boost and before.me.boost > 0))
        # Always process native event lifetimes, even when withholding credit.
        reward, success = self.task.step(sim, before, after, command, done)
        if not self.active and success:
            self.passive_finish = True
        if not self.active or self.passive_finish:
            return 0., False
        return reward, bool(success)


def start(name, levels, sim, size, slot, rng):
    # Vary individual starts around the current stage. Retain occasional
    # easier examples and challenges independent of recent results.
    level = levels.get(name, 0.)
    if not isfinite(level) or not 0 <= level <= 1:
        raise ValueError("Invalid practice level")
    difficulty = rng.random() if rng.random() < .15 else min(1., max(0., level + rng.uniform(-.12, .12)))
    return Attempt(MODULES[name].reset(sim, size, slot, name, rng, difficulty))


def record(stats, name, size, success):
    key = f"drill_{name}_{size}"
    stats[key] += 1
    stats[key + "_won"] += int(success)


def adapt(counts, stats):
    """Adjust by recent completed attempts, including all parallel fields in a batch."""
    for name in MODULES:
        keys = [f"drill_{name}_{size}" for size in (1, 2, 3)]
        trials = sum(stats[k] for k in keys)
        if trials:
            rate = sum(stats[k + "_won"] for k in keys) / trials
            # Integer basis points so the existing checkpoint retains integer counts.
            # Smooth over roughly 40 attempts and aim for ~60% success at full difficulty.
            key = "level_" + name
            weight = 1 - .975 ** trials
            counts[key] = max(0, min(10000, round(counts[key] + weight * (rate * 16000 - counts[key]))))


def levels(counts):
    return {name: counts["level_" + name] / 10000 for name in MODULES}


def report(counts):
    rows = []
    for name, level in levels(counts).items():
        modes = []
        for size in (1, 2, 3):
            key = f"drill_{name}_{size}"
            modes.append(dict(size=size, attempts=counts[key], successes=counts[key + "_won"]))
        rows.append(dict(name=name, level=level, byMode=modes,
                         attempts=sum(m["attempts"] for m in modes),
                         successes=sum(m["successes"] for m in modes)))
    return rows
