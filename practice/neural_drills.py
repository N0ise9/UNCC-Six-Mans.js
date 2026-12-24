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

# Both milestones must happen during one play. The third target is always
# the original exercise's full completion test, including its timing limits.
PREREQUISITES = {
    "shuffle": ("balance on one side", "transfer wheel contact"),
    "horse_dash": ("descend with a dodge", "land the first dash"),
    "ceiling_musty_double": ("pitch down off the ceiling", "backflip toward the ball"),
    "hel_jump": ("descend nose up", "touch down on partial wheels"),
    "sonic_flip": ("complete a forward dodge", "land and jump again"),
    "lix_jump": ("jump off the wall", "dodge back to the wall"),
    "air_dribble": ("cushion the first touch", "connect the second touch"),
    "ground_air": ("lift the ball", "get the first airborne touch"),
    "bounce_dribble": ("pop the ball", "follow the next bounce"),
    "chain_reset": ("earn the first reset", "use the first dodge"),
    **{k: ("load the carry", "lift under the ball") for k in neural_ground.FLICKS},
    **{k: ("leave the surface", "time the nose-down dodge") for k in ("musty_wall", "musty_ceiling")},
    **{k: ("get the first touch", "reach the backboard rebound")
       for k in ("double_touch", "triple_touch", "quad_touch")},
}


def _milestone(name, task, after):
    """Read the physical events already tracked by the full exercise."""
    if name in neural_freestyle.STAGED:
        return task.milestone
    if name in neural_ground.FLICKS:
        lifting = (task.released is not None and not after.me.grounded
                   and 80 < after.ball[2] - after.me.pos[2] < 180)
        return 2 if lifting else int(task.loaded)
    if name in ("musty_wall", "musty_ceiling"):
        return 2 if task.dodge is not None else int(task.departed)
    if name == "chain_reset":
        return 2 if task.dodge is not None else int(task.count > 0)
    if name == "ground_air":
        return 2 if task.count else int(task.first is not None)
    if name == "bounce_dribble":
        return 2 if task.first is not None and task.bounced and task.paid > .4 else int(task.first is not None)
    if name == "air_dribble":
        return min(task.count, 2)
    return 2 if task.rebound else int(task.count > 0)


class Schedule:
    """Alternate core and specialist work, with extra attempts on priority skills."""
    def __init__(self):
        self.basic = False
        self.pending = []
        self.focus = []
        self.rounds = 0
        self.specialists = 0

    def next(self, lane, rng, priorities=None):
        self.basic = not self.basic
        if self.basic:
            return None
        # Only spend a third of specialist slots on weak or slipping moves.
        # The shuffled rotation and focused ball-control slots cannot starve.
        self.specialists += 1
        if priorities and self.specialists % 3 == 0:
            names = LANES[lane]
            return rng.choices(names, weights=[priorities[name] for name in names])[0]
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
    def __init__(self, task, name=None, target=3):
        self.task = task
        self.override = getattr(task, "override", None)
        self.inputs = 0
        # A stall is itself a single simultaneous jump and axis combination.
        # Its scorer verifies the native dodge and cancelled angular impulse.
        self.required_inputs = 1 if (name or getattr(task, "name", None)) == "stall" else 2
        self.pending = 0.
        self.passive_finish = False
        self.name = name
        self.target, self.reached = target, 0
        self.advance = 0.

    @property
    def finished(self):
        """End credit when the exercise has made its final decision."""
        if hasattr(self.task, "closed"):
            return self.task.closed
        return self.task.success or self.task.failed

    def step(self, sim, before, after, command, done):
        if self.inputs < self.required_inputs:
            axes = ((command.throttle, command.steer) if before.me.grounded
                    else (command.pitch, command.yaw, command.roll))
            jump = command.jump and (before.me.grounded or before.flip_available)
            if jump or (command.boost and before.me.boost > 0) or any(abs(x) > .1 for x in axes):
                self.inputs += 1
        # Always process native event lifetimes, even when withholding credit.
        reward, success = self.task.step(sim, before, after, command, done)
        # A single pulse must not unlock a whole coast, including milestone
        # credit and examples. Keep the first real action's shaping in escrow.
        if self.inputs < self.required_inputs or self.passive_finish:
            self.passive_finish |= bool(success)
            if self.inputs:
                self.pending += reward
            return 0., False
        reward += self.pending
        self.pending = 0.
        if self.name in PREREQUISITES:
            # Front-load a small share of later credit at the learner's
            # current bottleneck. A complete path retains the same total.
            repaid = min(self.advance, max(0., reward))
            reward -= repaid
            self.advance -= repaid
            progress = 3 if success else _milestone(self.name, self.task, after)
            if self.reached < self.target <= progress and not self.finished and not success:
                self.advance = .12
                reward += self.advance
            self.reached = max(self.reached, progress)
        return reward, bool(success)


def draw_level(name, levels, size, rng):
    # Vary individual starts around the current stage. Retain occasional
    # easier examples and challenges independent of recent results.
    level = levels.get(f"{name}_{size}", levels.get(name, 0.))
    if not isfinite(level) or not 0 <= level <= 1:
        raise ValueError("Invalid practice level")
    target = levels.get(f"stage_{name}_{size}", 3)
    if rng.random() < .15:
        difficulty = rng.random()
    else:
        difficulty = min(1., max(0., level + rng.uniform(-.12, .12)))
        # Build consistency on simpler setups first, then reintroduce
        # lateral and timing variation before independent full attempts.
        if target < 3:
            difficulty = min(difficulty, .04 if target == 1 else .2)
    return difficulty


def start(name, levels, sim, size, slot, rng, *, difficulty=None, wave_ground=None, academy=False):
    if difficulty is None:
        difficulty = draw_level(name, levels, size, rng)
    target = levels.get(f"stage_{name}_{size}", 3)
    options = {"wave_ground": wave_ground} if name == "wave_dash" else {}
    if academy and MODULES[name] in (neural_specials, neural_attacks, neural_ground, neural_tactics,
                                     neural_awareness, neural_freestyle, neural_air):
        options["academy"] = True
    return Attempt(MODULES[name].reset(sim, size, slot, name, rng, difficulty, **options), name, target)


def record(stats, name, size, success, drill=None):
    key = f"drill_{name}_{size}"
    stats[key] += 1
    stats[key + "_won"] += int(success)
    if name in PREREQUISITES and drill is not None:
        stats[key + "_staged"] += 1
        for step in (1, 2):
            stats[f"{key}_reached_{step}"] += int(drill.reached >= step)


def _adjust(counts, key, completed, trials, factor=16000):
    # Store integer basis points, smoothing over roughly 40 starts.
    weight = 1 - .975 ** trials
    target = factor * completed / trials
    counts[key] = max(0, min(10000, round(counts[key] + weight * (target - counts[key]))))


def adapt(counts, stats):
    """Adjust by recent completed attempts, including all parallel fields in a batch."""
    for name in MODULES:
        keys = [f"drill_{name}_{size}" for size in (1, 2, 3)]
        trials = sum(stats[k] for k in keys)
        if trials:
            # Preserve the historical aggregate for existing readers only.
            _adjust(counts, "level_" + name, sum(stats[k + "_won"] for k in keys), trials)
            for size, key in enumerate(keys, 1):
                if not stats[key]:
                    continue
                level = f"level_{name}_{size}"
                counts.setdefault(level, _initial(counts, key))
                _adjust(counts, level, stats[key + "_won"], stats[key])
                if stats[key + "_staged"]:
                    for step in (1, 2):
                        _adjust(counts, f"{key}_rate_{step}", stats[f"{key}_reached_{step}"],
                                stats[key + "_staged"], 10000)


def _initial(counts, key):
    # Pre-curriculum checkpoints have attempts by mode but a combined
    # difficulty. Reconstruct the initial mode value from its own history.
    return min(10000, round(16000 * counts[key + "_won"] / counts[key])) if counts[key] else 0


def _stage(counts, key):
    return next((i for i in (1, 2) if counts[f"{key}_rate_{i}"] < 5000), 3)


def levels(counts):
    result = {name: counts["level_" + name] / 10000 for name in MODULES}
    for name in MODULES:
        for size in (1, 2, 3):
            mode = f"{name}_{size}"
            key = "drill_" + mode
            level = counts.get("level_" + mode)
            result[mode] = (_initial(counts, key) if level is None else level) / 10000
            if name in PREREQUISITES:
                result["stage_" + mode] = _stage(counts, key)
    return result


def report(counts):
    rows = []
    current = levels(counts)
    for name in MODULES:
        modes = []
        for size in (1, 2, 3):
            key = f"drill_{name}_{size}"
            mode = dict(size=size, attempts=counts[key], successes=counts[key + "_won"],
                        level=current[f"{name}_{size}"])
            if name in PREREQUISITES:
                mode.update(stage=_stage(counts, key), stagedAttempts=counts[key + "_staged"],
                            milestones=[dict(name=label, reached=counts[f"{key}_reached_{i}"])
                                        for i, label in enumerate(PREREQUISITES[name], 1)])
            modes.append(mode)
        rows.append(dict(name=name, level=current[name], byMode=modes,
                         attempts=sum(m["attempts"] for m in modes),
                         successes=sum(m["successes"] for m in modes)))
    return rows
