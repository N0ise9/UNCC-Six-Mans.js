"""Progressive requirements, shared by practice, held-out exams and retention."""
from dataclasses import dataclass
from math import isfinite


FINAL_RATE = .98
COMPONENTS = ("completion", "precision", "speed", "efficiency", "stability")


@dataclass(frozen=True)
class Standard:
    name: str
    description: str
    radius: float
    accuracy: float
    time_limit: float
    allowance: float | None
    aim: float
    needed: int
    tail: float
    max_speed: float | None = 20.
    overall: float = .95
    direction: float = .90


@dataclass(frozen=True)
class Skill:
    """A lesson must define its error units, scenario strata and pass limits.

    Radius is the per-attempt error ceiling. Accuracy and tail are the median
    and 95th percentile ceilings. max_speed limits residual motion at the goal.
    """
    name: str
    units: str
    groups: tuple[str, ...]
    exams: tuple[str, ...]
    levels: tuple[Standard, ...]
    # Mechanics have a physical exercise clock. Driving instead uses a
    # reference time for each spawn and a residual speed limit at the stop.
    deadline: float | None = None
    # Optional independent requirements across physical starting conditions.
    starts: tuple[str, ...] = ()

    def __post_init__(self):
        if (not self.name or not self.units or len(self.levels) < 2 or len(set(self.groups)) < 3
                or len(set(self.exams)) < 3 or len(set(self.groups)) != len(self.groups)
                or len(set(self.exams)) != len(self.exams)):
            raise ValueError("Specify measurable errors, varied starts and independent exams")
        timed = self.deadline is not None
        if timed and not 0 < self.deadline < float("inf"):
            raise ValueError("Invalid mechanic clock")
        for index, item in enumerate(self.levels):
            if timed and (item.allowance is not None or item.max_speed is not None):
                raise ValueError("Use the exercise clock for timed mechanics")
            if not (0 < item.accuracy <= item.tail < item.radius < float("inf")
                    and (timed or item.max_speed is not None and 0 < item.max_speed < float("inf"))
                    and item.needed > 0
                    and 1 <= item.time_limit <= 1.1
                    and .95 <= item.overall <= 1 and .90 <= item.direction <= 1
                    and (item.allowance is None or 0 <= item.allowance < float("inf"))):
                raise ValueError("Incomplete or invalid precision requirements")
            if index:
                prior = self.levels[index-1]
                if (item.radius >= prior.radius or item.accuracy >= prior.accuracy
                        or item.tail >= prior.tail or (not timed and item.max_speed > prior.max_speed)
                        or item.time_limit > prior.time_limit or item.overall < prior.overall
                        or item.direction < prior.direction or (not timed and item.allowance is None)
                        or (prior.allowance is not None and item.allowance >= prior.allowance)):
                    raise ValueError("Later levels must tighten precision and preserve pass rates")
        last = self.levels[-1]
        if (last.overall < FINAL_RATE or last.direction < FINAL_RATE or last.radius > 2
                or (not timed and last.max_speed > 2)):
            raise ValueError("Require at least 98% in every group within two units")

    def refresh_requirements(self, state):
        """Apply current requirements without resetting learned progress or certificates."""
        if len(state["cleared"]) < state["level"]:
            spec = self.levels[state["level"] - 1]
            state.update(description=spec.description, overall=spec.overall, direction=spec.direction)

    def retention_standard(self, level, course):
        # The last level repeats all prior starts at the final physical limits.
        return self.levels[-1] if level == len(self.levels) else self.levels[course - 1]

    def rates_pass(self, result, count, spec):
        if not result or result["total"] != count or result["passed"] < spec.overall * count:
            return False
        if self.starts:
            starts = result.get("starts")
            if not isinstance(starts, dict) or set(starts) != set(self.starts):
                return False
            per_start, remainder = divmod(count, len(self.starts))
            for row in starts.values():
                if not isinstance(row, (tuple, list)) or len(row) != 2:
                    return False
                p, n = row
                if (type(p) is not int or type(n) is not int or n <= 0
                        or not per_start <= n <= per_start + bool(remainder)
                        or not spec.overall * n <= p <= n):
                    return False
            if (sum(n for _, n in starts.values()) != count
                    or sum(p for p, _ in starts.values()) != result["passed"]):
                return False
        groups = result["groups"]
        return (set(groups) == set(self.groups) and sum(g[0] for g in groups.values()) == result["passed"]
                and all(n * len(self.groups) == count and spec.direction * n <= p <= n
                        for p, n in groups.values()))

    def rewards(self, state, *, completed, error, speed, efficiency, stability):
        """Every Academy skill uses its current practice tolerance and the same payoff."""
        from academy_rewards import rewards
        level = state["level"]
        if type(level) is not int or not 1 <= level <= len(self.levels):
            raise ValueError("Invalid reward level")
        slope = 1 + (level - 1) / (len(self.levels) - 1)
        return rewards(completed, error, speed, efficiency, stability,
                       radius=state["practiceRadius"], slope=slope)

    def passes(self, result, count, spec, time_budget):
        """The same bar applies to development, examinations and retention."""
        if not self.rates_pass(result, count, spec):
            return False
        # Passed counts the intersection. Separate totals are also required
        # so an older completion-only report cannot qualify a candidate.
        evidence = result.get("proficiency")
        if (not isinstance(evidence, dict) or set(evidence) != set(COMPONENTS)
                or not all(type(n) is int and result["passed"] <= n <= count for n in evidence.values())
                or max(evidence.values()) > evidence["completion"]):
            return False
        values = (result.get("miss"), result.get("p95"), result.get("seconds"), time_budget)
        if not all(type(v) in (int, float) and isfinite(v) and v >= 0 for v in values):
            return False
        median, tail, elapsed, budget = values
        if spec.radius <= 2 and not (type(result.get("worst")) in (float, int)
                                     and tail <= result["worst"] <= spec.radius):
            return False
        return median <= spec.accuracy and median <= tail <= spec.tail and 0 < elapsed <= budget

    def graduation_passes(self, result, count):
        return self.passes(result, count, self.levels[-1], result.get("timeBudget"))

    def practice_credit(self, state, result):
        """Count successful attempts only from batches meeting today's precision bar."""
        if (not result["passed"] or not result["miss"] <= state["practiceAccuracy"]
                or not result["p95"] <= state["practiceTail"]):
            return 0
        return result["passed"]

    def can_advance(self, state, development, reference, blind, exams, dev_count, exam_count):
        """Recheck the recorded evidence before issuing a skill certificate."""
        if correcting(state):
            return False
        level = state["level"]
        spec = self.levels[level - 1]
        checks = state["retention"]
        if level == len(self.levels):
            random_tests = state.get("graduation", [])
            if (len(random_tests) != len(self.exams)
                    or len({row.get("seed") for row in random_tests if row.get("seed")}) != len(self.exams)
                    or not all(self.graduation_passes(row, exam_count) for row in random_tests)):
                return False
        if self.deadline is None:
            if not self.rates_pass(reference, dev_count, self.levels[0]):
                return False
            budget = reference["seconds"] * spec.time_limit
        else:
            budget = self.deadline
            if any(row.get("timeBudget") != budget for row in
                   [development, *exams, *checks, *state["graduation"]]):
                return False
        if (state["successes"] < spec.needed or len(exams) != len(self.exams)
                or dev_count < 300 or exam_count < 600
                or blind["total"] != dev_count or blind["passed"] >= dev_count / 10
                or not self.passes(development, dev_count, spec, budget)
                or [row["level"] for row in checks] != list(range(1, level))
                or [row["level"] for row in state["cleared"] if row["level"] < level] != list(range(1, level))):
            return False
        return (all(self.passes(row, exam_count, spec, row.get("timeBudget")) for row in exams)
                and all(row["qualified"] and self.passes(
                    row, dev_count, self.retention_standard(level, row["level"]), row.get("timeBudget"))
                    for row in checks))


DRIVING = (
    Standard("Controlled stops", "Approach a fixed target from three directions.",
             170, 100, 1.10, None, 65, 600, 135),
    Standard("Speed and turning", "Recover from sideways motion and steer from faster starts.",
             115, 85, 1.10, .8, 45, 1200, 100),
    Standard("Momentum and redirects", "Adjust to moving targets while carrying speed and spin.",
             78, 55, 1.08, .55, 25, 1800, 67),
    Standard("Precision at speed", "Brake accurately from starts approaching the 2,300 unit/s speed cap.",
             48, 30, 1.05, .33, 10, 2400, 40),
    Standard("Fine braking", "Control the final approach and settle with very little residual movement.",
             24, 13, 1.045, .26, 1, 3600, 18, 8, .98, .95),
    Standard("Center accuracy", "Stop on center after sharp turns, high speed and late changes of target.",
             12, 5, 1.04, .20, -3, 4800, 8, 2, .98, .95),
    Standard("Two-unit precision", "Reach 98% in each direction within two units, including earlier courses.",
             2, 1.6, 1.03, .13, .12, 6000, 1.95, 2, FINAL_RATE, FINAL_RATE),
)
GROUND = Skill("Ground driving", "game units", ("straight", "turn", "reverse"),
               ("standard", "high speed", "changed target"), DRIVING)


def lesson(level=1, cleared=(), standards=DRIVING):
    if not 1 <= level <= len(standards):
        raise ValueError("Invalid curriculum level")
    target = standards[level - 1]
    state = dict(level=level, levels=len(standards), name=target.name, description=target.description,
                 radius=target.radius, accuracy=target.accuracy, timeLimit=target.time_limit,
                 allowance=target.allowance, cleared=list(cleared), retention=[], tail=target.tail,
                 maxSpeed=target.max_speed, overall=target.overall, direction=target.direction,
                 successes=0, needed=target.needed, graduation=[])
    tighten(state, 0, standards)
    return state


def tighten(state, passes, standards=DRIVING):
    """One increment per successful attempt, shared at the next parallel reset.

    Practice can never get easier after a failure. Stop at the exam standard,
    then require an independent demonstration before moving to the next level.
    """
    if type(passes) is not int or passes < 0:
        raise ValueError("Invalid number of completed stops")
    state["successes"] += passes
    progress = min(1., state["successes"] / state["needed"]) if state["needed"] else 1.
    before = standards[max(0, state["level"] - 2)]
    target = standards[state["level"] - 1]
    start_radius = before.radius if state["level"] > 1 else target.radius * 1.4
    state["practiceRadius"] = target.radius + (start_radius - target.radius) * (1 - progress)
    for name, attr in (("practiceSpeed", "max_speed"), ("practiceTail", "tail"),
                       ("practiceAccuracy", "accuracy")):
        final = getattr(target, attr)
        state[name] = None if final is None else final + (getattr(before, attr) - final) * (1 - progress)
    state["practiceAllowance"] = None
    if target.allowance is not None:
        start = before.allowance if before.allowance is not None else 1.6
        state["practiceAllowance"] = target.allowance + (start - target.allowance) * (1 - progress)


def correcting(stage):
    """The live training gate is independent of the last exam shown on screen."""
    correction = stage.get("correction")
    return correction if correction and correction["active"] else None


def note_retest(stage, row, generation, target=96):
    """Count distinct attempts at a final-standard retest, never dashboard snapshots."""
    if stage["level"] != stage["levels"] or correcting(stage):
        return
    level = row["level"]
    last = stage.get("retestMiss")
    if row["qualified"]:
        # Passing level one en route to level two must not erase a level-two miss.
        if last and last["level"] == level:
            stage.pop("retestMiss")
        return
    if not last or last["level"] != level:
        stage["retestMiss"] = dict(level=level, generation=generation)
        return
    if generation <= last["generation"]:
        return
    stage.pop("retestMiss")
    stage["correction"] = dict(active=True, level=level, name=row["name"], misses=2,
                               startedGeneration=generation, trigger=dict(row),
                               practice=0, focused=0, target=target, checks=0,
                               changed=False, checking=False)


def practice_progress(stage, count, focused):
    correction = correcting(stage)
    if correction:
        correction["practice"] += count
        correction["focused"] += focused


def readiness_due(stage):
    correction = correcting(stage)
    if not correction or not correction["changed"]:
        return False
    return (correction["focused"] >= correction["target"]
            and correction["practice"] - correction["focused"] >= correction["target"])


def record_readiness(stage, result, generation):
    """A fresh assessment can release the practice gate but earns no exam credit."""
    correction = correcting(stage)
    if (not readiness_due(stage) or result["total"] != 300
            or generation <= correction.get("checkedGeneration", correction["startedGeneration"])):
        raise ValueError("Readiness requires fresh mixed practice and a new candidate")
    correction.update(active=not result["qualified"], result=dict(result), checkedGeneration=generation,
                      checks=correction["checks"] + 1, checking=False, changed=False)
    if correction["active"]:
        correction.update(practice=0, focused=0)


def remember_exam(report, skill):
    """Keep one display-only score sheet independent of the live qualification gates."""
    stage = report["curriculum"]
    if not report["exams"]:
        return
    if report.get("phase") != "exam" and "lastExam" in report:
        return  # A rolled-back update can still carry the previous generation's scores.

    def marks(rows):
        return [{k: v for k, v in row.items() if k != "seed"} for row in rows]

    report["lastExam"] = dict(skill=skill, generation=report["generation"],
                              exams=marks(report["exams"]), retention=marks(stage["retention"]),
                              graduation=marks(stage.get("graduation", [])),
                              **{k: stage[k] for k in ("level", "overall", "direction", "accuracy", "tail", "radius")})


def completed(state, generation, exams):
    return dict(level=state["level"], name=state["name"], generation=generation,
                radius=state["radius"], maxSpeed=state["maxSpeed"],
                miss=max(s["miss"] for s in exams), p95=max(s["p95"] for s in exams),
                passed=sum(s["passed"] for s in exams), total=sum(s["total"] for s in exams))
