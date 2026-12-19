"""Version 4 promotion policy for one mode. No tuning on intermediate outcomes."""
from neural_trials import MIN_SEEDS, MIN_SKILL_TRIALS, SKILLS, paired_matches, paired_skills


RIVALS = ("aggressive", "defensive")
# Two predeclared opportunities for a positive sign test. Splitting the
# per-mode error budget bounds it at 5% even though the second look pools
# both rounds. Testing at .05 twice would spend more than that budget.
FIRST, POOLED, BORDERLINE = .02, .03, .20
GAMES_PER_MODE = MIN_SEEDS * (len(RIVALS) * 4 + 2)


def _points(stats):
    return sum(r["pointsAfter"] - r["pointsBefore"] for r in stats["opponents"].values())


def _guardrails(stats):
    reasons = []
    if _points(stats) <= 0:
        reasons.append("No overall match gain")
    opponents = stats["opponents"]
    if opponents["direct"]["pointsAfter"] < opponents["direct"]["pointsBefore"]:
        reasons.append("Head-to-head loss")
    for name in RIVALS:
        row = opponents[name]
        if row["pointsBefore"] - row["pointsAfter"] > row["pairs"] / 8:
            reasons.append(f"Regression against {name}")
    # Allow narrower wins and a bad scoreline. Guard against a broad decline
    # of more than a quarter goal per game across the whole comparison.
    goals = sum(r["goalDiffAfter"] - r["goalDiffBefore"] for r in opponents.values())
    if goals < -.25 * sum(2 * r["pairs"] for r in opponents.values()):
        reasons.append("Overall goal difference fell sharply")
    return reasons


def _deficits(drills):
    # Equal weight per skill even if some received twice as many trials.
    return {k: (r["before"] - r["after"]) * MIN_SKILL_TRIALS / r["trials"]
            for k, r in drills.items() if r["before"] > r["after"]}


def plan(matches, skills):
    """Decide the entire follow-up from the first round only."""
    if (set(matches) != {*RIVALS, "direct"} or set(skills) != set(SKILLS)
            or any(len(rows) != MIN_SEEDS for rows in matches.values())
            or any(len(rows) != MIN_SKILL_TRIALS for rows in skills.values())):
        raise ValueError("Incomplete initial assessment")
    stats = paired_matches(matches)
    more = FIRST < stats["p"] <= BORDERLINE and not _guardrails(stats)
    drops = _deficits(paired_skills(skills))
    tasks = [name for name, deficit in drops.items() if deficit > 2 or sum(drops.values()) > 6]
    return more, tasks


def decide(matches, skills):
    """Require exactly the scheduled evidence. A poor retest never earns another retry."""
    more, tasks = plan({k: v[:MIN_SEEDS] for k, v in matches.items()},
                       {k: v[:MIN_SKILL_TRIALS] for k, v in skills.items()})
    if (any(len(v) != MIN_SEEDS * (1 + more) for v in matches.values())
            or any(len(v) != MIN_SKILL_TRIALS * (1 + (k in tasks)) for k, v in skills.items())):
        raise ValueError("Incomplete or unexpected confirmation trials")
    stats = paired_matches(matches)
    reasons = _guardrails(stats)
    if stats["p"] > (POOLED if more else FIRST):
        reasons.append("Insufficient evidence of improvement")
    if more and _points(paired_matches({k: v[MIN_SEEDS:] for k, v in matches.items()})) <= 0:
        reasons.append("No gain in confirmation")
    drills = paired_skills(skills)
    drops = _deficits(drills)
    reasons.extend(f"Regression in {name}" for name, gap in drops.items() if gap > 2)
    if sum(drops.values()) > 6:
        reasons.append("Multiple skill declines")
    return dict(stats, accepted=not reasons, reasons=reasons, skills=drills, retested=tasks,
                tolerated=[k for k, v in drops.items() if v <= 2], extraMatches=GAMES_PER_MODE if more else 0)
