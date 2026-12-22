"""Practice guidance. Verify every example with the same checks used in exams."""
from collections import deque

import numpy as np

from academy_rewards import proficiency

UPDATES = 16


def _measure(skill, state, trials):
    errors = np.array([t["error"] for t in trials])
    times = np.array([t["seconds"] for t in trials])
    if (not np.isfinite(times).all() or np.any(times <= 0)
            or not np.isfinite(errors).all() or np.any(errors < 0)):
        raise ValueError("Invalid mechanics measurement")
    success = np.array([t["success"] for t in trials], dtype=bool)
    efficiency = np.array([t["efficiency"] for t in trials])
    stability = np.array([t["stability"] for t in trials])
    # At the final level require 15 units of travel per boost point and
    # limit reversals to half the measured rotation. Sustained spins qualify.
    minimum = .25 + .25 * (state["level"] - 1) / (len(skill.levels) - 1)
    passed, counts = proficiency(success, precision=errors <= state["practiceRadius"],
                                 speed=times <= skill.deadline, efficiency=efficiency >= minimum,
                                 stability=stability >= minimum)
    # The event validator has already required the correct timing, including
    # any deliberate delay or follow-through. Reserve 3 of 15 points for pace.
    speed = .8 + .2 * np.maximum(0., 1 - times / skill.deadline)
    rewards = skill.rewards(state, completed=passed, error=errors, speed=speed,
                            efficiency=efficiency, stability=stability)
    # A helpful spawn alone does not earn even partial precision points.
    inactive = ~success & np.array([row["progress"] <= 0 for row in trials])
    for values in rewards.components.values():
        values[inactive] = 0.
    n = len(passed)
    groups = {k: [int(passed[i::3].sum()), len(passed[i::3])] for i, k in enumerate(skill.groups)}
    result = dict(passed=int(passed.sum()), total=n, groups=groups, proficiency=counts, timeBudget=skill.deadline,
                  seconds=None, miss=None, p95=None, worst=None)
    if passed.any():
        result.update(seconds=float(np.median(times[passed])), miss=float(np.median(errors[passed])),
                      p95=float(np.percentile(errors[passed], 95)), worst=float(errors[passed].max()))
    return result, rewards, passed


def measures(skill, state, trials):
    result, rewards, _ = _measure(skill, state, trials)
    return result, rewards


def _correction(first, second, advantage):
    """Teach only the changed decision, never the rest of a failed trajectory."""
    size = min(len(first["actions"]), len(second["actions"]))
    changed = np.flatnonzero(np.any(first["actions"][:size] != second["actions"][:size], axis=1))
    if not len(changed):
        return None
    i = changed[0]
    if not np.array_equal(first["states"][i], second["states"][i]):
        return None
    winner = second if advantage > 0 else first
    axes = first["actions"][i] != second["actions"][i]
    if axes.sum() != 1:
        return None
    row = {k: winner[k][i:i+1].copy() for k in ("states", "actions")}
    # Ignore the seven untested controls in cross entropy.
    row["actions"][0, ~axes] = -100
    return row, .025 * abs(advantage)


def improvement(first, second, gain):
    if first["success"] and second["success"]:
        # Both finished the maneuver. Demand better aim and better reward.
        return gain if gain * (first["error"] - second["error"]) > 0 else 0.
    return second["progress"] - first["progress"]


class PracticeMemory:
    """A small in-memory queue for one level. No assessments or saved replay data."""

    def __init__(self):
        self.recent = deque(maxlen=48)
        self.history = deque(maxlen=30)

    def examples(self, skill, stage, trials, retries, demos):
        result, original, original_ok = _measure(skill, stage, trials)
        _, changed, retry_ok = _measure(skill, stage, retries)
        report, instructor, eligible = _measure(skill, stage, demos)
        gain = changed.total - original.total
        verified, corrections = [], []
        for i, (first, second, demo) in enumerate(zip(trials, retries, demos, strict=True)):
            # Keep at most one verified trajectory from each start. A good
            # student play can beat the instructor and supply its own target.
            candidates = []
            if eligible[i]:
                candidates.append((instructor.total[i], demo))
            if original_ok[i] and gain[i] < 0:
                candidates.append((original.total[i], first))
            if retry_ok[i] and gain[i] > 0:
                candidates.append((changed.total[i], second))
            if candidates:
                quality, row = max(candidates, key=lambda pair: pair[0])
                verified.append((row, .1 + float(quality)))
            else:
                delta = improvement(first, second, gain[i])
                hint = _correction(first, second, delta) if delta else None
                corrections.append(hint or demo.get("hint"))

        # Precision tightens during a level. Drop a previously good example
        # as soon as it falls outside today's tolerance.
        self.recent = deque(((r, w) for r, w in self.recent if r["error"] <= stage["practiceRadius"]),
                            maxlen=self.recent.maxlen)
        examples = verified + [c for c in corrections if c is not None]
        if examples:
            examples.extend((r, .25*w) for r, w in self.recent)
        self.recent.extend(verified)
        while sum(len(r["states"]) for r, _ in self.recent) > 8192:
            self.recent.popleft()

        # Normalizing the sampling distribution alone would turn a lone
        # partial hint into 16 full optimizer steps. Bound its influence.
        evidence = len(verified)
        steps = min(UPDATES, 2 * evidence) if evidence else int(bool(examples))
        self.history.append(dict(starts=len(trials), passed=report["passed"],
                                 completed=report["proficiency"]["completion"],
                                 alternatives=sum(d["proposals"]-1 for d in demos),
                                 rescued=sum(bool(ok) and d["proposals"] > 1
                                             for d, ok in zip(demos, eligible)),
                                 verified=evidence))
        guidance = {key: sum(row[key] for row in self.history) for key in self.history[0]}
        guidance["window"] = len(self.history)
        return result, original, int((gain > 0).sum()), examples, steps, guidance
