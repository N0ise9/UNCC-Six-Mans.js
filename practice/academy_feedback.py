"""Practice guidance. Verify every example with the same checks used in exams."""
from collections import deque

import numpy as np

from academy_ball import LIVE_GOALS
from academy_rewards import learning_values, proficiency, training_focus
from neural_features import OBJECTIVES, V4_WIDTH, V5_WIDTH

UPDATES = 16


# These episodes keep every car running until the ball crosses the line.
# Unlike a bump or a pass, the only permitted finish is the initial strike.
_STRIKES = frozenset(OBJECTIVES[key] for key in LIVE_GOALS if key != "air_bump")


def direct_instructor(row, *, allow_missing=False):
    """Only accept verified direct teacher paths, including later variants."""
    attempts = row.get("proposals", 1 if allow_missing else None)
    if type(attempts) is not int or attempts < 1:
        return False
    origin = row.get("instructorAttempt")
    if origin is None:
        return attempts == 1  # Historical single-proposal examples.
    return type(origin) is int and origin == attempts


def decision_count(row, roles=1):
    """Count actions through the strike, preserving the entire observed flight."""
    n = len(row["actions"]) // roles
    if n < 2 or roles != 1:
        return n
    states = row["states"]
    objective = tuple(np.flatnonzero(states[0, V4_WIDTH:V5_WIDTH]) + V4_WIDTH)
    if objective not in _STRIKES:
        return n
    # A touch is visible in the *next* observation. The command on the
    # preceding row is part of the shot and must remain in the example.
    contacts = np.flatnonzero(states[:, 8])
    return int(contacts[0]) if len(contacts) and contacts[0] else n


def training_windows(examples):
    """Keep the full weight per play without copying post-impact inputs."""
    windows = []
    for row, gain in examples:
        n = decision_count(row)
        if n < len(row["actions"]):
            row = dict(row, states=row["states"][:n], actions=row["actions"][:n])
        windows.append((row, gain))
    return windows


def _minimum(skill, state):
    return .25 + .25 * (state["level"] - 1) / (len(skill.levels) - 1)


def requirements(skill, state, errors, times, efficiency, stability):
    """Use identical thresholds for batch scoring and individual practice clips."""
    # At the final level require 15 units of travel per boost point and
    # limit reversals to half the measured rotation. Sustained spins qualify.
    minimum = _minimum(skill, state)
    return dict(precision=errors <= state["practiceRadius"], speed=times <= skill.deadline,
                efficiency=efficiency >= minimum, stability=stability >= minimum)


def _measure(skill, state, trials):
    errors = np.array([t["error"] for t in trials])
    times = np.array([t["seconds"] for t in trials])
    if (not np.isfinite(times).all() or np.any(times <= 0)
            or not np.isfinite(errors).all() or np.any(errors < 0)):
        raise ValueError("Invalid mechanics measurement")
    success = np.array([t["success"] for t in trials], dtype=bool)
    efficiency = np.array([t["efficiency"] for t in trials])
    stability = np.array([t["stability"] for t in trials])
    passed, counts = proficiency(success, **requirements(skill, state, errors, times, efficiency, stability))
    # The event validator has already required the correct timing, including
    # any deliberate delay or follow-through. Reserve 3 of 15 points for pace.
    speed = .8 + .2 * np.maximum(0., 1 - times / skill.deadline)
    rewards = skill.rewards(state, completed=passed, error=errors, speed=speed,
                            efficiency=efficiency, stability=stability)
    # A helpful spawn alone does not earn even partial precision points.
    inactive = ~success & np.array([row["progress"] <= 0 for row in trials])
    for values in rewards.components.values():
        values[inactive] = 0.
    # A finite placeholder error must not buy precision points for a setup
    # touch or neutral jump. Keep real turn measurements and carry progress.
    for i, row in enumerate(trials):
        if row.get("precisionObserved") is False:
            rewards.components["precision"][i] = 0.
    n = len(passed)
    groups = {k: [int(passed[i::3].sum()), len(passed[i::3])] for i, k in enumerate(skill.groups)}
    result = dict(passed=int(passed.sum()), total=n, groups=groups, proficiency=counts, timeBudget=skill.deadline,
                  seconds=None, miss=None, p95=None, worst=None)
    # Partial practice records still have measurable rewards. Never infer a
    # start from the row number. Qualification requires complete evidence.
    if skill.starts and all(t.get("start") in skill.starts for t in trials):
        result["starts"] = {key: [0, 0] for key in skill.starts}
        for trial, ok in zip(trials, passed):
            row = result["starts"][trial["start"]]
            row[0] += int(ok)
            row[1] += 1
    if passed.any():
        result.update(seconds=float(np.median(times[passed])), miss=float(np.median(errors[passed])),
                      p95=float(np.percentile(errors[passed], 95)), worst=float(errors[passed].max()))
    return result, rewards, passed


def measures(skill, state, trials):
    result, rewards, _ = _measure(skill, state, trials)
    return result, rewards


def _correction(first, second, advantage):
    """Teach only the changed decision, never the rest of a failed trajectory."""
    size = min(decision_count(first), decision_count(second))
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


def improvement(first, second, skill, stage, focus=None):
    """Compare two misses for one control correction, never a full example."""
    if not (first["success"] and second["success"]):
        # A failed maneuver cannot win by conserving fuel or ending early.
        progress = second["progress"] - first["progress"]
        return progress if abs(progress) > .0001 else 0.
    # Both executed the maneuver. Speed and stability earn zero raw points
    # on misses, so use observed quantities. Ignore tiny collision noise.
    radius, minimum = stage["practiceRadius"], _minimum(skill, stage)
    def margins(row):
        return dict(precision=1. - row["error"] / radius, speed=1. - row["seconds"] / skill.deadline,
                    efficiency=row["efficiency"] - minimum, stability=row["stability"] - minimum)
    a, b = margins(first), margins(second)
    changes = {key: b[key] - a[key] for key in a}
    # Require an unambiguous improvement. A lost threshold disqualifies
    # the change even when the numerical difference is tiny.
    better = any(x > .0001 for x in changes.values())
    worse = any(x < -.0001 for x in changes.values())
    if better == worse or (better and any(b[k] < 0 <= a[k] for k in a)) or (
            worse and any(a[k] < 0 <= b[k] for k in a)):
        return 0.
    return sum((focus[k] if focus else .2) * max(-1., min(1., delta))
               for k, delta in changes.items() if abs(delta) > .0001)


def speed_dodges(examples):
    """Give jump and pitch timing a second look on verified sprint examples."""
    for row, gain in examples:
        # Partial corrections lack a verified trajectory. Never build a
        # sequence from them, or treat a held jump as a second press.
        if not row.get("success"):
            continue
        actions = row["actions"]
        presses = np.flatnonzero(actions[:, 5] == 1)
        if len(presses) != 2:
            continue
        start, flip = presses
        if flip != start + 2 or actions[start, 2] != 1 or actions[flip, 2] != 0:
            continue
        # Include waiting, takeoff, release, forward dodge and recovery.
        # No extra votes for steering, boost or the other four controls.
        window = slice(max(0, start - 2), flip + 3)
        target = np.full_like(actions[window], -100)
        target[:, [2, 5]] = actions[window][:, [2, 5]]
        yield dict(states=row["states"][window], actions=target), .35 * gain


class PracticeMemory:
    """A small in-memory queue for one level. No assessments or saved replay data."""

    def __init__(self, focus=None):
        self.recent = deque(maxlen=48)
        self.history = deque(maxlen=30)
        self.races = deque(maxlen=8)
        self.transfer = deque(maxlen=4)
        self.repairs = deque(maxlen=8)
        self.focus = focus

    def examples(self, skill, stage, trials, retries, demos, *, targeted=()):
        # Briefly revisit verified fixes to fresh misses in a stalled group.
        # Rehearsals never become additional wins, attempts or exam evidence.
        active = {i % 3 for i in targeted}
        self.repairs = deque(((age+1, group, row) for age, group, row in self.repairs
                              if age < 12 and group in active
                              and row["error"] <= stage["practiceRadius"]), maxlen=8)
        self.races = deque(((age+1, error, hint) for age, error, hint in self.races
                            if age < 15 and error <= stage["practiceRadius"]), maxlen=8)
        result, original, original_ok = _measure(skill, stage, trials)
        _, changed, retry_ok = _measure(skill, stage, retries)
        report, instructor, eligible = _measure(skill, stage, demos)
        # If good demonstrations repeatedly fail to transfer after the
        # practice quota, spend a small extra share on the actual point
        # of divergence. Use only fresh practice, never assessment data.
        n = len(trials)
        self.transfer.append(report["passed"] >= .8*n and report["passed"] - result["passed"] >= .05*n)
        refocus = (stage.get("successes", 0) >= stage.get("needed", 1)
                   and len(self.transfer) == self.transfer.maxlen and all(self.transfer))
        self.focus = training_focus(original, self.focus, mechanics=True)
        base, alternate, teacher = [learning_values(outcome, self.focus, mechanics=True)
                                    for outcome in (original, changed, instructor)]
        verified, corrections = [], []
        for i, (first, second, demo) in enumerate(zip(trials, retries, demos, strict=True)):
            aim_hint = demo.pop("aimHint", None)
            # Keep at most one verified trajectory from each start. A good
            # student play can beat the instructor and supply its own target.
            candidates = []
            if eligible[i]:
                candidates.append((teacher[i], demo))
            if original_ok[i]:
                candidates.append((base[i], first))
            if retry_ok[i]:
                candidates.append((alternate[i], second))
            if candidates:
                quality, row = max(candidates, key=lambda pair: pair[0])
                # Give more sample weight to verified improvements over
                # Norm's original play, especially repairs of outright misses.
                repair = min(.5, max(0., float(quality - base[i])))
                verified.append((row, .1 + float(quality) + repair))
                if i in targeted and not original_ok[i] and len(row["states"]) <= 512:
                    self.repairs.append((0, i % 3, row))
                # Retries perturb one control on the original start. Give
                # that decision a separate, bounded share of this update
                # when it wins. Never rehearse the extra hint or count it
                # as another verified play.
                if row is second and repair > .0001:
                    corrections.append(_correction(first, second, repair))
                elif aim_hint and eligible[i] and not original_ok[i]:
                    corrections.append(aim_hint)
                elif row is demo and demo.get("earlierBoost") and not first["success"] and repair > .0001:
                    # Only teach the first differing input at an identical
                    # observation. The rest of the new trajectory has diverged.
                    hint = _correction(first, demo, repair)
                    if hint and hint[0]["actions"][0, 6] == 1:
                        self.races.append((0, demo["error"], hint))
                elif refocus and row is demo and not original_ok[i] and repair > .0001:
                    # A full play spreads its weight across all controls
                    # and frames. Revisit at most one matched correction,
                    # excluding the flight and ambiguous multi-axis changes.
                    corrections.append(_correction(first, demo, repair))
            else:
                delta = improvement(first, second, skill, stage, self.focus)
                hint = _correction(first, second, delta) if delta else None
                corrections.append(hint or demo.get("hint"))

        # Precision tightens during a level. Drop a previously good example
        # as soon as it falls outside today's tolerance.
        self.recent = deque(((r, w) for r, w in self.recent if r["error"] <= stage["practiceRadius"]),
                            maxlen=self.recent.maxlen)
        examples = verified + [c for c in corrections if c is not None]
        if examples:
            examples.extend((r, .25*w) for r, w in self.recent)
        if verified:
            # A boost decision gets diluted among ~20 frames and eight controls.
            # Rehearse briefly alongside fresh wins, never as stand-alone evidence.
            examples.extend((r, w * .9**age) for age, _, (r, w) in self.races)
            if self.repairs:
                # Cap extra mass even on sparse batches. No repair may drive
                # an update on its own or override the original batch score.
                cap = min(.5, .15 * sum(w for _, w in verified) / len(self.repairs))
                examples.extend((row, cap * .9**age) for age, _, row in self.repairs)
        self.recent.extend(verified)
        while sum(len(r["states"]) for r, _ in self.recent) > 8192:
            self.recent.popleft()

        # Normalizing the sampling distribution alone would turn a lone
        # partial hint into 16 full optimizer steps. Bound its influence.
        evidence = len(verified)
        steps = min(UPDATES, 2 * evidence) if evidence else int(bool(examples))
        self.history.append(dict(starts=len(trials), passed=report["passed"],
                                 completed=report["proficiency"]["completion"],
                                 precise=report["proficiency"]["precision"],
                                 learnerCompleted=result["proficiency"]["completion"],
                                 learnerPrecise=result["proficiency"]["precision"],
                                 alternatives=sum(d["proposals"]-1 for d in demos),
                                 rescued=sum(bool(ok) and d["proposals"] > 1
                                             for d, ok in zip(demos, eligible)),
                                 verified=evidence))
        guidance = {key: sum(row[key] for row in self.history) for key in self.history[0]}
        guidance["window"] = len(self.history)
        if targeted:
            guidance["repairCount"] = len(self.repairs) if verified else 0
        return result, original, int((changed.total > original.total).sum()), examples, steps, guidance
