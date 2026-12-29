"""Persistent skill leaders from complete candidate games against fixed Nexto.

Use only the first round, so a driver that earns a longer test receives no
extra attempts. Preserve each winning policy once even if it holds many titles.
"""
from collections import Counter
from copy import deepcopy
from fractions import Fraction

from match_regulation import SECONDS
from match_rollout import MOTOR_HZ


MODES = ("1", "2", "3")
SKILLS = ("kickoffs", "defense", "attack", "shots", "control", "finishing")
FIELDS = ("kickoffWins", "kickoffAttempts", "trackedShots", "shotGoals",
          "ourPossessions", "theirPossessions")
REGULATION = SECONDS*MOTOR_HZ


def evidence(game):
    """A small count vector only, after the regulation score has been verified."""
    stats = game["finalStats"]
    return tuple(stats[k] for k in FIELDS) + (game["regulation"]["overtimeTicks"],)


def _counters(score, data):
    if (len(data) != len(FIELDS)+1 or any(type(n) is not int or n < 0 for n in data)
            or data[0] > data[1] or data[3] > min(data[2], score[0]) or data[-1] > REGULATION):
        raise ValueError("Invalid skill record evidence")
    return Counter(**dict(zip(FIELDS, data[:-1], strict=True)), scored=score[0],
                   allowed=score[1], ticks=REGULATION+data[-1])


def _measure(rows):
    # Require genuine opportunities on both groups of fresh mirrored starts.
    totals = sum(rows, Counter())
    pace = Fraction(REGULATION, totals["ticks"])
    values = {"defense": totals["allowed"]*pace}
    if totals["scored"]:
        values["attack"] = totals["scored"]*pace
    if totals["trackedShots"] >= 2:
        values["shots"] = totals["trackedShots"]*pace
    if totals["kickoffAttempts"] >= 16 and totals["kickoffWins"] >= 2:
        values["kickoffs"] = Fraction(100*totals["kickoffWins"], totals["kickoffAttempts"])
    possessions = totals["ourPossessions"]+totals["theirPossessions"]
    if possessions >= 20 and totals["ourPossessions"] >= 2:
        values["control"] = Fraction(100*totals["ourPossessions"], possessions)
    if totals["trackedShots"] >= 8 and totals["shotGoals"]:
        values["finishing"] = Fraction(100*totals["shotGoals"], totals["trackedShots"])
    return values


class Records:
    def __init__(self, saved=None):
        self.best = {mode: {} for mode in MODES}
        self.drivers = {}
        if saved is None:
            return
        self.best, self.drivers = saved["best"], saved["drivers"]
        if saved["version"] != 1 or set(self.best) != set(MODES):
            raise ValueError("Invalid league record format")
        for group in self.best.values():
            for skill, (update, num, den) in group.items():
                if (skill not in SKILLS or any(type(v) is not int for v in (update, num, den))
                        or update < 0 or num < 0 or den <= 0
                        or skill in ("kickoffs", "control", "finishing") and num > 100*den):
                    raise ValueError("Invalid skill record")
        if (set(self.drivers) != self._holders()
                or any(snapshot["update"] != k for k, snapshot in self.drivers.items())):
            raise ValueError("Missing or mismatched record holder")

    def _holders(self):
        return {row[0] for group in self.best.values() for row in group.values()}

    @property
    def snapshots(self):
        return [self.drivers[k] for k in sorted(self.drivers)]

    def state(self):
        return dict(version=1, best=self.best, drivers=self.drivers)

    def report(self):
        return {mode: {skill: dict(update=k, games=8, value=round(a/b, 4))
                       for skill, (k, a, b) in group.items()} for mode, group in self.best.items()}

    def consider(self, test):
        """Settle a record only once a complete, validated exam closes."""
        from league_exam import _plan
        if test["done"] is not True:
            raise ValueError("Incomplete assessment cannot set records")
        counts = test.get("evidence", {})
        if not counts:
            return
        plan = _plan(test["seed"])
        update = test["candidate"]["update"]
        for mode in MODES:
            ids = [i for i, (m, _, _, name) in enumerate(plan)
                   if str(m) == mode and name == "candidateNexto"]
            # A legacy test may resume without counts for its early games.
            # Do not invent values, assume zero, or substitute extra rounds.
            if len(ids) != 8 or any(i not in counts for i in ids):
                continue
            rows = [_counters(test["scores"][i], counts[i]) for i in ids]
            # Each half contains two distinct starts played on both colors.
            left, right, all_eight = _measure(rows[:4]), _measure(rows[4:]), _measure(rows)
            best = self.best[mode]
            for skill in SKILLS:
                if skill not in left or skill not in right:
                    continue
                new = all_eight[skill]
                if skill in best:
                    _, num, den = best[skill]
                    old = Fraction(num, den)
                    if skill == "defense":
                        if new >= old or max(left[skill], right[skill]) > old:
                            continue
                    elif new <= old or min(left[skill], right[skill]) < old:
                        continue
                best[skill] = (update, new.numerator, new.denominator)
        leaders = self._holders()
        if update in leaders and update not in self.drivers:
            self.drivers[update] = deepcopy(test["candidate"])
        self.drivers = {k: self.drivers[k] for k in leaders}
