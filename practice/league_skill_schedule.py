"""Allocate a fixed practice budget using training outcomes only."""
from collections import deque
from random import Random


SKILLS = ("defense", "recovery", "boost", "powerslide", "aerial", "attack")
DEFENSE = ("controlled", "emergency", "rebound", "miss")
STARTS, COPIES, MAX_SLOTS = 16, 4, 5
INITIAL = dict(zip(SKILLS, (5, 2, 2, 4, 2, 1), strict=True))
# One batch per twelve training games. Two adjacent windows span 1,536 games.
WINDOW = 64


def _count(n):
    return type(n) is int and n >= 0


def _results(rows, batches, slots=None):
    if not isinstance(rows, dict) or rows.keys() != set(SKILLS):
        raise ValueError("Missing practice skills")
    result = {}
    for skill, pair in rows.items():
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Expected trials and successes")
        trials, hits = pair
        if (not _count(trials) or not _count(hits) or hits > trials or trials % COPIES
                or not batches*COPIES <= trials <= batches*COPIES*MAX_SLOTS
                or (slots is not None and trials != slots[skill]*COPIES)):
            raise ValueError("Invalid practice counts")
        result[skill] = trials, hits
    if sum(n for n, _ in result.values()) != batches*COPIES*STARTS:
        raise ValueError("Incomplete practice batch")
    return result


def _defense(row, totals):
    if (not isinstance(row, dict) or row.keys() != set(DEFENSE)
            or not all(map(_count, row.values()))
            or (sum(row.values()), row["controlled"]) != totals["defense"]):
        raise ValueError("Inconsistent defensive outcomes")
    return dict(row)


def _sum(rows, skill):
    return sum(r[skill][0] for r in rows), sum(r[skill][1] for r in rows)


def _rate(rows, skill):
    trials, hits = _sum(rows, skill)
    return hits/trials if trials else None


def _weights(rate, trend):
    # Favor misses where there is already some evidence of a solution.
    # Below 8% success taper the extra work instead of crowding out skills
    # that can improve. Reduce it gradually as progress accelerates.
    difficulty = (1.-rate)*min(1., rate/.08)
    progress = min(.75, 3.*max(0., trend or 0.))
    return .12+difficulty*(1.-progress)


class SkillSchedule:
    def __init__(self, saved=None):
        self.batches = self.updates = 0
        self.defense = dict.fromkeys(DEFENSE, 0)
        self.totals = dict.fromkeys(SKILLS, (0, 0))
        self.history = deque(maxlen=2*WINDOW)
        if saved is None:
            return
        if (not isinstance(saved, dict) or saved.get("version") != 1
                or not _count(saved.get("batches")) or not _count(saved.get("updates"))
                or not isinstance(saved.get("history"), list)
                or len(saved["history"]) != min(saved["batches"], self.history.maxlen)):
            raise ValueError("Invalid practice schedule")
        self.batches, self.updates = saved["batches"], saved["updates"]
        self.totals = _results(saved.get("totals"), self.batches)
        self.defense = _defense(saved.get("defense"), self.totals)
        self.history.extend(_results(r, 1) for r in saved["history"])
        # All remaining lifetime counts must be possible before the window.
        older = {}
        for skill, (trials, hits) in self.totals.items():
            recent, successes = _sum(self.history, skill)
            older[skill] = trials-recent, hits-successes
        _results(older, self.batches-len(self.history))

    def state(self):
        return dict(version=1, batches=self.batches, updates=self.updates,
                    defense=self.defense.copy(), totals=self.totals.copy(),
                    history=[row.copy() for row in self.history])

    def _allocation(self):
        rows = list(self.history)
        recent, previous = rows[-WINDOW:], rows[:-WINDOW]
        metrics, weights = {}, {}
        for skill in SKILLS:
            rate = _rate(recent, skill)
            # Fade in early signs of progress while the prior window fills.
            # Report a trend only when both windows cover the same duration.
            delta = rate-_rate(previous, skill) if previous else 0.
            trend = delta if len(previous) == WINDOW else None
            stalled = trend is not None and rate < .75 and trend < .02
            trials, hits = self.totals[skill]
            metrics[skill] = dict(trials=trials, hits=hits, rate=rate, trend=trend, stalled=stalled)
            weights[skill] = _weights(rate or 0., delta*len(previous)/WINDOW)

        # Fade the starting mix into the observed distribution over the
        # first window. Reserve one start per skill, then apportion only
        # the remaining ten by highest averages, respecting the upper bound.
        fraction = len(recent)/WINDOW
        scale = (STARTS-len(SKILLS))/sum(weights.values())
        priority = {k: (1.-fraction)*(INITIAL[k]-1)+fraction*scale*weights[k] for k in SKILLS}
        slots = dict.fromkeys(SKILLS, 1)
        for _ in range(STARTS-len(SKILLS)):
            eligible = (k for k in SKILLS if slots[k] < MAX_SLOTS)
            best = max(eligible, key=lambda k: priority[k]/(2*slots[k]-1))
            slots[best] += 1
        return slots, metrics

    def kinds(self, seed):
        slots, _ = self._allocation()
        kinds = [k for k in SKILLS for _ in range(slots[k])]
        Random(seed).shuffle(kinds)
        return tuple(kinds)

    def record(self, results, defense, steps):
        slots, _ = self._allocation()
        batch = _results(results, 1, slots)
        outcomes = _defense(defense, batch)
        if not _count(steps):
            raise ValueError("Invalid practice update count")
        for skill, (n, hits) in batch.items():
            trials, successes = self.totals[skill]
            self.totals[skill] = trials+n, successes+hits
        for k, n in outcomes.items():
            self.defense[k] += n
        self.batches += 1
        self.updates += steps
        self.history.append(batch)

    def report(self):
        slots, skills = self._allocation()
        for skill in SKILLS:
            skills[skill]["slots"] = slots[skill]
        return dict(version=1, batches=self.batches, updates=self.updates,
                    defense=self.defense.copy(), skills=skills)
