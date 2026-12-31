"""Control imitation step size from a dedicated, fixed development panel."""
from math import isfinite
from statistics import median


MIN_SCALE, MAX_SCALE = .60, 1.15
_INTERVAL = 100
_WARMUP = 3
_FLAT = 4
_REASONS = ("warming", "improving", "regressing", "unstable", "steady", "plateau", "mastered")


def _valid(x, high=1.):
    return type(x) in (float, int) and isfinite(x) and 0 <= x <= high


def _signals(result):
    """Five equally weighted outcomes. A stuck button cannot earn an onset hit."""
    try:
        changes, plan = result["changes"], result["planning"]
        if changes["games"] != 9 or plan["games"] != 9 or changes["axes"] <= 0:
            raise ValueError("Incomplete development panel")
        errors = [result[k] for k in ("steer", "throttle", "pitch", "yaw", "roll")]
        if (not all(_valid(x, 2.) for x in (*errors, changes["mae"]))
                or not _valid(result["buttons"])):
            raise ValueError("Missing control labels in development panel")
        f1 = []
        for key in ("jump", "boost", "handbrake"):
            row = plan["timing"][key]
            actual, predicted, hits = row["presses"], row["predicted"], row["matched"]
            if (not all(type(x) is int for x in (actual, predicted, hits))
                    or actual <= 0 or not 0 <= hits <= min(actual, predicted)):
                raise ValueError("Invalid press counts in development panel")
            f1.append(2*hits/(actual+predicted))
        horizons = plan["horizons"]
        if (sorted(h["ms"] for h in horizons) != [100, 250, 500, 1000, 3000]
                or any(h["count"] <= 0 or not _valid(h["brier"]) for h in horizons)):
            raise ValueError("Missing forecasts in development panel")
        # Stick values span -1 to +1. Give each group a common 0..1 scale.
        analog = [1.-x/2 for x in errors]
        forecast = 1.-sum(h["brier"] for h in horizons)/5
        change, buttons = 1.-changes["mae"]/2, result["buttons"]
        score = (sum(analog)/5+change+buttons+sum(f1)/3+forecast)/5
        # Keep individual controls separate so offsetting gains and losses
        # cannot disguise oscillation as a plateau.
        return [score, *analog, change, buttons, *f1, forecast]
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("Incomplete development panel") from exc


def _decision(history, smoothed):
    if len(history) < _WARMUP:
        return "warming"
    scores, *signals = zip(*history)
    if min(scores[-2:]) >= .98:
        return "mastered"
    for series, limit in [(scores, .005)]+[(s, .04) for s in signals]:
        first, mid, last = series[-3:]
        if (mid-first)*(last-mid) < 0 and min(abs(mid-first), abs(last-mid)) >= limit:
            return "unstable"
    # Require two consecutive readings on the same side of a robust reference
    # and agreement from the moving average before following a trend.
    prior = median(scores[:-2])
    if (max(scores[-2:]) < prior-.002 and smoothed < prior-.001
            or any(max(s[-2:]) < median(s[:-2])-.04 for s in signals)):
        return "regressing"
    if min(scores[-2:]) > prior+.002 and smoothed > prior+.001:
        return "improving"
    return "steady"


class Stability:
    """Adjust the replay multiplier only. Keep optimizer moments and PPO intact."""

    def __init__(self, saved=None):
        self.scale, self.reason = 1., "warming"
        self.checks = self.stable = 0
        self.trained = self.smoothed = None
        self._history = []
        if saved is None:
            return
        if not isinstance(saved, dict):
            raise ValueError("Invalid adaptive rate checkpoint")
        history = saved.get("history")
        if (saved.get("version") != 1 or saved.get("reason") not in _REASONS
                or not _valid(saved.get("scale"), MAX_SCALE) or saved["scale"] < MIN_SCALE
                or not all(type(saved.get(k)) is int and saved[k] >= 0 for k in ("checks", "stable"))
                or saved["stable"] > saved["checks"]
                or not isinstance(history, list) or len(history) > min(saved["checks"], _FLAT+1)
                or bool(history) != bool(saved["checks"])
                or any(not isinstance(row, list) or len(row) != 12 or not all(map(_valid, row))
                       for row in history)
                or (history and (not _valid(saved.get("smoothed")) or
                                 type(saved.get("trained")) is not int or saved["trained"] < 0))):
            raise ValueError("Invalid adaptive rate checkpoint")
        self._history = [list(row) for row in history]
        self.scale, self.reason = saved["scale"], saved["reason"]
        self.checks, self.stable = saved["checks"], saved["stable"]
        if history:
            self.trained, self.smoothed = saved["trained"], saved["smoothed"]

    def observe(self, trained, result):
        if type(trained) is not int or trained < 0 or (self.trained is not None and trained < self.trained):
            raise ValueError("Invalid training counter")
        if trained == self.trained:
            return
        point = _signals(result)
        if self.trained is not None and trained != self.trained+_INTERVAL:
            # Gaps cannot be counted as evidence of sustained stability.
            self._history.clear()
            self.stable = 0
            self.smoothed = None
            self.scale = min(1., self.scale)
        self._history = self._history[-_FLAT:]+[point]
        self.trained, self.checks = trained, self.checks+1
        self.smoothed = point[0] if self.smoothed is None else .6*self.smoothed+.4*point[0]
        reason = _decision(self._history, self.smoothed)
        scores, *signals = zip(*self._history)
        # One noisy onset score used to pin the rate at the floor indefinitely.
        # Allow a single outlier inside a complete window when the latest
        # two agree. Never hide a persistent shift or a significant reversal.
        def settled(series):
            if max(series)-min(series) <= .02:
                return True
            if len(series) < _FLAT+1 or abs(series[-1]-series[-2]) > .02:
                return False
            ordered = sorted(series)
            return (ordered[-1]-ordered[0] < .04 and
                    min(ordered[-1]-ordered[1], ordered[-2]-ordered[0]) <= .02)

        flat = (len(scores) >= 2 and max(scores) < .98 and max(scores)-min(scores) <= .003
                and all(settled(s) for s in signals))
        self.stable = self.stable+1 if flat and reason in ("steady", "warming") else 0
        if reason in ("unstable", "regressing", "mastered"):
            # Withdraw any exploratory boost before braking on a reversal.
            self.scale = min(1., self.scale)-.10
        elif reason == "improving":
            self.scale -= min(.05, max(0., self.scale-.80))
        elif self.stable >= _FLAT:
            reason = "plateau"
            if self.stable % _FLAT == 0:
                self.scale += .05
        elif not flat:
            # Extra learning is conditional on continuing to see stable scores.
            self.scale = min(1., self.scale)
        self.scale = round(max(MIN_SCALE, min(MAX_SCALE, self.scale)), 2)
        self.reason = reason

    def report(self):
        score = self._history[-1][0] if self._history else None
        return dict(version=1, scale=self.scale, reason=self.reason, checks=self.checks,
                    trained=self.trained, score=score, smoothed=self.smoothed, stable=self.stable)

    def state(self):
        return dict(self.report(), history=[list(row) for row in self._history])
