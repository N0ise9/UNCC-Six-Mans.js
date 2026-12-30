"""Read-only practice evidence against a single champion, grouped by mode.

Compare the most recent 64 eligible practice waves with the preceding 64.
The caller skips champion transitions and starts fresh on promotion. A wave
belongs to the update that played it, even when the optimizer rejects it.
The counters describe opportunities resolved in that wave, not necessarily
started there. Never infer a rate from an empty denominator. The dashboard
requires 30 opportunities on both sides before comparing rates. These are
descriptive differences, not independent trials or promotion evidence.
"""

MODES = ("1", "2", "3")
WINDOW = 64
# league_metrics already flips threats to the defending team's perspective.
# The first four pairs count team events; the last three sum over learner
# cars. Useful boost ticks measure speed gain, not a whole play's outcome.
SKILLS = {
    "defense": ("interventions", "threats"),
    "finishing": ("conversions", "shots"),
    "challenge": ("challengeWins", "challenges"),
    "kickoff": ("kickoffWins", "kickoffs"),
    "aerial": ("aerialHits", "aerials"),
    "recovery": ("quickRecoveries", "recoveries"),
    "boost": ("usefulBoostTicks", "boostTicks"),
}
FIELDS = tuple(key for pair in SKILLS.values() for key in pair)


def _append(rows, wave):
    if (not isinstance(wave, list) or len(wave) != 1 + len(FIELDS)
            or any(type(n) is not int or n < 0 for n in wave)
            or (rows and wave[0] < rows[-1][0])
            or any(hit > total for hit, total in zip(wave[1::2], wave[2::2]))):
        raise ValueError("Invalid practice profile wave")
    rows.append(wave.copy())
    del rows[:-2*WINDOW]


def _totals(rows):
    return {key: sum(row[i] for row in rows) for i, key in enumerate(FIELDS, 1)}


class Profiles:
    def __init__(self, saved=None):
        self.rows = {mode: [] for mode in MODES}
        if saved is None:
            return
        if (not isinstance(saved, dict) or saved.get("version") != 1
                or not isinstance(saved.get("rows"), dict) or set(saved["rows"]) != set(MODES)):
            raise ValueError("Invalid practice profile checkpoint")
        for mode, waves in saved["rows"].items():
            if not isinstance(waves, list) or len(waves) > 2*WINDOW:
                raise ValueError("Invalid practice profile history")
            for wave in waves:
                _append(self.rows[mode], wave)

    def observe(self, mode, update, metrics):
        """Take only result['measures']['champion'] from a live practice wave."""
        if type(mode) is not int or str(mode) not in self.rows:
            raise ValueError("Invalid practice profile mode")
        if type(metrics["ticks"]) is not int or metrics["ticks"] < 0:
            raise ValueError("Invalid practice profile duration")
        if metrics["ticks"]:
            _append(self.rows[str(mode)], [update, *(metrics[key] for key in FIELDS)])

    def state(self):
        return dict(version=1, rows={k: [row.copy() for row in rows] for k, rows in self.rows.items()})

    def report(self):
        result = {}
        for mode, rows in self.rows.items():
            current = rows[-WINDOW:]
            previous = rows[:WINDOW] if len(rows) == 2*WINDOW else []
            now, prior = _totals(current), _totals(previous)
            result[mode] = dict(
                waves=len(current), firstUpdate=current[0][0] if current else None,
                lastUpdate=current[-1][0] if current else None,
                previousWaves=len(previous), previousFirstUpdate=previous[0][0] if previous else None,
                previousLastUpdate=previous[-1][0] if previous else None,
                skills={skill: dict(hits=now[a], attempts=now[b],
                                    previousHits=prior[a], previousAttempts=prior[b])
                        for skill, (a, b) in SKILLS.items()})
        return result
