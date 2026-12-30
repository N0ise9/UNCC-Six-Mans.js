"""Choose the next full-match practice window, independently of exams.

Use completed waves rather than accepted optimizer steps. Even a rejected
update advanced the games, and restarting must not give a mode extra turns.
"""

BALANCED = (1, 2, 3)
DUEL_FOCUS = (1, 2, 1, 3)


def _waves(report):
    waves = report["waves"]
    if type(waves) is not int or waves < 0:
        raise ValueError("Invalid practice wave count")
    replay = report.get("replayWaves", 0)
    if type(replay) is not int or not 0 <= replay <= waves:
        raise ValueError("Invalid replay wave count")
    return waves - replay


def configure(report, *, focus=True):
    """Opt in once, preserving the exact phase across repeated starts."""
    if type(focus) is not bool:
        raise ValueError("Expected a boolean practice focus")
    if focus:
        report.setdefault("duelFocusSince", _waves(report))
        next_mode(report)  # Validate a restored start before opening the arenas.
    else:
        report.pop("duelFocusSince", None)


def next_mode(report):
    """Half of focused waves are duels. Both team modes play every four waves."""
    waves = _waves(report)
    if "duelFocusSince" not in report:
        return BALANCED[waves % len(BALANCED)]
    since = report["duelFocusSince"]
    if type(since) is not int or not 0 <= since <= waves:
        raise ValueError("Invalid start wave for duel practice")
    return DUEL_FOCUS[(waves - since) % len(DUEL_FOCUS)]
