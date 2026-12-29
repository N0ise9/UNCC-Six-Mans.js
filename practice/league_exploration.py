"""Adjust learner exploration from comparable league practice, never exam results."""

MODES = ("1", "2", "3")
RIVALS = ("champion", "nexto")
WARMUP = 256
WAVES = 64          # per mode, about nine minutes per field at 128 steps
GAMES = 24          # per opponent and mode per window
COOLDOWN = 40       # let a regulation period elapse after changing the policy noise
LEVELS = 6
COUNTS = ("games", "wins", "draws", "goalsFor", "goalsAgainst", "touchesFor", "touchesAgainst")


def _empty():
    return {mode: dict(waves=0, **{key: dict.fromkeys((*COUNTS, "ticks"), 0)
                                   for key in RIVALS}) for mode in MODES}


def _settings(report):
    level = report["explorationState"]["level"]
    step = report["updates"]
    report["exploration"] = (round(.40-.22*step/WARMUP, 10) if step < WARMUP
                             else round(.18+.03*level, 2))
    report["anchorWeight"] = round(.010-.008*level/LEVELS, 6)


def initialize(report, reset=False):
    """Preserve the exact partially filled sample across save and resume."""
    state = report.get("explorationState")
    champion = report.get("championUpdate", 0)
    if not state or reset or state["championUpdate"] != champion:
        promotion = reset or bool(state)
        state = report["explorationState"] = dict(
            championUpdate=champion, level=0, collecting=_empty(), windows=[],
            cooldown=dict.fromkeys(MODES, 0), waiting=dict.fromkeys(MODES, promotion))
        report["explorationReason"] = (
            "Initial exploration tapers over 256 learner updates." if report["updates"] < WARMUP
            else "New champion. Gather fresh practice results." if promotion
            else "Gathering practice results against the champion and Nexto in all three modes.")
    if (type(state["level"]) is not int or not 0 <= state["level"] <= LEVELS
            or len(state["windows"]) > 2 or set(state["collecting"]) != set(MODES)):
        raise ValueError("Invalid league exploration state")
    _settings(report)


def _sample(rows):
    """Weight modes equally even if roster allocations or overtime rates differ."""
    rates = {}
    for rival in RIVALS:
        group = [rows[mode][rival] for mode in MODES]
        signals = dict(points=[(r["wins"]+.5*r["draws"])/r["games"] for r in group])
        if all(r["touchesFor"]+r["touchesAgainst"] >= 100 for r in group):
            signals["touches"] = [r["touchesFor"]/(r["touchesFor"]+r["touchesAgainst"]) for r in group]
        # Goals arrive mid-match. Use observed field minutes, not the number
        # of completed games, as their denominator.
        if all(r["ticks"] and r["ticks"] >= 4500*GAMES for r in group):
            signals["attack"] = [900*r["goalsFor"]/r["ticks"] for r in group]
            signals["defense"] = [-900*r["goalsAgainst"]/r["ticks"] for r in group]
        rates[rival] = signals
    return rates


def _trend(first, later):
    # Require both a meaningful average difference and agreement across
    # modes. A noisy reversal in one mode alone cannot move the schedule.
    changes = set()
    for rival in RIVALS:
        for key, threshold in (("points", .08), ("touches", .03), ("attack", .10), ("defense", .10)):
            if key not in first[rival] or key not in later[rival]:
                continue
            before, after = first[rival][key], later[rival][key]
            if key in ("attack", "defense"):
                threshold = max(threshold, .12*abs(sum(before)/3))
            differences = [b-a for a, b in zip(before, after)]
            for sign in (-1, 1):
                if (sign*sum(differences) >= 3*threshold and
                        sum(sign*d >= threshold/2 for d in differences) >= 2):
                    changes.add(sign)
    return "mixed" if len(changes) > 1 else next(iter(changes), 0)


def _review(report, state):
    windows = state["windows"]
    windows.append(_sample(state["collecting"]))
    state["collecting"] = _empty()
    if len(windows) < 3:
        return
    first = windows.pop(0)
    latest = [_trend(first, w) for w in windows]
    level = state["level"]
    if latest == [0, 0] and level < LEVELS:
        level += 1
        reason = "Three steady practice windows. Try more variation with a lighter champion penalty."
    elif latest == [-1, -1] and level:
        level -= 1
        reason = "Practice results declined twice. Reduce variation and stay closer to the champion."
    else:
        report["explorationReason"] = (
            "Practice is improving. Keep the current exploration." if latest == [1, 1]
            else "Holding exploration within bounds while collecting more practice evidence.")
        return
    state.update(level=level, windows=[], cooldown=dict.fromkeys(MODES, COOLDOWN))
    report["explorationReason"] = reason
    _settings(report)


def observe(report, result):
    """Call once after recording a training wave. No exam scores or self-play wins."""
    state = report.get("explorationState")
    if not state or state["championUpdate"] != report.get("championUpdate", 0):
        initialize(report)
        state = report["explorationState"]
    mode = str(result["mode"])
    ready = result.get("championReady", True)
    waiting = state["waiting"][mode]
    state["waiting"][mode] = not ready
    if report["updates"] <= WARMUP:
        _settings(report)
        if report["updates"] == WARMUP:
            report["explorationReason"] = "Gathering practice results in all three modes."
        return
    # Readiness describes the END of a wave. The first ready wave can
    # still contain the last goals and game results of the outgoing policy.
    if not ready or waiting:
        return
    if state["cooldown"][mode]:
        state["cooldown"][mode] -= 1
        return
    rows = state["collecting"]
    row = rows[mode]
    row["waves"] += result.get("updates", 1)
    for key in RIVALS:
        total, games = row[key], result["opponents"][key]
        for name in COUNTS:
            total[name] += games.get(name, 0)
        ticks = result.get("measures", {}).get(key, {}).get("ticks")
        if total["ticks"] is not None:
            total["ticks"] = total["ticks"]+ticks if ticks is not None else None
    if all(r["waves"] >= WAVES and all(r[k]["games"] >= GAMES for k in RIVALS) for r in rows.values()):
        _review(report, state)
