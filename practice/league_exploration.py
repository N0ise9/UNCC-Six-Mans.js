"""Adjust direct learning and exploration from comparable full match practice."""

MODES = ("1", "2", "3")
RIVALS = ("champion", "nexto")
WARMUP = 256
STEERING_UPDATES = 128
WAVES = 64          # per mode, about nine minutes per field at 128 steps
GAMES = 24          # per opponent and mode per window
COOLDOWN = 40       # let a regulation period elapse after changing the policy noise
LEVELS = 6
RATES = (7.5e-6, 1.e-5, 1.25e-5, 1.5e-5)
BASE_RATE = 1
COUNTS = ("games", "wins", "draws", "goalsFor", "goalsAgainst")


def _empty():
    return {mode: dict(waves=0, **{key: dict.fromkeys((*COUNTS, "ticks"), 0)
                                   for key in RIVALS}) for mode in MODES}


def _settings(report):
    level = report["explorationState"]["level"]
    report["learningRate"] = RATES[report["explorationState"]["rate"]]
    step = report["updates"]
    report["exploration"] = (round(.40-.22*step/WARMUP, 10) if step < WARMUP
                             else round(.18+.03*level, 2))
    warmed = "steeringSince" in report and step >= report["steeringSince"] + STEERING_UPDATES
    report["anchorWeight"] = 0. if warmed else round(.010-.008*level/LEVELS, 6)


def initialize(report, reset=False):
    """Preserve the exact partially filled sample across save and resume."""
    state = report.get("explorationState")
    champion = report.get("championUpdate", 0)
    if not state or reset or state["championUpdate"] != champion:
        promotion = reset or bool(state)
        rate = max(0, state.get("rate", BASE_RATE)-1) if state else BASE_RATE
        state = report["explorationState"] = dict(
            championUpdate=champion, level=0, rate=rate, collecting=_empty(), windows=[],
            cooldown=dict.fromkeys(MODES, 0), waiting=dict.fromkeys(MODES, promotion))
        report["explorationReason"] = (
            "Initial exploration tapers over 256 learner updates." if report["updates"] < WARMUP
            else "New champion. Gather fresh practice results." if promotion
            else "Gathering practice results against the champion and Nexto in all three modes.")
    if "rate" not in state:
        # The old samples included proximity-only possessions and steering
        # drills. Start a clean comparison without resetting exploration.
        state.update(rate=BASE_RATE, windows=[], collecting=_empty())
        report["explorationReason"] = "Collecting full match results with the new rewards."
    if (type(state["level"]) is not int or not 0 <= state["level"] <= LEVELS
            or type(state["rate"]) is not int or state["rate"] not in range(len(RATES))
            or len(state["windows"]) > 2 or set(state["collecting"]) != set(MODES)):
        raise ValueError("Invalid league exploration state")
    _settings(report)


def _sample(rows):
    """Weight modes equally even if roster allocations or overtime rates differ."""
    rates = {}
    for rival in RIVALS:
        group = [rows[mode][rival] for mode in MODES]
        signals = dict(points=[(r["wins"]+.5*r["draws"])/r["games"] for r in group])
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
        for key, threshold in (("points", .08), ("attack", .10), ("defense", .10)):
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
    level, rate = state["level"], state["rate"]
    if latest == [0, 0]:
        level = min(LEVELS, level+1)
        rate = min(len(RATES)-1, rate+1)
        reason = "Three steady windows. Increase variation and learning rate within limits."
    elif latest == [1, 1] or latest == [-1, -1]:
        level = max(0, level-1)
        rate = max(0, rate-1)
        reason = ("Practice is improving. Take smaller steps to preserve progress."
                  if latest[0] > 0 else "Results declined twice. Reduce variation and step size.")
    else:
        report["explorationReason"] = "Mixed results. Keep the same learning rate and exploration."
        return
    if (level, rate) == (state["level"], state["rate"]):
        report["explorationReason"] = "At the upper limit." if latest[0] == 0 else "At the lower limit."
        return
    state.update(level=level, rate=rate, windows=[], cooldown=dict.fromkeys(MODES, COOLDOWN))
    report["explorationReason"] = reason
    _settings(report)


def observe(report, result):
    """Call once after recording a training wave. No exam scores or self-play wins."""
    state = report.get("explorationState")
    if not state or state["championUpdate"] != report.get("championUpdate", 0):
        initialize(report)
        state = report["explorationState"]
    mode = str(result["mode"])
    # Prefer the check covering the whole wave. A history-only bank swap
    # can leave both banks with exactly the same frozen champion.
    ready = result.get("profileReady", result.get("championReady", True))
    waiting = state["waiting"][mode]
    state["waiting"][mode] = not ready
    _settings(report)
    if report["updates"] <= WARMUP:
        if report["updates"] == WARMUP:
            report["explorationReason"] = "Gathering practice results in all three modes."
        return
    # Legacy reports only checked at the end, so their first ready wave
    # can still contain goals and game results of the outgoing policy.
    if not ready or (waiting and "profileReady" not in result):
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
