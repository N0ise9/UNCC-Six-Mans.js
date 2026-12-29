"""Separate competitive results from precision certificates and practice rewards."""
from collections import Counter
from secrets import randbits

from academy_curriculum import FINAL_RATE
from academy_suite import ORDER
from match_opponents import DELAYS, NAMES

AREAS = {
    "kickoff": "Kickoffs",
    "defense": "Goal defense",
    "challenge": "Challenges",
    "boost": "Boost management",
    "dribble": "Dribbling",
    "shooting": "Shooting",
    "aerial": "Aerials",
    "passing": "Passing",
}
WINDOW, EXAM, RETENTION = 120, 600, 300
# These are per-mode scenario success rates. They do not grade full-game wins.
RATES = (.55, .60, .65, .70, .75, .85, FINAL_RATE)


def modes(area):
    return (2, 3) if area == "passing" else (1, 2, 3)


def score(rows):
    checks = Counter()
    sizes = {}
    for size, passed, criteria in rows:
        checks.update(criteria)
        mode = sizes.setdefault(str(size), dict(passed=0, total=0))
        mode["total"] += 1
        mode["passed"] += int(passed)
    return dict(passed=sum(r[1] for r in rows), total=len(rows), checks=dict(checks), modes=sizes)


def qualified(result, area, needed, rate):
    sizes = modes(area)
    if (result["total"] != needed or result["passed"] < needed*rate or
            not result["checks"] or min(result["checks"].values()) < needed*rate or
            set(result["modes"]) != set(map(str, sizes))):
        return False
    rows = result["modes"].values()
    return (sum(r["passed"] for r in rows) == result["passed"] and
            all(r["total"] == needed//len(sizes) and
                r["total"]*rate <= r["passed"] <= r["total"] for r in rows))


def set_tier(skill, tier):
    skill.update(tier=tier, delayMs=round(1000*DELAYS[tier-1]/15),
                 requiredRate=RATES[tier-1], windowSize=WINDOW, recent=score([]),
                 focusMode=None)


def new_course(generation):
    skills = []
    for area, name in AREAS.items():
        skill = dict(area=area, name=name, attempts=0, passed=0, qualified=False,
                     placement=None, exam=None, retention=None)
        set_tier(skill, 1)
        skills.append(skill)
    return dict(version=1, parentGeneration=generation, updates=0, attempts=0, decisions=0,
                certificates=len(ORDER), skills=skills, active=skills[0]["area"], assessments=0,
                mechanical=dict(checked=0, total=len(ORDER), failed=[]))


def fresh_state():
    return dict(nonce=randbits(96), pending=None, review=[], window=[], history=[])


def current(report, area=None):
    return next(s for s in report["skills"] if s["area"] == (area or report["active"]))


def begin(report, state, kind, area):
    """A pending assessment pins one copy until ALL its starts are counted."""
    if kind not in ("placement", "exam", "retention") or state["pending"]:
        raise ValueError("Invalid or overlapping competitive assessments")
    skill = current(report, area)
    tier = skill["tier"] if kind == "placement" else len(DELAYS)
    if kind != "placement" and skill["tier"] != len(DELAYS):
        raise ValueError("Competition exams require full-speed Nexto")
    needed = dict(placement=WINDOW, exam=EXAM, retention=RETENTION)[kind]
    report["assessments"] += 1
    state["pending"] = dict(kind=kind, seed=randbits(96), area=area, tier=tier, rows=[])
    if kind == "placement" and skill[kind] and skill[kind]["qualified"] is not None:
        skill["lastPlacement"] = skill[kind]
    skill[kind] = dict(**score([]), tier=tier, needed=needed, requiredRate=RATES[tier-1],
                       qualified=None, update=report["updates"])
    report["assessing"] = area


def plan(report, state, workers):
    """Balance legal modes and colors exactly, even after changing worker count."""
    if not 1 <= workers <= 12 or not report["active"]:
        raise ValueError("No competitive work available")
    check = state["pending"]
    choices = []
    if check:
        area, tier = check["area"], check["tier"]
        assessment = current(report, area)[check["kind"]]
        start = len(check["rows"])
        stop = min(assessment["needed"], start+workers)
        # Independent seed domains. Never draw a practice case from a check.
        base = (2 << 176) + (check["seed"] << 64)
    else:
        skill = current(report)
        area, tier = skill["area"], skill["tier"]
        start = skill["attempts"]
        stop = start+min(workers, WINDOW-len(state["window"]))
        base = (1 << 176) + (state["nonce"] << 64) + (list(AREAS).index(area) << 56)
    sizes = modes(area)
    if not check and skill.get("focusMode") in sizes:
        # After a missed check, spend half the practice budget on fresh
        # situations in the weakest mode. Still rehearse every other mode.
        sizes = tuple(i for size in sizes for i in (skill["focusMode"], size))
    for i in range(start, stop):
        rotation, slot = divmod(i//2, len(sizes))
        # Practice includes full-speed opponents from day one, across
        # modes and on both sides. Placement stays fixed at its named tier.
        full = not check and (rotation+slot) % 4 == 3
        choices.append((area, sizes[slot], i%2, len(DELAYS) if full else tier, base+i, not check))
    return choices


def validate(games, jobs):
    if not games or len(games) != len(jobs):
        raise ValueError("Incomplete competitive batch")
    records = []
    for g, (area, size, side, tier, _, training) in zip(games, jobs, strict=True):
        if (g["source"] != "contested" or
                (g["area"], g["mode"], g["side"], g["tier"], g["rival"]) !=
                (area, size, side, tier, NAMES[tier-1]) or g["training"] is not training
                or not g["checks"] or type(g["passed"]) is not bool
                or any(type(ok) is not bool for ok in g["checks"].values())
                or g["passed"] != all(g["checks"].values())):
            raise ValueError("Missing or mismatched outcome evidence")
        if training:
            if (len(g["paths"]) != size or any(not p or not p[-1][2] for p in g["paths"])
                    or sum(map(len, g["paths"])) != g["counts"]["decisions"]):
                raise ValueError("Incomplete competitive trajectory")
        elif g["paths"]:
            raise ValueError("Assessment returned a training path")
        records.append((size, g["passed"], g["checks"]))
    return records


def practise(report, state, records):
    if state["pending"] or len(state["window"])+len(records) > WINDOW:
        raise ValueError("Unexpected practice results")
    skill = current(report)
    report["attempts"] += len(records)
    report["updates"] += 1
    skill["attempts"] += len(records)
    skill["passed"] += sum(r[1] for r in records)
    state["window"].extend(records)
    skill["recent"] = score(state["window"])
    if len(state["window"]) == WINDOW:
        state["window"] = []
        begin(report, state, "placement", skill["area"])


def assessed(report, state, records):
    check = state["pending"]
    area, kind, tier = check["area"], check["kind"], check["tier"]
    skill = current(report, area)
    result = skill[kind]
    check["rows"].extend(records)
    result.update(score(check["rows"]))
    if result["total"] < result["needed"]:
        return
    if result["total"] != result["needed"]:
        raise ValueError("Too many competitive exam results")
    result["qualified"] = passed = qualified(result, area, result["needed"], RATES[tier-1])
    state["pending"] = None
    report.pop("assessing")
    state["history"] = (state["history"] + [
        dict(area=area, kind=kind, **result)])[-64:]
    if not passed:
        rates = {int(k): v["passed"]/v["total"] for k, v in result["modes"].items()}
        skill["focusMode"] = min(rates, key=rates.get) if max(rates.values())-min(rates.values()) >= .10 else None
        if kind == "retention":
            # Return to the failed area, then recheck every other qualified
            # area on the new weights before taking another step forward.
            skill["qualified"] = False
            report["active"] = area
            state["review"] = []
        return
    if kind == "placement":
        if tier < len(RATES):
            set_tier(skill, tier+1)
        else:
            begin(report, state, "exam", area)
        return
    if kind == "exam":
        skill["qualified"] = True
        state["review"] = [s["area"] for s in report["skills"]
                           if s["qualified"] and s["area"] != area]
    if state["review"]:
        begin(report, state, "retention", state["review"].pop(0))
    else:
        report["active"] = next((s["area"] for s in report["skills"] if not s["qualified"]), None)
