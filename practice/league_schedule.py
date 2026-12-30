"""Per-mode practice scheduling. Frozen exam scores never enter the scheduler."""
from league_metrics import KEYS


DEFAULT = dict(self=40, champion=30, nexto=25, history=5)
MINIMUM = dict(self=30, champion=20, nexto=15, history=5)
MAXIMUM = dict(self=50, champion=45, nexto=30, history=15)
RIVALS = tuple(DEFAULT)
STEP = 5
REQUIRED = 3
MEASURES = (*KEYS, "opposingPossessionTicks", "opposingTouches", "goalsFor", "goalsAgainst")
COUNTS = (*MEASURES, "games", "wins", "draws")


def validate(mix):
    if (set(mix) != set(DEFAULT) or any(type(n) is not int or n % STEP or
            not MINIMUM[k] <= n <= MAXIMUM[k] for k, n in mix.items()) or sum(mix.values()) != 100):
        raise ValueError("Invalid league allocation")


def layout(fields, mix, previous=None):
    """Reserve all floors. Move only paired fields belonging to the donor."""
    validate(mix)
    if fields < 40 or fields % 40:
        raise ValueError("Expected balanced pairs of fields")
    floor = [i for i, k in enumerate(RIVALS) for _ in range(fields*MINIMUM[k]//100)]
    counts = [fields*mix[k]//100 for k in RIVALS]
    if previous is None:
        return floor + [i for i, n in enumerate(counts) for _ in range(n-floor.count(i))]
    if (previous[:len(floor)] != floor or len(previous) != fields or
            previous[::2] != previous[1::2] or any(i not in range(4) for i in previous)):
        raise ValueError("Invalid previous field layout")
    diff = [n-previous.count(i) for i, n in enumerate(counts)]
    if not any(diff):
        return previous
    amount = fields*STEP//100
    if sorted(diff) != [-amount, 0, 0, amount]:
        raise ValueError("Only a single five point transfer is allowed")
    old, new = diff.index(-amount), diff.index(amount)
    result = previous.copy()
    for j in range(len(floor), fields):
        if result[j] == old:
            result[j] = new
            amount -= 1
            if not amount:
                return result
    raise ValueError("Insufficient flexible fields")


def empty():
    return {k: dict.fromkeys(COUNTS, 0) for k in RIVALS}


def combine(rows):
    return {k: sum(r[k] for r in rows) for k in COUNTS}


def rate(r, a, b):
    return r[a]/max(1, r[b])


def share(r, key="touches", other="opposingTouches"):
    return r[key]/max(1, r[key]+r[other])


def points(r):
    return (r["wins"]+.5*r["draws"])/max(1, r["games"])


def goals(r, key="goalsAgainst"):
    return 4500*rate(r, key, "ticks")


def allowed(row, source, dest):
    return (source != dest and row[source] > MINIMUM[source] and row[dest] < MAXIMUM[dest])


# Success thresholds are scheduling heuristics, never graduation requirements.
SKILLS = (("aerialHits", "aerials", .30, "aerial contacts"),
          ("quickRecoveries", "recoveries", .55, "landings"),
          ("usefulBoostTicks", "boostTicks", .45, "boost efficiency"))


def _more_aerial_contacts(own, champ):
    return rate(own, "aerialHits", "ticks") > 1.15*rate(champ, "aerialHits", "ticks")


def propose(mix, windows):
    """Use repeated evidence and opportunity rates, not the hardest opponent."""
    c = [w["champion"] for w in windows]
    n = [w["nexto"] for w in windows]
    s = [w["self"] for w in windows]
    champ, own = combine(c), combine(s)
    # Require a drop across different environments. The history roster itself
    # rotates, so its changing win rate alone is not a forgetting signal.
    for numerator, denominator, _, label in SKILLS:
        def declined(rows):
            return (all(row[denominator] >= 30 for row in rows) and
                    max(rate(row, numerator, denominator) for row in rows[1:]) <
                    rate(rows[0], numerator, denominator)-.12)
        if declined(c) and declined(s):
            for donor in ("self", "champion", "nexto"):
                if allowed(mix, donor, "history"):
                    return donor, "history", "Revisit older opponents after repeated declines in "+label+"."

    enough = all(r["touches"]+r["opposingTouches"] >= 100 for r in n)
    growing = (enough and share(n[-1])-share(n[0]) >= .03 and share(n[1]) >= share(n[0])
               and n[0]["goalsAgainst"] >= 10 and goals(n[-1]) <= goals(n[0])*.90)
    starved = (enough and not growing and all(share(r) < .20 and points(r) < .15 for r in n)
               and goals(n[-1]) >= goals(n[0])*.90)
    if growing:
        if points(c[0]) <= points(c[1]) <= points(c[2]) and points(c[2])-points(c[0]) >= .08:
            return None
        for donor in ("self", "champion"):
            if allowed(mix, donor, "nexto"):
                return donor, "nexto", "Touch share rose and goals conceded per minute fell against Nexto."

    for numerator, denominator, threshold, label in SKILLS:
        # Self-play receives extra fields only if it actually yields more
        # relevant attempts per team minute, not just twice as many drivers.
        if (all(r[denominator] >= 30 and rate(r, numerator, denominator) < threshold for r in c)
                and rate(own, denominator, "ticks") > 1.15*rate(champ, denominator, "ticks")):
            for donor in (("nexto", "champion") if starved else ("champion",)):
                if not allowed(mix, donor, "self"):
                    continue
                if donor == "champion" and numerator == "aerialHits":
                    # A high flight can count even when the ball is across
                    # the field. Require real contacts in every window and
                    # a sustained gain per team minute before moving fields.
                    if (any(r[numerator] < 5 for r in s) or not _more_aerial_contacts(own, champ)
                            or sum(_more_aerial_contacts(a, b) for a, b in zip(s, c)) < 2):
                        continue
                    return donor, "self", ("Low aerial contacts against the champion. "
                                           "Self-play produces more airborne touches per team minute.")
                return donor, "self", "Low "+label+" against the champion. Self-play offers more practice per minute."

    close = .20 <= points(champ) < .46 and sum(points(r) < .46 for r in c) >= 2
    if close or (starved and .30 <= points(champ) <= .70):
        if starved and allowed(mix, "nexto", "champion"):
            return "nexto", "champion", "Nexto allows few touches. Champion games are more competitive."
        if close and allowed(mix, "self", "champion"):
            return "self", "champion", "The champion has a repeatable but reachable lead in practice."
    if starved and allowed(mix, "nexto", "self"):
        return "nexto", "self", "Very few touches against Nexto. Add opportunities for both teams to learn."
    return None


def improved(before, after):
    """Look for transfer against comparable opponents after a trial."""
    for key in ("champion", "nexto"):
        old, new = before[key], after[key]
        gains = points(new)-points(old)
        defense = goals(old)-goals(new)
        if gains < -.10 or defense < -max(.5, .15*goals(old)):
            return False
    for key in ("champion", "nexto"):
        old, new = before[key], after[key]
        if (points(new) >= points(old)+.04 or
                (min(r["touches"]+r["opposingTouches"] for r in (new, old)) >= 100
                 and share(new) >= share(old)+.03) or
                (min(r["possessionTicks"]+r["opposingPossessionTicks"] for r in (new, old)) >= 900
                 and share(new, "possessionTicks", "opposingPossessionTicks") >=
                 share(old, "possessionTicks", "opposingPossessionTicks")+.05) or
                (new["goalsFor"] >= 20 and goals(new, "goalsFor") >= goals(old, "goalsFor")+.30) or
                (old["goalsAgainst"] >= 20 and goals(new) < .90*goals(old))):
            return True
        for a, b in (*[(a, b) for a, b, _, _ in SKILLS], ("challengeWins", "challenges"),
                     ("kickoffWins", "kickoffs"), ("interventions", "threats"), ("conversions", "shots")):
            if min(old[b], new[b]) >= 60 and rate(new, a, b) >= rate(old, a, b)+.08:
                return True
    return False


def initial():
    return dict(actual=DEFAULT.copy(), target=DEFAULT.copy(), changes=[], windows=[], collecting=empty(),
                reason="Collecting three practice intervals before adjusting.", trial=None, blocked=None,
                latest=None, settling=False)


class Schedule:
    def __init__(self, saved=None):
        self.rows = saved if saved is not None else {str(i): initial() for i in range(1, 4)}
        if set(self.rows) != {"1", "2", "3"}:
            raise ValueError("Missing league mode")
        for row in self.rows.values():
            validate(row["target"])
            if len(row["windows"]) > REQUIRED or len(row["changes"]) > 6:
                raise ValueError("Invalid league practice history")
            # Resuming creates fresh games on the target allocation.
            row["actual"] = row["target"].copy()

    def targets(self):
        return {int(k): v["target"].copy() for k, v in self.rows.items()}

    def report(self):
        out = {}
        for size, r in self.rows.items():
            sample = r["latest"] or r["collecting"]
            out[size] = dict(actual=r["actual"], target=r["target"], changes=r["changes"],
                reason=r["reason"], cycles=len(r["windows"]), required=REQUIRED,
                sampleComplete=r["latest"] is not None,
                sample={k: {key: row[key] for key in MEASURES} for k, row in sample.items()})
        return out

    def observe(self, result):
        r = self.rows[str(result["mode"])]
        r["actual"] = result["actual"]
        if r["settling"]:
            if r["actual"] == r["target"] and result.get("championReady", True):
                r["settling"] = False
            return
        for k, total in r["collecting"].items():
            sample, outcomes = result["measures"][k], result["opponents"][k]
            for name in MEASURES:
                total[name] += sample[name]
            for name in ("games", "wins", "draws"):
                total[name] += outcomes.get(name, 0)

    def review(self, update, new_champion=False, fields=120):
        for row in self.rows.values():
            self._review(row, update, new_champion, fields)

    def _review(self, row, update, new_champion, fields):
        mix, current = row["target"], row["collecting"]
        if new_champion:
            row.update(windows=[], trial=None, collecting=empty(), blocked=None, latest=None, settling=True,
                       reason="New champion. Gather fresh practice results before comparing.")
            return
        if (row["settling"] or row["actual"] != mix or
                any(current[k]["ticks"] < 4500*fields*mix[k]//100*(2 if k == "self" else 1)
                    for k in RIVALS) or
                any(current[k]["games"] < minimum for k, minimum in
                    (("champion", 12), ("nexto", 8), ("self", 12), ("history", 1)))):
            return
        windows = row["windows"]
        windows.append(current)
        del windows[:-REQUIRED]
        row.update(collecting=empty(), latest=current)
        if len(windows) < REQUIRED:
            return
        totals = {k: combine([w[k] for w in windows]) for k in RIVALS}
        trial = row["trial"]
        if trial:
            row["trial"] = None
            if improved(trial["before"], totals):
                row["reason"] = "Practice improved against a fixed opponent. Keep this mix and collect fresh evidence."
                windows.clear()
                return
            source, dest = trial["to"], trial["from"]
            reason = "The previous change showed no clear transfer. Restore the prior allocation."
            row["blocked"] = [dest, source]
        else:
            suggestion = propose(mix, windows)
            if not suggestion:
                row.update(reason="No persistent gap warrants a change.", blocked=None)
                return
            source, dest, reason = suggestion
            if row["blocked"] == [source, dest]:
                row["reason"] = "Hold the current mix. This shift previously failed to improve practice."
                return
            row["trial"] = {"from":source, "to":dest, "before":totals}
            row["blocked"] = None
        if not allowed(mix, source, dest):
            raise ValueError("Allocation outside league limits")
        row["target"] = {**mix, source:mix[source]-STEP, dest:mix[dest]+STEP}
        row["changes"] = (row["changes"]+[{"update":update, "from":source, "to":dest, "reason":reason}])[-6:]
        row.update(reason=reason, settling=True, windows=[])
