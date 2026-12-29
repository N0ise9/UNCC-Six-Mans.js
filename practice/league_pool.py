"""Small set of tested policies kept beyond the rolling opponent history.

Only frozen drivers enter the historical sparring slot. Match seeds, controls
and observations from their assessments never enter a practice rollout.
"""
from copy import deepcopy


CAPACITY = 6
SPECIALISTS = 18
MODES = ("1", "2", "3")


def _record(row):
    games, wins, losses, draws, scored, conceded = (
        row[k] for k in ("games", "wins", "losses", "draws", "goalsFor", "goalsAgainst"))
    if (any(type(n) is not int or n < 0 for n in (games, wins, losses, draws, scored, conceded))
            or games != wins+losses+draws):
        raise ValueError("Invalid sparring record")
    return games, wins-losses, scored-conceded


def _validate(entry):
    update, against = entry["snapshot"]["update"], entry["against"]
    scores = entry["scores"]
    if (type(update) is not int or type(against) is not int or not 0 <= against < update
            or type(entry["promoted"]) is not bool or len(scores) != 4
            or any(type(n) is not int for row in scores for n in row)
            or any(len(row) != 3 or row[0] < 8 or row[0] % 2 or abs(row[1]) > row[0] for row in scores)
            or len({row[0] for row in scores[1:]}) != 1
            or tuple(scores[0]) != tuple(map(sum, zip(*scores[1:])))):
        raise ValueError("Inconsistent frozen sparring policy")


def _strong(entry):
    # A winning performance against the reigning driver, or a particularly
    # strong mode, merits another opponent. This does not award a promotion.
    overall, *modes = entry["scores"]
    return (entry["promoted"] or
            (overall[1] >= 2 and overall[2] > 0) or
            any(4*edge >= games and edge >= 3 and goals > 0 for games, edge, goals in modes))


def _select(entries):
    """Reserve the best all-round and per-mode performances, then rotate in
    a recent winner and the newest qualifying challenger. One copy per update.
    """
    def rank(entry, mode=0):
        games, edge, goals = entry["scores"][mode]
        # Shrink small samples toward even play. A large score in a single
        # match cannot outrank a stronger win record over equal sample sizes.
        return edge/(games+12), goals/games, entry["against"], entry["snapshot"]["update"]

    kept = {}

    def keep(entry):
        if len(kept) < CAPACITY:
            kept[entry["snapshot"]["update"]] = entry

    for index in range(4):
        keep(max(entries, key=lambda row: rank(row, index)))
    newest = sorted(entries, key=lambda row: row["snapshot"]["update"], reverse=True)
    winner = next((row for row in newest if row["promoted"]), None)
    if winner:
        keep(winner)
    keep(newest[0])
    for entry in sorted(entries, key=rank, reverse=True):
        keep(entry)
    return [kept[key] for key in sorted(kept)]


class Pool:
    def __init__(self, saved=None, *, history=(), exams=(), champion=None):
        self.entries, self.last = [], {}
        if saved is None:
            # Old checkpoints contain scores for more generations than they
            # contain weights. Never infer a missing snapshot from a neighbor.
            available = {s["update"]: s for s in history}
            if champion is not None:
                available[champion["update"]] = champion
            for result in exams:
                tested = available.get(result["candidateUpdate"])
                if tested is not None:
                    self.consider(tested, result)
            return
        self.entries, self.last = saved["entries"], saved["last"]
        if (saved["version"] != 1 or len(self.entries) > CAPACITY or len(self.last) > 8+CAPACITY+SPECIALISTS
                or any(type(k) is not int or type(v) is not int or v < 0 for k, v in self.last.items())):
            raise ValueError("Invalid sparring pool checkpoint")
        for entry in self.entries:
            _validate(entry)
        updates = [s["update"] for s in self.snapshots]
        if updates != sorted(set(updates)):
            raise ValueError("Duplicate or unordered sparring policies")

    @property
    def snapshots(self):
        return [row["snapshot"] for row in self.entries]

    def state(self):
        return dict(version=1, entries=self.entries, last=self.last)

    def consider(self, tested, result):
        if (tested["update"] != result["candidateUpdate"] or result["completed"] != result["total"]
                or type(result["promote"]) is not bool):
            raise ValueError("Expected a completed assessment of this frozen driver")
        scores = [_record(row["headToHead"]) for row in (result, *(result["modes"][m] for m in MODES))]
        entry = dict(snapshot=tested, scores=scores, promoted=result["promote"], against=result["championUpdate"])
        _validate(entry)
        if _strong(entry) and all(tested["update"] != s["update"] for s in self.snapshots):
            # Keep the actor, movement proposals and control cadence together.
            entry["snapshot"] = deepcopy(tested)
            self.entries = _select([*self.entries, entry])

    def roster(self, history, skills=()):
        """Preserve existing indices, then append distinct record holders in
        update order so reconstructing a checkpoint selects the same policy.
        """
        recent = {s["update"] for s in history}
        extra = {s["update"]: s for s in skills}
        if len(extra) > SPECIALISTS:
            raise ValueError("Too many distinct record holders")
        roster = [*history, *(s for s in self.snapshots if s["update"] not in recent)]
        roster.extend(extra[k] for k in sorted(extra.keys() - {s["update"] for s in roster}))
        return roster

    def choose(self, history, champion, comparison, skills=()):
        """Alternate pools. Within each, prefer the least recently used.

        Cycling through list indices would repeatedly skip opponents as the
        eight-entry history shifts. Identify each policy by its frozen update.
        """
        skills = tuple(skills)
        roster = self.roster(history, skills)
        indices = {s["update"]: i for i, s in enumerate(roster) if s["update"] != champion["update"]}
        if not indices:
            return 0  # The initial champion can be the only available driver.
        # A record holder also present in both other lists still has only
        # one turn in the rotation. The reigning champion has a dedicated slot.
        specialists = {s["update"] for s in skills} & indices.keys()
        retained = ({s["update"] for s in self.snapshots} & indices.keys()) - specialists
        recent = indices.keys() - retained - specialists
        if specialists:
            preferred = (specialists, retained, recent)[comparison % 3]
        else:
            preferred = retained if comparison % 2 else recent
        chosen = min(preferred or indices, key=lambda k: (self.last.get(k, -1), -k))
        self.last = {k: v for k, v in self.last.items() if k in indices}
        self.last[chosen] = comparison
        return indices[chosen]

    def report(self, history, champion, index, skills=()):
        reigning = champion["update"]
        recent = {s["update"] for s in history} - {reigning}
        retained = {s["update"] for s in self.snapshots} - {reigning}
        skills = tuple(skills)
        specialists = {s["update"] for s in skills} - {reigning}
        selected = self.roster(history, skills)[index]["update"]
        return dict(recent=len(recent), retained=len(retained), capacity=CAPACITY,
                    distinct=len(recent | retained), updates=sorted(retained),
                    selected="specialist" if selected in specialists else
                    "retained" if selected in retained else "recent")
