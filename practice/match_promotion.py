"""A frozen LAN incumbent and challenger, independent of training games and PPO."""
from collections import Counter
from copy import deepcopy

from match_freedom import Direct
from match_controls import _moves, _validate

SIDES = ("incumbent", "challenger")
STATS = ("games", "wins", "draws", "losses", "goalsFor", "goalsAgainst", "shots", "saves", "openTouches")
HISTORY = 32


def _store(actor):
    if actor is None:
        return None
    import torch
    direct = isinstance(actor, Direct)
    arrays = actor.weights if direct else actor
    moves = actor.moves.arrays() if direct and actor.moves else ()
    return dict(direct=direct, controls=[torch.from_numpy(a.copy()) for a in arrays],
                moves=[torch.from_numpy(a.copy()) for a in moves])


def _load(row):
    if row is None:
        return None
    def unpack(items):
        parts = tuple(t.detach().cpu().numpy().copy() for t in items)
        for a in parts:
            a.flags.writeable = False
        return parts
    controls = unpack(row["controls"])
    _validate(controls)
    if row["direct"]:
        return Direct(controls, _moves(unpack(row["moves"])) if row["moves"] else None)
    if row["moves"]:
        raise ValueError("Unexpected Assisted movement state")
    return controls


def schedule(generation, nexto):
    # Match each opponent, mode, spawn and side. Neither driver supplies the opponent.
    for mode in (1, 2, 3):
        for k, rival in enumerate(("protected", "Nexto") if nexto else ("protected",)):
            seed = (1 << 146) + generation*16 + mode*2+k
            for side in (0, 1):
                for driver in SIDES:
                    yield driver, mode, side, rival, seed


def _score(games, driver):
    result = Counter()
    for g in games:
        if g["driver"] == driver:
            result.update(g["stats"])
    return {k: result[k] for k in STATS}


def _compare(games):
    def score(driver):
        row = _score(games, driver)
        return row["wins"]-row["losses"], row["goalsFor"]-row["goalsAgainst"]
    left, right = map(score, SIDES)
    return int(right > left)-int(right < left)


def verdict(games):
    # Protect against one runaway score deciding the entire promotion.
    modes = [_compare([g for g in games if g["mode"] == i]) for i in (1, 2, 3)]
    competitive = _compare([g for g in games if g["rival"] == "Nexto"])
    return (_compare(games) > 0 and modes.count(1) >= 2 and competitive >= 0), modes, competitive


def _remember(p):
    """Keep summaries only. Older checkpoints may have just the last verdict."""
    history = p.get("history")
    if not isinstance(history, list):
        history = []
    last = p.get("last")
    if not isinstance(last, dict):
        p["history"] = history[-HISTORY:]
        return
    # Refreshing on resume must not count the most recent verdict twice.
    older = [row for row in history[-HISTORY:] if isinstance(row, dict)
             and row.get("generation") != last.get("generation")]
    summary = {k: v for k, v in last.items() if k != "results"}
    p["history"] = (older + [summary])[-HISTORY:]


class Promotion:
    """Each checkpoint keeps finished games and both policies. Restart just the unfinished game."""
    def __init__(self, report, saved):
        self.report = report
        self.active = None
        self.incumbent = self.challenger = None
        self.games = []
        if saved is None:
            if "promotion" in report:
                raise ValueError("Missing frozen LAN driver")
            return
        p = report["promotion"]
        if saved["version"] != 1 or p["version"] != 1:
            raise ValueError("Unknown LAN comparison format")
        self.incumbent = _load(saved["incumbent"])
        self.challenger = _load(saved["challenger"])
        self.games = list(saved["games"])
        if (self.incumbent is None or isinstance(self.incumbent, Direct) != report["selected"]
                or (self.challenger is not None) != ("trial" in p)):
            raise ValueError("Inconsistent frozen LAN driver")
        if self.challenger is not None:
            t = p["trial"]
            plan = list(schedule(t["generation"], t["nexto"]))
            if (isinstance(self.challenger, Direct) != t["autonomous"]
                    or len(self.games) != t["completed"] or len(self.games) >= len(plan)
                    or any((g["driver"], g["mode"], g["side"], g["rival"]) != plan[i][:4]
                           for i, g in enumerate(self.games))):
                raise ValueError("Inconsistent LAN comparison")
            t.pop("current", None)
            # The checkpoint's adjudicated games are authoritative, even
            # when restoring an exam started before the dashboard tracked it.
            t["results"] = deepcopy(self.games)
        elif self.games:
            raise ValueError("Orphaned LAN results")
        _remember(p)

    def state(self):
        if self.incumbent is None:
            return None
        return dict(version=1, incumbent=_store(self.incumbent), challenger=_store(self.challenger),
                    games=list(self.games))

    def install(self, generation, updates, actor):
        if self.incumbent is None:
            self.incumbent = actor
            self.report["promotion"] = dict(version=1, generation=generation, updates=updates,
                nominee=isinstance(actor, Direct), rounds=0, promotions=0, history=[])

    def nominate(self, generation, updates, actor, nexto):
        p = self.report["promotion"]
        if self.challenger is not None or generation <= p["generation"]:
            return
        self.challenger = actor
        p["trial"] = dict(generation=generation, updates=updates, autonomous=isinstance(actor, Direct),
                          nexto=nexto, completed=0, total=len(list(schedule(generation, nexto))), results=[])

    def advance(self, home, foundation, generation, nexto):
        if self.challenger is None:
            return
        from match_free_play import exam
        p = self.report["promotion"]
        t = p["trial"]
        if t["nexto"] != nexto:
            # Never pool a changed opponent line-up with the earlier comparison.
            self.active = self.challenger = None
            self.games.clear()
            del p["trial"]
            return
        plan = list(schedule(t["generation"], nexto))
        driver, mode, side, rival, seed = plan[len(self.games)]
        if self.active is None:
            actor = self.incumbent if driver == "incumbent" else self.challenger
            self.active = exam(home, foundation, actor, mode, side, rival, seed)
        outcome = next(self.active)
        if "remaining" in outcome:
            t["current"] = dict(driver=driver, mode=mode, side=side, rival=rival, **outcome)
            return
        self.active.close()
        self.active = None
        row = outcome["counts"]
        clock = outcome["regulation"]
        if (outcome["paths"] or clock["seconds"] != 300 or clock["ticks"] < 4500 + clock["overtimeTicks"]
                or row["games"] != 1 or sum(row.get(k, 0) for k in ("wins", "draws", "losses")) != 1
                or (outcome["mode"], outcome["side"], outcome["rival"]) != (mode, side, rival)):
            raise ValueError("Incomplete LAN challenger game")
        self.games.append(dict(driver=driver, mode=mode, side=side, rival=rival,
                               stats={k: int(row.get(k, 0)) for k in STATS}))
        t.pop("current", None)
        t["completed"] = len(self.games)
        t["results"] = deepcopy(self.games)
        if len(self.games) != len(plan):
            return
        improved, modes, competitive = verdict(self.games)
        p["last"] = dict(t, finished=generation, previous=p["generation"], promoted=improved,
                         modes=modes, competitive=competitive,
                         **{name: _score(self.games, name) for name in SIDES})
        _remember(p)
        p["rounds"] += 1
        if improved:
            self.incumbent = self.challenger
            p.update(generation=t["generation"], updates=t["updates"], promotions=p["promotions"]+1)
            self.report.update(selected=t["autonomous"], switchedAt=generation)
        self.games.clear()
        self.challenger = None
        del p["trial"]
