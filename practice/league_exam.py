"""Score frozen, autonomous drivers in paired RocketSim games, outside PPO."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from math import comb
from random import Random
from secrets import randbits

from competitive_checks import driver
from match_regulation import SECONDS, MAX_SECONDS
from match_rollout import MOTOR_HZ


MODES = (1, 2, 3)
PAIRINGS = ("headToHead", "candidateNexto", "championNexto")
SEEDS = 4
TOTAL = SEEDS * len(MODES) * 2 * len(PAIRINGS)
INTERVAL = 10 * MOTOR_HZ


def _plan(seed):
    rng = Random(seed)
    # Same starting draws for both colors and both visits to full-speed Nexto.
    # Interleave modes to avoid the slowest matches all starting last.
    return [(size, draw, side, pairing)
            for _ in range(SEEDS) for size in MODES for draw in [rng.getrandbits(64)]
            for side in (0, 1) for pairing in PAIRINGS]


def begin(candidate, champion, seed=None):
    """The only data kept on disk are frozen drivers, the draw and completed games."""
    if seed is None:
        seed = randbits(96)
    if type(seed) is not int or seed < 0 or any(
            type(s["update"]) is not int or s["update"] < 0 for s in (candidate, champion)):
        raise ValueError("Invalid league exam identity")
    return dict(candidate=deepcopy(candidate), champion=deepcopy(champion), seed=seed,
                scores={}, done=False)


def _game(home, candidate, champion, job):
    from match_exchange import Exercise
    from match_free_play import _rollout
    size, seed, side, pairing = job
    direct = champion if pairing == "championNexto" else candidate
    opponent = champion if pairing == "headToHead" else None
    exercise = Exercise("kickoff", "regulation", "self" if opponent else "Nexto", weights=opponent)
    # A null foundation disables the Academy adviser on BOTH sides, preserving
    # the GPU driver's learned raw controls, launch table and saved moves.
    return _rollout(home, None, direct, size, side, exercise, seed, SECONDS,
                    False, False, 0, exam_interval=INTERVAL)


def _score(result, job):
    size, _, side, pairing = job
    rival = "self" if pairing == "headToHead" else "Nexto"
    counts, clock = result["counts"], result["regulation"]
    ticks = clock["ticks"]
    a, b = counts["goalsFor"], counts["goalsAgainst"]
    if (result["source"] != "regulation" or result["paths"] or
            (result["mode"], result["side"], result["rival"]) != (size, side, rival)
            or clock["seconds"] != SECONDS or not 0 <= clock["overtimeTicks"] <= SECONDS*MOTOR_HZ
            or not SECONDS*MOTOR_HZ + clock["overtimeTicks"] <= ticks <= MAX_SECONDS*MOTOR_HZ
            or counts["games"] != 1 or counts["decisions"] != ticks*size
            or any(type(x) is not int or x < 0 for x in (a, b))
            or (counts["wins"], counts["draws"], counts["losses"]) != (a > b, a == b, a < b)
            or a == b and clock["overtimeTicks"] != SECONDS*MOTOR_HZ):
        raise ValueError("Invalid or incomplete league assessment")
    return a, b


# SimulationPool gives each persistent process a single lane. A live arena
# stays in that process between calls. Worker replacement simply replays the
# unfinished game on its original seed, never counting a partial score.
_live = None


def _slice(home, token, index, job, candidate, champion):
    global _live
    if index is None:
        return None, None
    key = token, index, job
    if _live is None or _live[0] != key:
        if _live:
            _live[1].close()
        _live = key, _game(home, candidate, champion, job)
    match = _live[1]
    try:
        row = next(match)
        if "remaining" in row:
            return index, None
        score = _score(row, job)
    except BaseException:
        match.close()
        _live = None
        raise
    match.close()
    _live = None
    return index, score


def _stats():
    return {key: dict(games=0, wins=0, losses=0, draws=0, goalsFor=0, goalsAgainst=0)
            for key in PAIRINGS}


def _record(row, a, b):
    row["games"] += 1
    row["goalsFor"] += a
    row["goalsAgainst"] += b
    row["wins" if a > b else "losses" if a < b else "draws"] += 1


def _points(row):
    return row["wins"]-row["losses"]


def _margin(row):
    return row["goalsFor"]-row["goalsAgainst"]


def _regression(stats, allowance, goals):
    new, old = stats["candidateNexto"], stats["championNexto"]
    difference = _points(new)-_points(old)
    return difference < -allowance or (difference <= 0 and _margin(new) < _margin(old)-goals)


def _decision(result, pairs):
    # A modest direct gain cannot hide a substantial loss to an external
    # opponent. Small goal swings alone are not a veto.
    if _regression(result, 2, 24):
        return False, "Champion retained. Results against Nexto declined."
    if any(_points(row["headToHead"]) < -2 or _regression(row, 2, 12)
           for row in result["modes"].values()):
        return False, "Champion retained. A mode regressed."
    # Count a seed only once, even if both colors reproduced the same result.
    # Require a meaningful direct lead, a positive goal margin and a one-sided
    # sign-test tail <= .10 over non-tied mirrored head-to-head starts.
    head = result["headToHead"]
    ahead = sum(d > 0 for d in pairs.values())
    n = sum(d != 0 for d in pairs.values())
    tail = sum(comb(n, i) for i in range(ahead, n+1))
    if _points(head) < 4 or _margin(head) <= 0 or 10*tail > 2**n:
        return False, "Champion retained. Too few consistent wins across mirrored starts."
    return True, "Candidate improved across mirrored matchups."


def summary(state):
    """Aggregate completed matches only. Omit seeds, weights and raw results."""
    jobs = _plan(state["seed"])
    scores = state["scores"]
    if state["done"] != (len(scores) == TOTAL):
        raise ValueError("Inconsistent league exam progress")
    result = dict(candidateUpdate=state["candidate"]["update"], championUpdate=state["champion"]["update"],
                  completed=len(scores), total=TOTAL, promote=None,
                  reason="Comparing frozen drivers over complete games.",
                  modes={str(m): _stats() for m in MODES}, **_stats())
    pairs = {}
    for index, (a, b) in scores.items():
        if (type(index) is not int or not 0 <= index < TOTAL
                or any(type(x) is not int or x < 0 for x in (a, b))):
            raise ValueError("Invalid league score")
        size, seed, _, pairing = jobs[index]
        _record(result[pairing], a, b)
        _record(result["modes"][str(size)][pairing], a, b)
        if pairing == "headToHead":
            key = size, seed
            pairs[key] = pairs.get(key, 0) + (a > b) - (a < b)
    if state["done"]:
        result["promote"], result["reason"] = _decision(result, pairs)
    return result


class Examiner:
    """At most one asynchronous slice per lane. Only the caller mutates state."""
    def __init__(self, home, pool):
        self.home, self.pool = home, pool
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="League-exams")
        self.future = self.state = None

    def schedule(self, state, workers):
        if self.future is not None or state["done"]:
            return
        if not 1 <= workers <= self.pool.workers:
            raise ValueError("Invalid league worker count")
        if self.state is not state:
            summary(state)
            self.state, self.token = state, randbits(96)
            self.drivers = driver(state["candidate"]), driver(state["champion"])
            self.jobs = _plan(state["seed"])
            self.lanes = [None]*self.pool.workers
        active = set(self.lanes)
        upcoming = iter(i for i in range(TOTAL) if i not in active and i not in state["scores"])
        for i in range(workers):
            if self.lanes[i] is None:
                self.lanes[i] = next(upcoming, None)
        # Reassign a parked match only if a worker-count reduction would
        # otherwise strand it. Never compact active lanes at the end of a
        # wave. Doing so resets every remaining match on a different process.
        parked = (j for j in range(workers, self.pool.workers) if self.lanes[j] is not None)
        for i in range(workers):
            if self.lanes[i] is None:
                j = next(parked, None)
                if j is None:
                    break
                self.lanes[i], self.lanes[j] = self.lanes[j], None
        self.indices = self.lanes[:workers]
        while self.indices[-1] is None:
            self.indices.pop()
        jobs = [(self.home, self.token, i, self.jobs[i], *self.drivers) if i is not None
                else (None,)*6 for i in self.indices]
        self.future = self.executor.submit(self.pool.wave, _slice, jobs)

    def poll(self, state, wait=False):
        if self.future is None or (not wait and not self.future.done()):
            return False
        if state is not self.state:
            raise ValueError("League assessment changed during a worker wave")
        rows = self.future.result()
        if [i for i, _ in rows] != self.indices:
            raise ValueError("Unexpected league result order")
        self.future = None
        for lane, (index, score) in enumerate(rows):
            if score is not None:
                if index in state["scores"]:
                    raise ValueError("Duplicate league game")
                state["scores"][index] = score
                self.lanes[lane] = None
        state["done"] = len(state["scores"]) == TOTAL
        self.pool.completed(False, sum(i is not None for i in self.indices))
        return True

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
