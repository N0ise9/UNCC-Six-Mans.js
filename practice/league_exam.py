"""Score frozen, autonomous drivers in paired RocketSim games, outside PPO."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from math import comb
from queue import Empty
from random import Random
from secrets import randbits
from time import perf_counter

from competitive_checks import driver
from league_records import evidence
from match_regulation import SECONDS, MAX_SECONDS, ZERO_PLAY
from match_rollout import MOTOR_HZ


MODES = (1, 2, 3)
PAIRINGS = ("headToHead", "candidateNexto", "championNexto")
SEEDS = 4
TOTAL = SEEDS * len(MODES) * 2 * len(PAIRINGS)
# Legacy mixed schedules retain all 72 initial assignments on resume.
# Confirmation adds eight new two-color draws per mode and revisits
# Nexto on two of those draws with both frozen drivers.
EXTRA_SEEDS = 8
EXTRA_EXTERNAL = 2
CONFIRMED = TOTAL + 2 * len(MODES) * (EXTRA_SEEDS + 2 * EXTRA_EXTERNAL)
CHAMPION_TOTAL = SEEDS * len(MODES) * 2
CHAMPION_CONFIRMED = CHAMPION_TOTAL + EXTRA_SEEDS * len(MODES) * 2
NEXTO_TOTAL = 2 * len(MODES) * 2
SCREEN_SIZE = {"legacy": TOTAL, "champion": CHAMPION_TOTAL, "nexto": NEXTO_TOTAL}
INTERVAL = 10 * MOTOR_HZ


def _indices(jobs, kind):
    """Select original game indices so a mixed checkpoint can be split exactly."""
    if kind == "legacy":
        return range(len(jobs))
    if kind == "champion":
        return [i for i, job in enumerate(jobs) if job[-1] == "headToHead"]
    if kind == "nexto":
        return [i for i, job in enumerate(jobs) if job[-1] == "candidateNexto"][:NEXTO_TOTAL]
    raise ValueError("Unknown league exam kind")


def _plan(seed, confirmation=False, *, kind="legacy"):
    rng = Random(seed)
    # Same starting draws for both colors and both visits to full-speed Nexto.
    # Interleave modes to avoid the slowest matches all starting last.
    jobs = [(size, draw, side, pairing)
            for _ in range(SEEDS) for size in MODES for draw in [rng.getrandbits(64)]
            for side in (0, 1) for pairing in PAIRINGS]
    if confirmation:
        for run in range(EXTRA_SEEDS):
            for size in MODES:
                draw = rng.getrandbits(64)
                jobs.extend((size, draw, side, p) for side in (0, 1)
                            for p in (PAIRINGS if run < EXTRA_EXTERNAL else PAIRINGS[:1]))
    return [jobs[i] for i in _indices(jobs, kind)]


def begin(candidate, champion, seed=None, *, kind="legacy"):
    """The only data kept on disk are frozen drivers, the draw and completed games."""
    if seed is None:
        seed = randbits(96)
    if kind not in SCREEN_SIZE or type(seed) is not int or seed < 0 or any(
            type(s["update"]) is not int or s["update"] < 0 for s in (candidate, champion)):
        raise ValueError("Invalid league exam identity")
    state = dict(candidate=deepcopy(candidate), champion=deepcopy(champion), seed=seed,
                 scores={}, evidence={}, activeSeconds=0., done=False)
    if kind != "legacy":
        state["kind"] = kind
    return state


def separate(state):
    """Resume mixed games on the same draws. Keep merged times in the original ledger."""
    if state.get("kind", "legacy") != "legacy":
        raise ValueError("Expected a mixed league exam")
    summary(state)  # Validate all scores, including those outside the new schedules.
    jobs = _plan(state["seed"], True)
    direct = begin(state["candidate"], state["champion"], state["seed"], kind="champion")
    # Both schedules can safely share the immutable frozen drivers. The mixed
    # clock cannot be attributed to either opponent, so start new timers.
    benchmark = dict(direct, kind="nexto", scores={}, evidence={})
    for part in (direct, benchmark):
        part["scores"] = {i: tuple(state["scores"][j])
                          for i, j in enumerate(_indices(jobs, part["kind"])) if j in state["scores"]}
        part["done"] = len(part["scores"]) == _summarize(part)[0]["total"]
    return direct, benchmark


def _game(home, candidate, champion, job, score_only=False):
    from match_exchange import Exercise
    from match_free_play import _rollout
    size, seed, side, pairing = job
    direct = champion if pairing == "championNexto" else candidate
    opponent = champion if pairing == "headToHead" else None
    exercise = Exercise("kickoff", "regulation", "self" if opponent else "Nexto", weights=opponent)
    # A null foundation disables the Academy adviser on BOTH sides, preserving
    # the GPU driver's learned raw controls, launch table and saved moves.
    return _rollout(home, None, direct, size, side, exercise, seed, SECONDS,
                    False, False, 0, exam_interval=INTERVAL, league=True, score_only=score_only)


def _score(result, job):
    size, _, side, pairing = job
    rival = "self" if pairing == "headToHead" else "Nexto"
    counts, clock = result["counts"], result["regulation"]
    ticks, overtime = clock["ticks"], clock["overtimeTicks"]
    a, b = counts["goalsFor"], counts["goalsAgainst"]
    # The overtime allowance cannot extend regulation. A sudden-death
    # winner is always one goal ahead, even on the last eligible tick.
    if (result["source"] != "regulation" or result["paths"] or result.get("complete", True) is not True or
            (result["mode"], result["side"], result["rival"]) != (size, side, rival)
            or any(type(x) is not int or x < 0 for x in
                   (ticks, overtime, a, b, counts["games"], counts["decisions"],
                    counts["wins"], counts["draws"], counts["losses"]))
            or clock["seconds"] != SECONDS or overtime > SECONDS*MOTOR_HZ
            or not SECONDS*MOTOR_HZ <= ticks-overtime <= (MAX_SECONDS-SECONDS)*MOTOR_HZ
            or a+b > min(ticks-overtime, (SECONDS+ZERO_PLAY)*MOTOR_HZ) + int(overtime > 0)
            or overtime and abs(a-b) > 1
            or counts["games"] != 1 or counts["decisions"] != ticks*size
            or (counts["wins"], counts["draws"], counts["losses"]) != (a > b, a == b, a < b)
            or a == b and overtime != SECONDS*MOTOR_HZ):
        raise ValueError("Invalid or incomplete league assessment")
    return a, b


# SimulationPool gives each persistent process a single lane. A live arena
# stays in that process between calls. Worker replacement simply replays the
# unfinished game on its original seed, never counting a partial score.
_live = None


def _slice(home, token, index, job, candidate, champion, *, collect=True):
    global _live
    if index is None:
        return None, None
    key = token, index, job
    if _live is None or _live[0] != key:
        if _live:
            _live[1].close()
        if candidate is None or (champion is None and job[-1] != "candidateNexto"):
            raise RuntimeError("Missing frozen drivers for a new match")
        score_only = not collect or index >= TOTAL or job[-1] != "candidateNexto"
        _live = key, _game(home, candidate, champion, job, score_only)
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
    if collect and index < TOTAL and job[-1] == "candidateNexto":
        return index, score, evidence(row)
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


def promising(row):
    """Advance a promising result to a fresh draw. Never promote on the screen."""
    lead, margin = _points(row), _margin(row)
    return lead >= 2 or (lead == 1 and margin > 0) or (lead == 0 and margin >= 4)


def _rows():
    return dict(modes={str(m): _stats() for m in MODES}, **_stats())


def _add(rows, mode, pairing, a, b):
    _record(rows[pairing], a, b)
    _record(rows["modes"][str(mode)][pairing], a, b)


def _decision(result, screen, fresh, pairs):
    # Only fresh head-to-head matches provide evidence for the sign test.
    # Including the results that selected this candidate would inflate its lead.
    direct, combined = fresh["headToHead"], result["headToHead"]
    if _points(direct) < 4 or _margin(direct) <= 0 or _margin(combined) <= 0:
        return False, "Champion retained. The head-to-head advantage did not hold up in confirmation."
    ahead = sum(d > 0 for d in pairs.values())
    n = sum(d != 0 for d in pairs.values())
    tail = sum(comb(n, i) for i in range(ahead, n+1))
    if n < 6 or 10*tail > 2**n:
        return False, "Champion retained. Too few consistent wins across fresh mirrored starts."
    for mode in screen["modes"]:
        first = screen["modes"][mode]["headToHead"]
        repeat = fresh["modes"][mode]["headToHead"]
        if _points(first) <= -2 and _points(repeat) <= -4:
            return False, f"Champion retained. Repeated head-to-head losses in {mode}v{mode}."
    return True, "Promoted. The candidate repeated its head-to-head advantage on fresh starts."


def strength(result):
    """One comparable 24-game result per candidate, regardless of later selection."""
    if result["completed"] != result["total"] or type(result["promote"]) is not bool:
        raise ValueError("Cannot chart a partial league assessment")
    confirmed = CHAMPION_CONFIRMED if result.get("kind") == "champion" else CONFIRMED
    screen = result["initial"] if result["total"] == confirmed else result
    if screen["headToHead"]["games"] != CHAMPION_TOTAL:
        raise ValueError("Invalid league strength sample")
    return dict(candidateUpdate=result["candidateUpdate"], championUpdate=result["championUpdate"],
                promote=result["promote"], headToHead=screen["headToHead"].copy(),
                modes={m: row["headToHead"].copy() for m, row in screen["modes"].items()})


def _summarize(state):
    """The finished prefix determines which jobs are legal, even after a restart."""
    kind = state.get("kind", "legacy")
    jobs = _plan(state["seed"], True, kind=kind)
    boundary = SCREEN_SIZE[kind]
    scores = state["scores"]
    result, screen, fresh = _rows(), _rows(), _rows()
    pairs = {}
    for index, score in scores.items():
        if (type(index) is not int or not 0 <= index < len(jobs)
                or not isinstance(score, (list, tuple)) or len(score) != 2
                or any(type(x) is not int or x < 0 for x in score)):
            raise ValueError("Invalid league score")
        size, seed, _, pairing = jobs[index]
        _add(result, size, pairing, *score)
        _add(screen if index < boundary else fresh, size, pairing, *score)
        if index >= boundary and pairing == "headToHead":
            key = size, seed
            a, b = score
            pairs[key] = pairs.get(key, 0) + (a > b) - (a < b)
    confirm = (kind != "nexto" and all(i in scores for i in range(boundary))
               and promising(screen["headToHead"]))
    if not confirm and any(i >= boundary for i in scores):
        raise ValueError("Unexpected confirmation before a qualifying screen")
    result.update(candidateUpdate=state["candidate"]["update"], championUpdate=state["champion"]["update"],
                  completed=len(scores), total=len(jobs) if confirm else boundary, promote=None,
                  phase="confirmation" if confirm else "screen",
                  reason=("Testing the same candidate on fresh mirrored starts." if confirm else
                          "Comparing frozen drivers over complete games."))
    if kind != "legacy":
        result["kind"] = kind
    if kind == "nexto":
        result.update(phase="benchmark", reason="Measuring the candidate against Nexto.")
    if "activeSeconds" in state:
        result["activeSeconds"] = int(state["activeSeconds"])
    if "handoff" in state["candidate"]:
        result["handoff"] = deepcopy(state["candidate"]["handoff"])
    if confirm:
        result["initial"] = screen
    return result, screen, fresh, pairs


def summary(state):
    result, screen, fresh, pairs = _summarize(state)
    if state["done"] is not (result["completed"] == result["total"]):
        raise ValueError("Inconsistent league exam progress")
    if state["done"]:
        if result["phase"] == "benchmark":
            result["reason"] = "Nexto benchmark complete."
        elif result["phase"] == "screen":
            result.update(promote=False, reason="Champion retained. No head-to-head lead worth confirming.")
        else:
            result["promote"], result["reason"] = _decision(result, screen, fresh, pairs)
    return result


class Examiner:
    """One asynchronous round at a time, with independently paced workers."""
    def __init__(self, home, pool):
        self.home, self.pool = home, pool
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="League-exams")
        self.future = self.state = self.round = None

    def schedule(self, state, workers):
        from league_workers import Round
        if not 1 <= workers <= self.pool.workers:
            raise ValueError("Invalid league worker count")
        if self.future is not None:
            if self.state is not state:
                raise ValueError("League assessment changed during a round")
            self.round.workers = workers
            return
        if state["done"]:
            return
        self.limit = summary(state)["total"]
        self.state = state
        kind = state.get("kind", "legacy")
        jobs = _plan(state["seed"], self.limit > SCREEN_SIZE[kind], kind=kind)
        drivers = driver(state["candidate"]), None if kind == "nexto" else driver(state["champion"])
        play = partial(_slice, collect=False) if kind == "nexto" else _slice
        self.round = Round(self.pool, workers, jobs, state["scores"], play,
                           self.home, randbits(96), drivers)
        self.started = perf_counter()
        self.future = self.executor.submit(self.round.run)

    def poll(self, state, wait=False):
        if self.future is None:
            return False
        if state is not self.state:
            raise ValueError("League assessment changed during a round")
        if wait:
            # Pause after at most the current short slice on each worker.
            self.round.stop.set()
        finished = wait or self.future.done()
        if finished:
            self.future.result()
        count = 0
        while True:
            try:
                index, score, *stats = self.round.ready.get_nowait()
            except Empty:
                break
            if index in state["scores"]:
                raise ValueError("Duplicate league game")
            if stats:
                if (len(stats) != 1 or state.get("kind", "legacy") != "legacy"
                        or index >= TOTAL or self.round.jobs[index][-1] != "candidateNexto"):
                    raise ValueError("Unexpected league skill evidence")
                state.setdefault("evidence", {})[index] = stats[0]
            state["scores"][index] = score
            count += 1
        if len(state["scores"]) == self.limit:
            # Join the last producer before extending a screen or advancing
            # to another driver. All submitted matches must be accounted for.
            self.future.result()
            finished = True
            state["done"] = self.limit == _summarize(state)[0]["total"]
        if "activeSeconds" in state:
            now = perf_counter()
            state["activeSeconds"] += now-self.started
            self.started = now
        if finished:
            self.future = self.round = None
        if count:
            self.pool.completed(False, min(count, self.pool.workers))
        return bool(count)

    def close(self):
        if self.round is not None:
            self.round.stop.set()
        self.executor.shutdown(wait=True, cancel_futures=True)
