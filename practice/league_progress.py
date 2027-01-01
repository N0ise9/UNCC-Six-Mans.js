"""Diagnostics on frozen decisions. No benchmark result enters a learning objective."""
from math import isfinite
import logging

from league_design_check import packet
from league_progress_replay import ReplayBenchmark
from league_progress_drills import DrillWorker

INTERVAL = 100
RECENT, ARCHIVE = 96, 64
DRILLS = dict(approaches=120, recovery=18, defense=24, positioning=24)
PACED = dict(**DRILLS, quickApproach=120, quickRecovery=18)
AXES = ("steer", "throttle", "pitch", "yaw", "roll")


def replay_scores(result):
    """Derive comparable rates from the pooled events, never averages of percentages."""
    scores = {k: result.get(k) for k in (*AXES, "buttons")}
    scores["changes"] = result["changes"]["mae"]
    plan = result["planning"]
    if plan["games"] != 9:
        raise ValueError("Incomplete progress sample")
    for key, row in plan["timing"].items():
        hits, starts, guesses = (row[k] for k in ("matched", "presses", "predicted"))
        if starts:
            scores[key] = round(2*hits/(starts+guesses), 6)
            scores[key+"Recall"] = round(hits/starts, 6)
        if guesses:
            scores[key+"Precision"] = round(hits/guesses, 6)
    for window in plan["horizons"]:
        scores["forecast"+str(window["ms"])] = window["brier"]
    jump = result.get("secondJump")
    if jump and jump["games"] == 9:
        if jump["presses"]:
            scores["secondTiming"] = round(2*jump["timed"]/(jump["presses"]+jump["predicted"]), 6)
        for name, hits, total in (("dodge", "matchedDirectional", "directional"),
                                  ("doubleJump", "matchedNeutral", "neutral"),
                                  ("preserve", "falsePress", "waits"),
                                  ("backError", "falseBack", "waits")):
            if jump[total]:
                rate = jump[hits]/jump[total]
                scores[name] = round(1.-rate if name == "preserve" else rate, 6)
    return {k: value for k, value in scores.items() if value is not None and isfinite(value)}


def record(state, trained, scores):
    rows, best = state["rows"], state["best"]
    if not rows or trained > rows[-1]["trained"]:
        rows.append(dict(trained=trained, values={}))
    row = next(r for r in reversed(rows) if r["trained"] == trained)
    for key, value in scores.items():
        row["values"][key] = value
        lower = key in (*AXES, "changes", "backError") or key.startswith("forecast")
        if key not in best or (value < best[key]["value"] if lower else value > best[key]["value"]):
            best[key] = dict(value=value, trained=trained)
    # Retain the first and most recent checks, thinning only older samples.
    # Preserve lifetime records even when their original point ages out.
    if len(rows) > ARCHIVE+RECENT:
        old = rows[:-RECENT]
        remove = min(range(1, len(old)), key=lambda i: rows[i+1]["trained"]-rows[i-1]["trained"])
        del rows[remove]


class Progress:
    """Advance on actual training replays, including during a parallel league exam."""
    def __init__(self, home, search):
        self.home, self.search = home, search
        self.state = search.setdefault("progress", dict(version=1, interval=INTERVAL, games=9,
            rows=[], best={}, next=search["trained"]))
        self.worker = DrillWorker()
        self.replays = None
        # A pause can interrupt a background drill. Never relabel a later
        # model's test with the generation of the interrupted one.
        pending = self.state.pop("pending", None)
        if pending == search["trained"]:
            self.state["next"] = pending
        elif pending is not None:
            self.state["drillIssue"] = True

    def poll(self):
        state = self.state
        if "pending" not in state:
            return
        try:
            result = self.worker.poll()
            if result is None:
                return
            update, scores = result
            trained = state["pending"]
            if (update != self.search["offset"]+trained or set(scores) not in (DRILLS.keys(), PACED.keys())
                    or any(type(n) is not int or not 0 <= n <= PACED[k] for k, n in scores.items())
                    or scores.get("quickApproach", 0) > scores["approaches"]
                    or scores.get("quickRecovery", 0) > scores["recovery"]):
                raise ValueError("Unexpected driving benchmark result")
            record(state, trained, scores)
            state.pop("drillIssue", None)
        except Exception:
            logging.exception("Skipping incomplete driving benchmark")
            state["drillIssue"] = True
        state.pop("pending")

    def tick(self, student, inverse, template):
        self.poll()
        state, trained = self.state, self.search["trained"]
        if trained < state["next"]:
            return
        state["next"] = trained+INTERVAL
        # The two paths can fail independently. A missing archive or low
        # memory must not stop the trainer or substitute easier examples.
        try:
            if self.replays is None:
                self.replays = ReplayBenchmark(self.home, state.get("keys"))
            result = self.replays.measure(student, inverse)
            values = replay_scores(result)
            if result.get("secondJump", {}).get("games") == 9:
                state["secondJump"] = dict(result["secondJump"], trained=trained)
            state["keys"] = self.replays.keys
            record(state, trained, values)
            state.pop("replayIssue", None)
        except Exception:
            logging.exception("Skipping incomplete replay benchmark")
            state["replayIssue"] = True
        if self.worker.busy:
            state["drillIssue"] = True
            return
        try:
            frozen = packet(student.model, self.search["offset"]+trained, template)
            self.worker.submit(frozen)
            state["pending"] = trained
        except Exception:
            logging.exception("Unable to start driving benchmark")
            state["drillIssue"] = True

    def close(self):
        self.worker.close()
