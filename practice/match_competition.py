"""Continuous regulation lanes with bounded, outcome-triggered personal retries."""
from concurrent.futures import wait
from dataclasses import replace

import match_brain

from match_exchange import Exercise
from match_priorities import METRICS
from match_rollout import MOTOR_HZ
from match_self_review import Bank

TARGET = 85
WINDOW = 18*MOTOR_HZ
RETRY_SECONDS = 8
DRIVERS = ("assisted", "autonomous")
RIVALS = ("Nexto", "self", "protected", "standard")


def _record(scores):
    return dict(games=len(scores), wins=sum(a > b for a, b in scores),
                draws=sum(a == b for a, b in scores), losses=sum(a < b for a, b in scores),
                goalsFor=sum(a for a, _ in scores), goalsAgainst=sum(b for _, b in scores))


def _row():
    return dict(**_record([]), decisions=0, fullDecisions=0, opponents=dict.fromkeys(RIVALS, 0),
                liveGames=[], laneGames=[0, 0], recentNexto=[], nexto=_record([]))


def _check(game, expected):
    mode, side, rival, offset = expected
    clock, counts = game["regulation"], game["counts"]
    length = clock["ticks"]-offset
    done = game["complete"]
    if (game["firstTick"] != offset or length <= 0 or game["mode"] != mode
            or game["side"] != side or game["rival"] != rival or game["source"] != "regulation"
            or counts["decisions"] != mode*length or counts["games"] != int(done)
            or len(game["paths"]) != mode or any(len(p) != length for p in game["paths"])
            or clock["seconds"] != 300 or clock["kickoffs"] < 1
            or (done and (clock["ticks"] < 300*MOTOR_HZ+clock["overtimeTicks"]
                          or not all(p[-1][2] for p in game["paths"])))):
        raise ValueError("Invalid regulation experience")


def _record_game(row, game):
    side, clock, rival = game["side"], game["regulation"], game["rival"]
    gf, ga = game["score"][side], game["score"][1-side]
    info = dict(mode=game["mode"], side=side, rival=rival, goalsFor=gf, goalsAgainst=ga)
    row["fullDecisions"] += game["counts"]["decisions"]
    if not game["complete"]:
        row["liveGames"].append(dict(**info, remaining=game["remaining"], overtime=game["overtime"]))
        return
    # Include the final score once. Never add running scoreboards together.
    for key, value in _record([(gf, ga)]).items():
        row[key] += value
    row["opponents"][rival] += 1
    row["last"] = dict(**info, touches=game["touches"], decisions=game["mode"]*clock["ticks"],
                       overtimeTicks=clock["overtimeTicks"], kickoffs=clock["kickoffs"], capped=clock["capped"])
    if rival == "Nexto":
        row["recentNexto"] = (row["recentNexto"]+[(gf, ga)])[-20:]
        row["nexto"] = _record(row["recentNexto"])


def _exercise(start, source, rival, standard, actor):
    fixed = actor if rival == "self" else standard if rival == "standard" else None
    return Exercise(start, source, rival, fixed)


class Competition:
    """Only completed games and trained decision counts survive a trainer restart."""
    def __init__(self, independent, pool, generation):
        self.player, self.pool = independent, pool
        self.running = {}
        self.banks = {name: Bank() for name in DRIVERS}
        self.report = independent.report.setdefault("matchPlay", dict(
            version=1, started=generation, target=TARGET, assisted=_row(), autonomous=_row(),
            review=dict(pending=0, found=0, tried=0, improved=0)))
        if self.report["version"] != 1:
            raise ValueError("Incompatible match training history")
        self.report.setdefault("priorities", dict(version=1, started=generation, **dict.fromkeys(METRICS, 0)))
        self.clear()

    def clear(self):
        self.report["review"]["pending"] = 0
        for name in DRIVERS:
            self.report[name]["liveGames"] = []

    def start(self, home, standard, generation, nexto, heartbeat):
        self.generation = generation
        self.home = home
        self.standard = standard
        self.actors = dict(assisted=self.player.learner.export(),
                           autonomous=self.player.autonomy.learner.export())
        schedules = []
        for i, name in enumerate(DRIVERS):
            actor = self.actors[name]
            for j in range(self.pool.lanes):
                slot = i*self.pool.lanes+j
                start = None
                if slot not in self.running:
                    # Same series of modes and opponents for each learner. A
                    # frozen opponent holds its original policy until full time.
                    index = self.report[name]["laneGames"][j]*self.pool.lanes+j
                    mode = 1+index % 3
                    side = (index//3 + index//12) % 2
                    rival = RIVALS[index % len(RIVALS)]
                    if rival == "Nexto" and not nexto:
                        rival = "protected" if index % 8 else "standard"
                    exercise = _exercise("kickoff", "regulation", rival, standard, actor)
                    if name == "autonomous" and j == 0:
                        exercise = replace(exercise, monitor=True)
                    # Unique start IDs even after a checkpoint interrupted a field.
                    seed = (1 << 132)+generation*8+j
                    start = home, self.player.reference, mode, side, exercise, seed, WINDOW
                    self.running[slot] = (mode, side, rival, 0)
                local = self.running[slot][2] == "Nexto" or slot >= self.pool.reserved
                schedules.append((local, slot, start, actor))
        self.jobs = {}
        # Put every available physics worker to work before native inference.
        for local, slot, start, actor in sorted(schedules):
            if local:
                heartbeat()
            self.jobs[slot] = self.pool.submit(slot, start, actor)

    def finish(self, submit, heartbeat):
        pending = tuple(self.jobs.values())
        while wait(pending, timeout=5).not_done:
            heartbeat()
        batches = []
        for i, name in enumerate(DRIVERS):
            jobs, bank, row = [], self.banks[name], self.report[name]
            row["liveGames"] = []
            review = self.report["review"] if name == "autonomous" else None
            for j in range(self.pool.lanes):
                slot = i*self.pool.lanes+j
                future = self.jobs[slot]
                game = future.result()
                spec = self.running[slot]
                _check(game, spec)
                _record_game(row, game)
                if name == "autonomous":
                    if j == 0 and "observations" in game:
                        # This export produced the actions just collected, before learning.
                        match_brain.publish(self.home, self.actors[name], self.generation-1, game)
                    for key in METRICS:
                        self.report["priorities"][key] += int(game["counts"].get(key, 0))
                row["decisions"] += game["counts"]["decisions"]
                if game["complete"]:
                    del self.running[slot]
                    row["laneGames"][j] += 1
                else:
                    self.running[slot] = (*spec[:3], game["regulation"]["ticks"])
                found = bank.add(game.pop("reviews"), self.generation)
                if review is not None:
                    review["found"] += found
                jobs.append(future)

            # One optional problem per update, never a quota. Reserve enough
            # budget for the whole roster even if a retry ends in an early goal.
            room = row["fullDecisions"]*100//TARGET - row["decisions"]
            if room >= RETRY_SECONDS*MOTOR_HZ*3:
                attempt = bank.take(self.generation)
                if attempt is not None:
                    scene, actor = attempt.scene, self.actors[name]
                    exercise = _exercise(scene, "retry", attempt.rival, self.standard, actor)
                    trial = submit(self.player.reference, actor, len(scene.cars)//2, scene.side,
                                   exercise, (1 << 133)+self.generation*2+i, RETRY_SECONDS, True)
                    result = trial.result()
                    row["decisions"] += result["counts"]["decisions"]
                    improved = bank.resolve(attempt, result, self.generation)
                    if review is not None:
                        review["tried"] += 1
                        review["improved"] += int(improved)
                        review["lastKind"] = attempt.kind
                    jobs.append(trial)
            if review is not None:
                review["pending"] = len(bank)
            batches.append(jobs)
        self.jobs.clear()
        return batches
