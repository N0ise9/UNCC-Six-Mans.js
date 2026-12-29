"""Continuous regulation lanes with bounded, outcome-triggered personal retries."""
from concurrent.futures import wait
from dataclasses import replace
from random import Random

import match_brain

from match_exchange import Exercise
from match_lan_experience import from_replay, recent
from match_priorities import METRICS
from match_rollout import MOTOR_HZ
from match_self_review import Bank, verified_alternative

TARGET = 85
WINDOW = 18*MOTOR_HZ
RETRY_SECONDS = 8
DRIVERS = ("assisted", "autonomous")
RIVALS = ("Nexto", "self", "protected", "standard")
HISTORY = 1200
# Compact checkpoint rows. Keep the dashboard's field order in practice-trends.mjs.
DETAIL = ("openTouches", "shots", "saves", "pressureWins", "ownGoalTouches",
          "ourPossessions", "theirPossessions", "kickoffWins", "kickoffAttempts",
          "shotGoals", "trackedShots")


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


def _nexto_window(row, generation):
    # Legacy scores have a known observation generation but no individual
    # completion dates, team sizes or attributed mechanics.
    return [generation, row["opponents"]["Nexto"], list(row["recentNexto"])]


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


def _record_trend(row, game, generation):
    # A game spans many updates. Index it by the update that saw the final whistle.
    side, rival = game["side"], game["rival"]
    gf, ga = game["score"][side], game["score"][1-side]
    trends = row["trends"]
    stats = game.get("finalStats", {})
    sample = [generation, game["mode"], rival, gf, ga, *(stats.get(k) for k in DETAIL)]
    trends["games"] = (trends["games"]+[sample])[-HISTORY:]
    if rival == "Nexto" and row["opponents"]["Nexto"] % 20 == 0:
        trends["windows"] = (trends["windows"]+[_nexto_window(row, generation)])[-64:]


def _exercise(start, source, rival, standard, actor):
    fixed = actor if rival == "self" else standard if rival == "standard" else None
    return Exercise(start, source, rival, fixed)


def _position(home, generation, examples):
    """Occasionally use the single short slot for a fresh on-policy play.

    Only observed physics can be restored. Never take an action, result or
    reward from the historical match. Favor higher-weight replay candidates.
    """
    seed = (1 << 134)+generation*4
    if generation % 16:
        if home is not None:
            for i in range(3):
                scene = recent(home, 1+(generation+i)%3, seed+i)
                if scene is not None:
                    return scene, "lan", "protected"
    else:
        rng = Random(seed)
        for row in sorted(examples, key=lambda x: -rng.random()**(1./max(.01, x[2]))):
            scene = from_replay(row[0])
            if scene is not None:
                return scene, "replay", "standard"
    return None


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
        for key in ("stalled", "paired", "corrected", "lanStarts", "replayStarts",
                    "attacksFound", "attacksTried", "attacksImproved"):
            self.report["review"].setdefault(key, 0)
        self.report.setdefault("priorities", dict(version=1, started=generation, **dict.fromkeys(METRICS, 0)))
        for name in DRIVERS:
            row = self.report[name]
            if "trends" not in row:
                windows = [_nexto_window(row, generation)] if row["recentNexto"] else []
                row["trends"] = dict(version=1, started=generation, games=[], windows=windows)
        self.clear()

    def clear(self):
        self.report["review"]["pending"] = 0
        for name in DRIVERS:
            self.report[name]["liveGames"] = []

    def start(self, home, standard, generation, nexto, heartbeat, *, examples=()):
        self.generation = generation
        self.home = home
        self.standard = standard
        self.position = _position(home, generation, examples) if generation % 8 == 0 else None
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
        self.player.autonomy.corrections = []
        pending = tuple(self.jobs.values())
        while wait(pending, timeout=5).not_done:
            heartbeat()
        batches = []
        completed = []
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
                if game["complete"]:
                    completed.append((row, game))
                if name == "autonomous":
                    review["stalled"] += game["counts"].get("stalledKickoffs", 0)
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
                found = bank.add(game.pop("reviews"), self.generation, review)
                if review is not None:
                    review["found"] += found
                jobs.append(future)

            # One optional problem per update, never a quota. Reserve enough
            # budget for the whole roster even if a retry ends in an early goal.
            room = row["fullDecisions"]*100//TARGET - row["decisions"]
            if room >= RETRY_SECONDS*MOTOR_HZ*3:
                trial = self._practice(submit, name, i, review, heartbeat)
                if trial is not None:
                    row["decisions"] += trial.result()["counts"]["decisions"]
                    jobs.append(trial)
            if review is not None:
                review["pending"] = len(bank)
            batches.append(jobs)
        self.jobs.clear()
        # A heartbeat during instructor retries still publishes the previous
        # generation. Commit all new chart points after the last heartbeat.
        for row, game in completed:
            _record_trend(row, game, self.generation)
        return batches

    def _practice(self, submit, name, index, review, heartbeat):
        bank, actor = self.banks[name], self.actors[name]
        position = self.position if review is not None else None
        if position is not None:
            scene, source, rival = position
        else:
            attempt = bank.take(self.generation)
            if attempt is None:
                return None
            scene, source, rival = attempt.scene, "retry", attempt.rival
        exercise = _exercise(scene, source, rival, self.standard, actor)
        seed = (1 << 133)+self.generation*2+index

        def run(driver, field):
            return submit(self.player.reference, driver, len(scene.cars)//2, scene.side,
                          field, seed, RETRY_SECONDS, True)

        trial = run(actor, exercise)
        result = trial.result()
        if position is not None:
            review[source+"Starts"] += 1
            return trial
        improved = bank.resolve(attempt, result, self.generation)
        if review is None:
            return trial
        review["tried"] += 1
        review["improved"] += int(improved)
        if attempt.kind == "attack":
            review["attacksTried"] += 1
            review["attacksImproved"] += int(improved)
        review["lastKind"] = attempt.kind
        # Only the first failed attempt can request a demonstration. Do not
        # substitute another rival when self-play uses a frozen direct policy.
        if not improved and not attempt.tries and rival != "self" and not result["counts"].get("goalsFor"):
            heartbeat()
            alternative = run(None, replace(exercise, teacher=True)).result()
            review["paired"] += 1
            if verified_alternative(attempt.kind, alternative):
                # The learner's failure stays in its own bank and its own PPO
                # batch. A successful alternative only supplies fresh labels.
                self.player.autonomy.corrections.append(alternative)
                review["corrected"] += 1
        return trial
