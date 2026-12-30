"""Autonomous full matches with an independent, frozen RocketSim promotion test."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from collections import deque
from datetime import datetime, timezone
import json
from secrets import randbits
from time import monotonic

from competitive_checks import driver, freeze
from competitive_train import _restore, _state
import league_exploration
import league_modes
from league_schedule import Schedule
from league_pool import Pool
from league_records import Records
from league_profiles import Profiles
from policy import HOME, save_snapshot
from run import academy_complete, exclusive


MODES = (1, 2, 3)
RIVALS = ("self", "champion", "nexto", "history")
SHARED = ("games", "draws", "overtimes")
DUEL = ("wins", "losses", "goalsFor", "goalsAgainst", "touchesFor", "touchesAgainst")
COUNTERS = ("decisions", "rawDecisions", "moveOffered", "moveChosen", "launchChosen", "moveUpdates",
            "seconds", "fieldSeconds")
WINDOW = 128
FIRST_EXAM = 120
EXAM_GAP = 240
SAVE_EVERY = 12
STRENGTH_HISTORY = 96
PASSES = 2


def empty_modes():
    return {str(m): {k: dict.fromkeys(SHARED + (("goals", "touches") if k == "self" else DUEL), 0)
                     for k in RIVALS} for m in MODES}


def new_report(generation, steps, academy):
    return dict(version=2, league=True, parentGeneration=generation, parentSteps=steps, academy=academy,
                updates=0, waves=0, sessions=0, championUpdate=0, historyUpdate=None,
                promotions=0, comparisons=0, exam=None, lastExam=None, examHistory=[], strengthHistory=[],
                modes=empty_modes(),
                mode=1, window=WINDOW, nextExam=FIRST_EXAM, rejected=0, **dict.fromkeys(COUNTERS, 0))


def record(r, result):
    """Each game contributes one result. Self-play has no distinct opposing driver."""
    mode = result["mode"]
    if mode != league_modes.next_mode(r) or set(result["opponents"]) != set(RIVALS):
        raise ValueError("Unexpected league field assignment")
    if result["updates"] not in (0, 1) or not 0 < result["decisions"] or result["seconds"] <= 0:
        raise ValueError("Invalid league update")
    for name, bucket in r["modes"][str(mode)].items():
        row = result["opponents"][name]
        if any(type(row[k]) is not int or row[k] < 0 for k in bucket):
            raise ValueError("Invalid match count")
        if row["draws"] > row["games"] or (name != "self" and
                row["wins"]+row["draws"]+row["losses"] != row["games"]):
            raise ValueError("Invalid league score")
    for name, bucket in r["modes"][str(mode)].items():
        row = result["opponents"][name]
        for k in bucket:
            bucket[k] += row[k]
    for k in COUNTERS:
        r[k] += result[k]
    r["mode"] = mode
    r["waves"] += 1
    r["updates"] += result["updates"]
    r["rejected"] += 1-result["updates"]
    r["lastBatchSeconds"] = result["seconds"]
    r["kl"], r["moveKl"] = result["kl"], result["moveKl"]
    for name in ("nextoPolicyRowsPct", "nextoAdvantageBeforePct", "nextoAdvantageAfterPct",
                 "sampledJumpPct", "deterministicJumpPct"):
        if name in result:
            r[name] = result[name]


def exam_due(r):
    # Short optimizer windows never count as completed games.
    return (r["updates"] >= r["nextExam"] and
            all(sum(row["games"] for row in group.values()) > 0 for group in r["modes"].values()))


def available_workers(pool, playing, replay=False):
    """CUDA graphs and arenas consume memory between startup and the first exam."""
    from academy_workers import MemoryPressure, league_capacity
    from match_train import LAN_WORKERS
    target = min(LAN_WORKERS, pool.workers) if playing else pool.workers
    if replay:
        # Leave compute for ZIP reads, decoding, CUDA dispatch and the desktop.
        # This only changes how many independent test matches run at once.
        target = min(target, max(1, (os.cpu_count() or pool.workers)//2))
    for n in range(target, 0, -1):
        if n <= len(pool.lanes):
            return n
        try:
            league_capacity(n-len(pool.lanes))
            return n
        except MemoryPressure:
            if n == 1:
                raise


def load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


class Training:
    def __init__(self, home, workers=12):
        self.home = home
        self.root = home / "competitive"
        self.folder = self.root / "league"
        self.path = self.folder / "training.pt"
        self.school = self.school_data = None
        self.workers = workers
        self.pool = self.gpu = self.examiner = self.test = None
        self.benchmarks = None
        self.history = []
        self.sparring = Pool()
        self.records = Records()
        self.schedule = Schedule()
        self.roll = deque(maxlen=32)
        self.report = dict(version=2, league=True)

    def stopped(self):
        return ((self.root / "paused").exists() or any(not (self.home / task / "enabled").is_file()
                for task in ("academy", "match", "competitive")))

    def initialise(self, device, academy):
        """Seed both sides from the pre-drill autonomous generation, never the protected motor."""
        data = load(self.home / "match/training.pt")
        base = data["report"]
        source = data["independent"]["autonomous"]
        info = base["freedom"]["autonomous"]
        if (base["stage"] != 7 or base["academy"] != academy or info["ready"] is not True
                or not 0 <= info["updates"] == source["steps"] <= base["generation"]):
            raise ValueError("Expected a ready autonomous match checkpoint for this Academy")
        self.report = new_report(base["generation"], source["steps"], academy)
        self.model = _restore(device, source)
        self.champion = freeze(self.model, 0)
        self.foundation = data["independent"]["foundation"]
        former = self.root / "candidate.pt"
        if former.is_file():
            old = load(former)
            if old["generation"] == base["generation"] and old["academy"] == academy:
                snapshot = dict(update=-1, model=old["model"], moves=old["moves"],
                                academyUpdate=old["competitiveUpdates"])
                driver(snapshot)
                self.history.append(snapshot)
        # On a fresh installation the original is also the only historical
        # policy until at least one new candidate has completed a comparison.
        if not self.history:
            self.history.append(self.champion)
        self.pick_history(0)
        self.prepare_controls()

    def prepare_controls(self, jumps=None, play_memory=None, profiles=None, fuel=None, transfer=None,
                         idle=None):
        """Upgrade only the mutable learner. Every snapshot owns its cadence."""
        import torch
        from league_jumps import JumpPractice
        from league_play_memory import PlayMemory
        from league_fuel import KEYS as fuel_keys
        from league_transfer import KEYS as transfer_keys
        r = self.report
        r.setdefault("boostSince", r["updates"])
        def restore(saved, keys):
            groups = {}
            for mode in MODES:
                rows = (saved or {}).get(mode, [])
                if (len(rows) > 64 or any(set(row) != set(keys)
                        or any(type(n) is not int or n < 0 for n in row.values()) for row in rows)):
                    raise ValueError("Invalid practice counters")
                groups[mode] = deque(rows, maxlen=64)
            return groups
        self.fuel = restore(fuel, fuel_keys)
        self.transfer = restore(transfer, transfer_keys)
        self.idle = deque(idle or ())
        if len(self.idle) > 64 or any(type(n) is not int or type(d) is not int or not 0 <= n <= d
                                      for n, d in self.idle):
            raise ValueError("Invalid net idle history")
        self.idle = deque(self.idle, maxlen=64)
        self.idle_report()
        self.transfer_report()
        self.boost_report()
        self.play_memory = PlayMemory(r["updates"], play_memory)
        self.profiles = Profiles(profiles)
        r["playMemory"] = self.play_memory.report()
        r["practiceProfiles"] = self.profiles.report()
        self.jumps = JumpPractice(self.model.bias.device, jumps)
        r.setdefault("jumpPracticeSince", r["updates"])
        r["jumpPractice"] = self.jumps.report()
        if type(r.get("precision", False)) is not bool:
            raise ValueError("Invalid learner control cadence")
        if not r.get("precision"):
            # These columns formerly represented a permanently empty skill
            # mask. Their random initial values must have no effect at import.
            weight = self.model.model[0].weight
            with torch.no_grad():
                weight[:, 113:197].zero_()
                for buf in self.model.optimizer.state.get(weight, {}).values():
                    if torch.is_tensor(buf) and buf.shape == weight.shape:
                        buf[:, 113:197].zero_()
            r.update(precision=True, precisionSince=r["updates"], fineDecisions=0)
        self.model.precision = True
        r.setdefault("drivingSince", r["updates"])
        r.setdefault("driveTrials", 0)
        r.setdefault("steeringSince", r["updates"])
        from league_rewards import KEYS
        r.setdefault("rewardsSince", r["updates"])
        r.setdefault("offenseSince", r["updates"])
        r.setdefault("netIdleSince", r["updates"])
        # Restore the wire order even if an older or partially migrated
        # ledger is missing a group in the middle. Preserve all old totals.
        r["rewardTotals"] = {key: dict(earned=0., cost=0.) for key in KEYS} | r.get("rewardTotals", {})
        if "outcomeSince" not in r:
            r["outcomeSince"] = r["updates"]
            r["explorationReason"] = "Collecting results with the new match rewards."
        for key in ("steeringSteps", "turnExamples", "routeTests", "routeExamples",
                    "impactCredits", "entryCredits", "speedCredits"):
            r.setdefault(key, 0)
        r["memory"] = self.model.memory.report()
        league_exploration.initialize(r)

    def boost_report(self):
        from league_fuel import KEYS
        self.report["boostUsage"] = {str(m): dict(waves=len(rows),
            **{k: sum(row[k] for row in rows) for k in KEYS}) for m, rows in self.fuel.items() if rows}

    def idle_report(self):
        from gpu_match import HZ
        self.report["netIdleWindow"] = dict(waves=len(self.idle), hz=HZ,
            ticks=sum(row[0] for row in self.idle), decisions=sum(row[1] for row in self.idle))

    def transfer_report(self):
        from league_transfer import KEYS
        self.report["transfer"] = {str(m): dict(waves=len(rows),
            **{k: sum(row[k] for row in rows) for k in KEYS}) for m, rows in self.transfer.items() if rows}

    def pick_history(self, index):
        roster = self.sparring.roster(self.history, self.records.snapshots)
        if type(index) is not int or not 0 <= index < len(roster):
            raise ValueError("Invalid historical driver selection")
        self.index, self.opponent = index, roster[index]
        self.report["skillRecords"] = self.records.report()
        self.report["sparring"] = self.sparring.report(self.history, self.champion, index, self.records.snapshots)
        previous = self.opponent
        self.report["historyUpdate"] = previous["update"] if previous["update"] >= 0 else None
        self.report["historyAcademyUpdate"] = previous.get("academyUpdate")

    def resume(self, device, academy):
        saved = load(self.path)
        r = saved["report"]
        if (saved["format"] != 2 or r["version"] != 2 or r["league"] is not True or
                r["academy"] != academy or r["parentSteps"]+r["updates"] != saved["learner"]["steps"]
                or r["waves"] != r["updates"]+r["rejected"] or
                not 0 <= r["championUpdate"] == saved["champion"]["update"] <= r["updates"]
                or not 1 <= len(saved["history"]) <= 8):
            raise ValueError("Inconsistent autonomous league checkpoint")
        self.model = _restore(device, saved["learner"])
        self.school_data = saved.get("school")
        self.schedule = Schedule(saved.get("schedule"))
        self.report, self.foundation = r, saved["foundation"]
        self.champion, self.history, self.test = saved["champion"], saved["history"], saved["test"]
        import league_exam
        if "strengthHistory" not in r:
            r["strengthHistory"] = [league_exam.strength(row) for row in r["examHistory"]]
        self.sparring = Pool(saved.get("sparring"), history=self.history,
                             exams=r["examHistory"], champion=self.champion)
        self.records = Records(saved.get("records"))
        for snapshot in (self.champion, *self.history, *self.sparring.snapshots, *self.records.snapshots):
            driver(snapshot)
        self.pick_history(saved["index"])
        if self.test is not None:
            result = league_exam.summary(self.test)
            r["exam"] = result
            if (result["championUpdate"] != r["championUpdate"] or
                    not r["championUpdate"] < result["candidateUpdate"] <= r["updates"]):
                raise ValueError("League assessment belongs to a different update")
            driver(self.test["candidate"])
        self.prepare_controls(saved.get("jumps"), saved.get("playMemory"), saved.get("practiceProfiles"),
                              saved.get("fuel"), saved.get("transfer"), saved.get("netIdleTicks"))

    def open(self):
        import torch
        from academy_workers import SimulationPool, league_capacity
        from gpu_fields import LIBRARY, _load
        from gpu_league import League
        from league_brain import watch
        from league_benchmarks import Benchmarks
        from league_exam import Examiner
        from league_replay import ENABLED, REPLAY_FILE, ReplaySchool, prepare_reader
        from match_skills import Skills
        from match_train import _pool_capacity
        from neural_sparring import available

        torch.set_num_threads(1)
        if not (torch.cuda.is_available() and LIBRARY.is_file() and hasattr(_load(), "norm_load_device")
                and hasattr(_load(), "norm_half_step")):
            raise RuntimeError("The league requires CUDA and the current GPU simulator")
        if (not academy_complete(json.loads((self.home / "academy/status.json").read_bytes())) or
                not available(self.home / "sparring/nexto")):
            raise RuntimeError("The completed Academy and verified Nexto are required")
        academy = Skills.validate(self.home / "academy", export=self.home / "match/skills")
        # First start forks the complete paused learner, including any partial
        # promotion test. Never overwrite that original with replay updates.
        replay_path = self.folder / REPLAY_FILE
        replay_active = replay_path.is_file() or (self.folder / ENABLED).is_file()
        if replay_path.is_file():
            self.path = replay_path
        if self.path.is_file():
            self.resume("cuda", academy)
        else:
            if (self.folder / "champion.pt").exists():
                raise RuntimeError("Missing resumable league checkpoint")
            self.initialise("cuda", academy)
        r = self.report
        if replay_active:
            prepare_reader()
            if replay_path.is_file() and not self.school_data:
                raise ValueError("Replay checkpoint is missing study data")
            self.path = replay_path
            self.school = ReplaySchool(self, self.school_data)
            self.school_data = None
        league_modes.configure(r)
        r.setdefault("passSince", r["updates"])
        r.setdefault("optimizationPasses", 0)
        r["maxPasses"] = PASSES
        free = torch.cuda.mem_get_info()[0]
        if free < 5 * 2**30:
            raise MemoryError("Insufficient free GPU memory for three simultaneous leagues")
        fields = 120 if free >= 10 * 2**30 else 80 if free >= 8 * 2**30 else 40
        self.pool = SimulationPool(_pool_capacity(self.workers, capacity_check=league_capacity),
                                   capacity_check=league_capacity)
        self.examiner = Examiner(self.home, self.pool)
        self.benchmarks = Benchmarks(self.pool)
        r.update(device=torch.cuda.get_device_name(0), workers=self.pool.workers, fields=fields,
                 sessions=r["sessions"]+1, fieldSecondsPerSecond=0.)
        moments = self.model.optimizer.state_dict() if r["updates"] else None
        self.gpu = League(self.model, self.champion, self.opponent, moments,
                          fields=fields, window=WINDOW, seed=randbits(31), jump_practice=self.jumps,
                          play_memory=self.play_memory, passes=PASSES, reduce_noise=True)
        self.gpu.viewer = lambda update: watch(self.home, r["parentGeneration"], update)
        self.gpu.steering_since = r["steeringSince"]
        self.gpu.mixes = self.schedule.targets()
        self.checkpoint()
        self.export_champion()
        self.roll.append((monotonic(), r["fieldSeconds"]))

    def publish(self, phase, **extra):
        save_snapshot(self.root / "status.json", dict(self.report, pid=os.getpid(), phase=phase,
                      updatedAt=datetime.now(timezone.utc).isoformat(), allocation=self.schedule.report(), **extra))

    def export(self, path, snapshot):
        from academy_train import save
        save(path, dict(generation=self.report["parentGeneration"], academy=self.report["academy"],
                        leagueUpdate=snapshot["update"], foundation=self.foundation,
                        model=snapshot["model"], moves=snapshot["moves"], precision=snapshot.get("precision", False),
                        directSpawns=snapshot.get("directSpawns", 0)))

    def export_champion(self):
        from league_live import publish
        self.export(self.folder / "champion.pt", self.champion)
        publish(self.folder, self.champion, self.report["parentGeneration"], self.report["academy"])
        archive = self.folder / "champions"
        archive.mkdir(exist_ok=True)
        path = archive / f"{self.champion['update']}.pt"
        if not path.exists():
            self.export(path, self.champion)

    def freeze_candidate(self):
        model = self.model
        if self.school:
            if self.test and self.test["candidate"]["update"] == self.report["updates"]:
                # The exam-start checkpoint must export the calibrated policy.
                return self.test["candidate"]
            from copy import copy
            model = copy(model)
            model.model = self.school.learner.candidate
        return freeze(model, self.report["updates"])

    def checkpoint(self):
        from academy_train import save
        from academy_workers import league_memory
        self.report["hostMemory"] = league_memory()
        save(self.path, dict(format=2, report=self.report, learner=_state(self.model),
                             school=self.school.state(self.report["replayWaves"]) if self.school else None,
                             foundation=self.foundation, champion=self.champion, history=self.history,
                             index=self.index, test=self.test, schedule=self.schedule.rows,
                             sparring=self.sparring.state(), records=self.records.state(),
                             jumps=self.jumps.state(), playMemory=self.play_memory.state(),
                             practiceProfiles=self.profiles.state(),
                             transfer={mode: list(rows) for mode, rows in self.transfer.items()},
                             netIdleTicks=list(self.idle),
                             fuel={mode: list(rows) for mode, rows in self.fuel.items()}))
        self.export(self.folder / "candidate.pt", self.freeze_candidate())

    def finish_exam(self, result):
        import league_exam
        r = self.report
        tested = self.test["candidate"]
        if (result["candidateUpdate"] != tested["update"] or result["championUpdate"] != self.champion["update"]
                or result["completed"] != result["total"] or not result["total"]
                or type(result["promote"]) is not bool or result != league_exam.summary(self.test)):
            raise ValueError("Unfinished or mismatched league promotion")
        # Every candidate contributes the same 24 initial head-to-head
        # games, including those that did not earn an extended comparison.
        point = league_exam.strength(result)
        r["strengthHistory"] = (r["strengthHistory"]+[point])[-STRENGTH_HISTORY:]
        self.sparring.consider(tested, result)
        self.records.consider(self.test)
        if result["promote"]:
            self.history.append(self.champion)
            self.champion = tested
            r["championUpdate"] = tested["update"]
            self.profiles = Profiles()
            r["practiceProfiles"] = self.profiles.report()
            r["promotions"] += 1
            league_exploration.initialize(r, reset=True)
        else:
            self.history.append(tested)
        # Keep a diverse, bounded pool on disk. Every champion is archived.
        self.history = self.history[-8:]
        self.pick_history(self.sparring.choose(self.history, self.champion, r["comparisons"],
                                               self.records.snapshots))
        self.gpu.set_opponents(self.champion, self.opponent)
        # Frozen snapshots can return as opponents. The evaluation seeds,
        # commands and rewards never enter PPO or the exploration scheduler.
        self.schedule.review(r["updates"], new_champion=result["promote"], fields=r["fields"])
        self.gpu.mixes = self.schedule.targets()
        r["lastExam"] = result
        r["examHistory"] = (r["examHistory"]+[result])[-12:]
        r["nextExam"] = max(r["updates"]+12, tested["update"]+EXAM_GAP)
        self.test = r["exam"] = None
        self.checkpoint()
        if result["promote"]:
            self.export_champion()

    def poll(self, wait=False):
        import league_exam
        if self.benchmarks is not None:
            self.benchmarks.poll(self.report)
        if self.test is None:
            return
        if self.examiner.poll(self.test, wait=wait):
            result = league_exam.summary(self.test)
            if self.test["done"]:
                self.finish_exam(result)
            else:
                previous = self.report.get("exam") or {}
                self.report["exam"] = result
                if previous.get("total") != result["total"]:
                    # Preserve the completed screen before dispatching the
                    # independent second round, even on a non-save wave.
                    self.checkpoint()
        elif "activeSeconds" in self.test and self.report["exam"] is not None:
            self.report["exam"]["activeSeconds"] = int(self.test["activeSeconds"])

    def advance(self):
        import league_exam
        from match_train import _lan_playing
        r = self.report
        self.poll()
        if self.test is None and exam_due(r):
            candidate = self.freeze_candidate()
            if self.school:
                from league_handoff import prepare
                candidate = prepare(self.school.learner, candidate, self.champion)
            self.test = league_exam.begin(candidate, self.champion, seed=randbits(62))
            r["comparisons"] = r.get("comparisons", 0)+1
            r["exam"] = league_exam.summary(self.test)
            self.checkpoint()
        baseline = (self.benchmarks is not None and r["updates"] == r["steeringSince"]
                    and not any(row["update"] == r["updates"] for row in r.get("fundamentals", ())))
        if self.test is not None or baseline:
            r["workers"] = available_workers(self.pool, _lan_playing(self.home),
                                             replay=self.school is not None)
            if self.benchmarks is not None and self.examiner.future is None:
                checks = [self.champion]
                if self.test is not None:
                    checks.append(self.test["candidate"])
                if baseline:
                    checks.append(self.freeze_candidate())
                self.benchmarks.start(r, checks, r["workers"])
                if self.school and self.test is not None:
                    self.benchmarks.start_execution(self.school, self.test["candidate"], r["workers"])
        if self.test is not None:
            self.examiner.schedule(self.test, r["workers"])
        if self.school and self.school.due(r):
            self.school.step(self)
            return
        mode = league_modes.next_mode(r)
        self.gpu.exploration = r["exploration"]
        self.gpu.actor.anchor_weight = r["anchorWeight"]
        # Split the direct driver's scheduled rate across planned passes.
        # Never compensate for a skipped pass by enlarging a later step.
        warm = r["updates"]-r["steeringSince"] < league_exploration.STEERING_UPDATES
        passes = 1 if warm else r.get("maxPasses", 1)
        for group in self.gpu.actor.optimizer.param_groups:
            group["lr"] = r["learningRate"]/passes
        played = r["updates"]
        result = self.gpu.train(self.model, mode, played)
        record(r, result)
        if "netIdleTicks" in result:
            self.idle.append(result["netIdleTicks"])
            self.idle_report()
        if "transfer" in result:
            self.transfer[mode].append(result["transfer"])
            self.transfer_report()
        if "epochs" in result:
            r["lastPasses"] = result["epochs"]
            r["optimizationPasses"] = r.get("optimizationPasses", 0)+result["epochs"]
        if "boostUsage" in result:
            self.fuel[mode].append(result["boostUsage"])
            self.boost_report()
        if result.get("profileReady", result.get("championReady", True)):
            self.profiles.observe(mode, played, result["measures"]["champion"])
        r["practiceProfiles"] = self.profiles.report()
        r["playMemory"] = self.play_memory.report()
        r["fineDecisions"] += result.get("fineDecisions", 0)
        r["driveTrials"] += result.get("driveTrials", 0)
        for key, amounts in result.get("rewardTotals", {}).items():
            for metric in ("earned", "cost"):
                r["rewardTotals"][key][metric] += amounts[metric]
        for key in ("steeringSteps", "turnExamples", "routeTests", "routeExamples",
                    "impactCredits", "entryCredits", "speedCredits"):
            r[key] += result.get(key, 0)
        r["memory"] = self.model.memory.report()
        r["jumpPractice"] = self.jumps.report()
        league_exploration.observe(r, result)
        self.schedule.observe(result)
        if result["updates"]:
            self.model.steps += 1
            self.model.optimizer = self.gpu.actor.optimizer
            if self.school:
                self.school.learner.update_candidate()
        self.roll.append((monotonic(), r["fieldSeconds"]))
        elapsed = self.roll[-1][0]-self.roll[0][0]
        if elapsed > 0:
            r["fieldSecondsPerSecond"] = round((r["fieldSeconds"]-self.roll[0][1])/elapsed, 1)

    def run(self, watch):
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            self.open()
            self.publish("starting")
            while not self.stopped():
                self.advance()
                if self.report["waves"] % SAVE_EVERY == 0:
                    self.checkpoint()
                self.publish("learning")
                if not watch:
                    break
            self.poll(wait=True)
            self.checkpoint()
            self.publish("paused")
        except Exception as exc:
            (self.root / "paused").touch()
            self.publish("error", error=f"{type(exc).__name__}: {exc}"[:240])
            raise
        finally:
            if self.school is not None:
                self.school.close()
            if self.examiner is not None:
                self.examiner.close()
            if self.pool is not None:
                self.pool.close()
            if self.gpu is not None:
                self.gpu.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12, choices=range(1, 13))
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    with exclusive("match-learning"), exclusive("competitive"):
        if (HOME/"competitive/league/large.enabled").is_file():
            from league_large_train import LargeTraining
            LargeTraining(HOME, args.workers).run(args.watch)
        elif (HOME/"competitive/league/design.enabled").is_file():
            from league_search import Search
            Search(HOME, args.workers).run(args.watch)
        else:
            Training(HOME, args.workers).run(args.watch)
