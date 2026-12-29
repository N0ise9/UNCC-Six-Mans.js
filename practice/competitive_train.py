"""Competitive Academy. Train a copy of the autonomous driver, never the LAN publisher."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from collections import deque
from datetime import datetime, timezone
import json
from time import monotonic

import competitive_course as course
import competitive_checks as checks
from policy import HOME, save_snapshot
from run import academy_complete, exclusive


def _episode(home, reference, driver, job, placement):
    from contested_play import play
    return play(home, reference, driver, *job, placement=placement)


def _restore(device, data):
    from match_freedom import DirectLearner
    from match_moves import Strategy
    from match_retention import Retention
    saved = data["movement"]
    if saved["version"] != 1:
        raise ValueError("Unknown movement policy")
    model = DirectLearner(device, data)
    model.launches = saved["launches"].detach().cpu().numpy().copy()
    model.memory = Retention(saved["memory"])
    model.strategy = Strategy(device, saved["strategy"])
    model.export()
    return model


def _state(model):
    import torch
    return dict(**model.state(), movement=dict(version=1, launches=torch.tensor(model.launches),
                memory=model.memory.state(), strategy=model.strategy.state()))


def learn(model, games):
    """Use the direct learner's joint likelihood for the selector and fine controls."""
    if not games or any(g["training"] is not True or g["source"] != "contested" for g in games):
        raise ValueError("Only competitive practice can teach the driver")
    paths = [p for g in games for p in g["paths"]]
    # Replay previously verified movements and learn from new successful sequences.
    # Finish the on-policy update before changing the selector's library.
    lessons = model.memory.lessons(model.steps)
    metrics = model.update(paths, lessons=lessons, imitation=model.memory.strength)
    metrics["acceptedSequences"] = model.memory.collect(games, direct=True)
    return metrics


class Training:
    def __init__(self, home, workers=12, cpu=False):
        self.home, self.workers, self.cpu = home, workers, cpu
        self.folder = home / "competitive"
        self.path = self.folder / "training.pt"
        self.report = dict(version=1)
        self.pool = self.gpu = self.gpu_moments = None
        self.examiner = None
        self.recent = deque(maxlen=32)

    def stopped(self):
        return ((self.folder / "paused").exists() or
                any(not (self.home / area / "enabled").is_file()
                    for area in ("academy", "match", "competitive")))

    def open(self):
        import torch
        from academy_workers import SimulationPool
        from match_learn import export
        from match_live import _validate
        from match_skills import Skills
        from match_train import _pool_capacity
        from neural_sparring import available

        torch.set_num_threads(1)
        if not academy_complete(json.loads((self.home / "academy/status.json").read_bytes())):
            raise RuntimeError("Finish the original Academy first")
        if not available(self.home / "sparring/nexto"):
            raise RuntimeError("Competitive Academy requires the verified local Nexto opponent")
        academy = Skills.validate(self.home / "academy", export=self.home / "match/skills")
        device = "cuda" if not self.cpu and torch.cuda.is_available() else "cpu"
        if self.path.is_file():
            saved = torch.load(self.path, map_location="cpu", weights_only=True)
            r = saved["report"]
            if (saved["format"] != 1 or r["version"] != 1 or r["academy"] != academy or
                    tuple(s["area"] for s in r["skills"]) != tuple(course.AREAS) or
                    r["updates"] + r["parentSteps"] != saved["learner"]["steps"] or
                    r["attempts"] != sum(s["attempts"] for s in r["skills"])):
                raise ValueError("Inconsistent competitive checkpoint")
            self.report, self.state = r, saved["course"]
            self.foundation = saved["foundation"]
            self.model = _restore(device, saved["learner"])
            self.gpu_moments = saved.get("gpuOptimizer")
        else:
            if (self.folder / "parent.pt").exists():
                raise RuntimeError("Existing competitive parent has no training checkpoint")
            base = torch.load(self.home / "match/training.pt", map_location="cpu", weights_only=True)
            r, independent = base["report"], base["independent"]
            info = r["freedom"]["autonomous"]
            if (r["stage"] != 7 or r["academy"] != academy or info["ready"] is not True or
                    not 0 <= info["updates"] == independent["autonomous"]["steps"] <= r["generation"]):
                raise ValueError("Expected a ready autonomous match checkpoint for this Academy")
            self.report = course.new_course(r["generation"])
            self.report.update(academy=academy, parentSteps=info["updates"])
            self.state = course.fresh_state()
            self.foundation = independent["foundation"]
            self.model = _restore(device, independent["autonomous"])
        self.reference = export(self.foundation)
        _validate(self.reference)
        self.report["device"] = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
        self.pool = SimulationPool(_pool_capacity(self.workers))
        self.report["workers"] = self.pool.workers
        checks.pin(self)
        self.enable_gpu(device)
        if not self.path.exists():
            self.checkpoint()
        if not (self.folder / "parent.pt").exists():
            if self.report["updates"]:
                raise RuntimeError("Missing original competitive driver")
            self.snapshot("parent.pt")

    def enable_gpu(self, device):
        import torch
        from gpu_fields import LIBRARY, _load
        status = self.report.setdefault("gpuPractice", dict(
            starts=0, decisions=0, rawDecisions=0, seconds=0., updates=0, mode=0, waves=0))
        status.update(enabled=False, fields=0, continuous=False)
        status.pop("startsPerSecond", None)
        if device != "cuda" or not LIBRARY.is_file() or not hasattr(_load(), "norm_load_device"):
            status["reason"] = "CUDA or native scenario support unavailable"
            return
        free, _ = torch.cuda.mem_get_info()
        if free < 4 * 2**30:
            status["reason"] = "Insufficient GPU headroom"
            return
        from competitive_gpu import Practice
        fields = 256 if free >= 8 * 2**30 else 64
        self.gpu = Practice(self.model, self.gpu_moments, fields=fields)
        self.examiner = checks.Examiner(self, _episode)
        status.update(enabled=True, fields=fields, reason="", continuous=True)
        # Preserve historical counters. Never combine an interrupted CPU
        # practice window with a later tier if the machine switches back.
        self.state["window"] = []
        self.state.setdefault("gpuWindow", 0)
        self.state.setdefault("nextPrecision", self.report["updates"] + 20)
        self.recent.append((monotonic(), status["starts"]))

    def accelerate(self):
        if self.gpu is None:
            return
        if self.state["pending"] and "frozen" not in self.state:
            raise ValueError("Cannot learn during an assessment without frozen weights")
        if not self.report["active"]:
            raise ValueError("No active competitive lesson")
        from competitive_memory import remember
        r, state = self.report, self.state
        status = self.report["gpuPractice"]
        skill = course.current(r)
        result = self.gpu.train(self.model, skill, state["nonce"], status["waves"])
        result["acceptedSequences"] = (remember(self.model.memory, self.gpu.last_batch, result["mode"])
                                       if result["updates"] else 0)
        for key in ("starts", "decisions", "rawDecisions", "seconds", "updates"):
            status[key] += result[key]
        for key in ("moveOffered", "moveChosen", "moveUpdates", "launchChosen", "acceptedSequences"):
            status[key] = status.get(key, 0) + result[key]
        status["waves"] += 1
        self.recent.append((monotonic(), status["starts"]))
        elapsed = self.recent[-1][0] - self.recent[0][0]
        if len(self.recent) > 3 and elapsed > 0:
            status["startsPerSecond"] = round((status["starts"]-self.recent[0][1])/elapsed, 1)
        status.update(mode=result["mode"], kl=result["kl"], moveKl=result["moveKl"])
        skill["gpuStarts"] = skill.get("gpuStarts", 0) + result["starts"]
        r["optimizer"] = result
        if not result["updates"]:
            # A rejected PPO step rolled both optimizers back. Keep practicing
            # on fresh seeds without tagging unchanged weights as an update.
            status["rejected"] = status.get("rejected", 0) + 1
            return
        r["updates"] += 1
        self.model.steps += 1
        # A future CPU fallback must resume the current Adam moments too.
        self.model.optimizer = self.gpu.actor.optimizer
        if state["pending"]:
            status["duringTests"] = status.get("duringTests", 0) + 1
        else:
            state["gpuWindow"] += 1
            if state["gpuWindow"] >= checks.PRACTICE_WAVES:
                course.begin(r, state, "placement", skill["area"])
                checks.pin(self)

    def publish(self, phase, **extra):
        save_snapshot(self.folder / "status.json", dict(self.report, pid=os.getpid(), phase=phase,
                      updatedAt=datetime.now(timezone.utc).isoformat(), **extra))

    def checkpoint(self):
        from academy_train import save
        save(self.path, dict(format=1, report=self.report, course=self.state,
                             foundation=self.foundation, learner=_state(self.model),
                             gpuOptimizer=self.gpu.actor.optimizer.state_dict() if self.gpu else self.gpu_moments))

    def snapshot(self, filename, frozen=None):
        """Export exactly one driver. Snapshots never replace a live driver."""
        from academy_train import save
        frozen = frozen or checks.freeze(self.model, self.report["updates"])
        save(self.folder / filename, dict(generation=self.report["parentGeneration"],
             academy=self.report["academy"],
             competitiveUpdates=frozen["update"], foundation=self.foundation,
             model=frozen["model"], moves=frozen["moves"]))

    def phase(self):
        if self.state["pending"]:
            return self.state["pending"]["kind"]
        if self.report["active"]:
            return "learning"
        if self.report["mechanical"]["checked"] < len(course.ORDER):
            return "retention"
        return "complete" if not self.report["mechanical"]["failed"] else "review"

    def advance(self):
        from match_train import LAN_WORKERS, _lan_playing
        from competitive_precision import recheck

        r, state = self.report, self.state
        start = monotonic()
        if self.examiner:
            self.examiner.poll()
        if not r["active"]:
            recheck(self.home, self.pool, r, state)
            return
        playing = _lan_playing(self.home)
        workers = min(self.pool.workers, LAN_WORKERS) if playing else self.pool.workers
        r["workers"] = workers
        if self.examiner:
            self.examiner.schedule(workers, playing)
            self.accelerate()
            r["lastBatchSeconds"] = round(monotonic()-start, 3)
            return
        jobs = course.plan(r, state, workers)
        phase = self.phase()
        driver = self.model.export() if phase == "learning" else checks.driver(state["frozen"])
        games = self.pool.wave(_episode, [(self.home, self.reference, driver, job, phase == "placement")
                                         for job in jobs])
        rows = course.validate(games, jobs)
        self.pool.completed(phase == "learning", len(games))
        if phase == "learning":
            r["optimizer"] = learn(self.model, games)
            if self.gpu_moments is not None:
                self.gpu_moments = self.model.optimizer.state_dict()
            r["decisions"] += r["optimizer"]["decisions"]
            course.practise(r, state, rows)
            checks.pin(self)
            if (r["updates"] % 20 == 0 and not self.stopped() and
                    r["mechanical"]["checked"] < len(course.ORDER) and not _lan_playing(self.home)):
                recheck(self.home, self.pool, r, state)
        else:
            checks.grade(self, rows)
        r["lastBatchSeconds"] = round(monotonic()-start, 3)
        r["resources"] = self.pool.snapshot()

    def run(self, watch):
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            self.open()
            self.publish("starting")
            while not self.stopped() and self.phase() not in ("complete", "review"):
                before = self.phase()
                self.publish(before)
                self.advance()
                after = self.phase()
                if (not watch or before != after or not self.report["active"] or
                        (not self.gpu and before != "learning") or self.report["updates"] % 10 == 0):
                    self.checkpoint()
                    self.snapshot("candidate.pt")
                self.publish(after)
                if not watch:
                    break
            if self.examiner:
                self.examiner.poll(wait=True)
            self.checkpoint()
            self.snapshot("candidate.pt")
            self.publish(self.phase() if self.phase() in ("complete", "review") else "paused")
        except Exception as exc:
            (self.folder / "paused").touch()
            # Never save partial updates. The last atomic checkpoint remains resumable.
            self.publish("error", error=f"{type(exc).__name__}: {exc}"[:240])
            raise
        finally:
            if self.examiner is not None:
                self.examiner.close()
            if self.gpu is not None:
                self.gpu.close()
            if self.pool is not None:
                self.pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12, choices=range(1, 13))
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    with exclusive("match-learning"), exclusive("competitive"):
        Training(HOME, args.workers, args.cpu).run(args.watch)
