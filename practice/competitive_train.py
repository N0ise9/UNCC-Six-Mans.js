"""Competitive Academy. Train a copy of the autonomous driver, never the LAN publisher."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from datetime import datetime, timezone
import json
from time import monotonic

import competitive_course as course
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
        status.update(enabled=False, fields=0)
        if device != "cuda" or not LIBRARY.is_file() or not hasattr(_load(), "norm_load"):
            status["reason"] = "CUDA or native scenario support unavailable"
            return
        free, _ = torch.cuda.mem_get_info()
        if free < 4 * 2**30:
            status["reason"] = "Insufficient GPU headroom"
            return
        from competitive_gpu import Practice
        fields = 256 if free >= 8 * 2**30 else 64
        self.gpu = Practice(self.model, self.gpu_moments, fields=fields)
        status.update(enabled=True, fields=fields, reason="")

    def accelerate(self):
        if self.gpu is None:
            return
        if self.state["pending"] or not self.report["active"]:
            raise ValueError("GPU gradients are disabled during assessment")
        status = self.report["gpuPractice"]
        result = self.gpu.train(self.model, course.current(self.report), self.state["nonce"], status["waves"])
        for key in ("starts", "decisions", "rawDecisions", "seconds", "updates"):
            status[key] += result[key]
        status["waves"] += 1
        status.update(mode=result["mode"], kl=result["kl"])

    def publish(self, phase, **extra):
        save_snapshot(self.folder / "status.json", dict(self.report, pid=os.getpid(), phase=phase,
                      updatedAt=datetime.now(timezone.utc).isoformat(), **extra))

    def checkpoint(self):
        from academy_train import save
        save(self.path, dict(format=1, report=self.report, course=self.state,
                             foundation=self.foundation, learner=_state(self.model),
                             gpuOptimizer=self.gpu.actor.optimizer.state_dict() if self.gpu else self.gpu_moments))

    def snapshot(self, filename):
        """A read-only driver for gpu_sparring. It cannot replace a live driver."""
        import torch
        from academy_train import save
        moves = self.model.export().moves
        save(self.folder / filename, dict(generation=self.report["parentGeneration"],
             academy=self.report["academy"],
             competitiveUpdates=self.report["updates"], foundation=self.foundation,
             model=self.model.model.state_dict(), moves=[torch.from_numpy(x.copy()) for x in moves.arrays()]))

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
        if not r["active"]:
            recheck(self.home, self.pool, r, state)
            return
        workers = min(self.pool.workers, LAN_WORKERS) if _lan_playing(self.home) else self.pool.workers
        r["workers"] = workers
        jobs = course.plan(r, state, workers)
        driver = self.model.export()
        phase = self.phase()
        start = monotonic()
        games = self.pool.wave(_episode, [(self.home, self.reference, driver, job, phase == "placement")
                                         for job in jobs])
        rows = course.validate(games, jobs)
        self.pool.completed(phase == "learning", len(games))
        if phase == "learning":
            r["optimizer"] = learn(self.model, games)
            r["decisions"] += r["optimizer"]["decisions"]
            # Close the joint policy update first. Collect the CUDA batch
            # with the resulting weights, before scheduling any assessment.
            if not self.stopped():
                self.accelerate()
            course.practise(r, state, rows)
            if (r["updates"] % 20 == 0 and not self.stopped() and
                    r["mechanical"]["checked"] < len(course.ORDER) and not _lan_playing(self.home)):
                recheck(self.home, self.pool, r, state)
        else:
            course.assessed(r, state, rows)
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
                if (not watch or before != "learning" or before != after or
                        self.report["updates"] % 5 == 0):
                    self.checkpoint()
                    if before == "learning" or after in ("complete", "review"):
                        self.snapshot("candidate.pt")
                self.publish(after)
                if not watch:
                    break
            self.checkpoint()
            self.snapshot("candidate.pt")
            self.publish(self.phase() if self.phase() in ("complete", "review") else "paused")
        except Exception as exc:
            (self.folder / "paused").touch()
            # Never save partial updates. The last atomic checkpoint remains resumable.
            self.publish("error", error=f"{type(exc).__name__}: {exc}"[:240])
            raise
        finally:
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
