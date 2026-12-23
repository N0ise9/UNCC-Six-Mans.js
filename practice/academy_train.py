"""One offline skill at a time, with separate checkpoints and closed-loop exams."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
import math
import os
from pathlib import Path
import secrets
import tempfile
import time

import numpy as np
import torch

from academy_curriculum import (DRIVING, GROUND, completed, correcting, lesson, note_retest,
                                practice_progress, readiness_due, record_readiness, remember_exam, tighten)
from academy_drive import HOLD_TICKS, HZ, run_batch
from academy_fields import DrivingFields
from academy_model import TURN_CLEARANCE, Driver, controller, instructor, learn
from academy_rewards import driving_rewards, learning_values, preferred_actions, training_focus
from academy_suite import roadmap
from academy_workers import DEFAULT_WORKERS, MemoryPressure, require_capacity
from policy import HOME, publish_checkpoint, save_snapshot
from run import exclusive


FORMAT = "norm-ground-1"
BATCH = 16384
UPDATES = 32
ROLLOUT = 192
DEVELOPMENT = 300
EXAM = 600
ROUNDS = len(GROUND.exams)
STOP_PROFILE = "controlled-stop"
PRECISION_LR = .00016


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def throughput(times, workers, **extra):
    seconds, update, kept = map(sum, zip(*times))
    n = len(times)
    return dict(window=n, generationsPerMinute=60*n/seconds, secondsPerGeneration=seconds/n,
                updateSeconds=update/n, accepted=kept, workers=workers, **extra)


def save(path, payload):
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        publish_checkpoint(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT:
        raise ValueError("Incompatible driving checkpoint")
    data["model"].setdefault("neutral", torch.tensor(0.))
    if "pedals.0.weight" in data["model"]:
        for name in ("release_distance", "turn_clearance"):
            data["model"].setdefault(name, torch.tensor(0.))
    return data


def score(result):
    successful = result["proficient"]
    passed = result["passed"]
    if int(successful.sum()) != passed:
        raise ValueError("Inconsistent RocketSim results")
    late = ~np.isfinite(result["durations"]) & (result["errors"] <= result["radius"])
    return {"passed": passed, "total": result["total"], "groups": result["groups"],
            "proficiency": result["proficiency"],
            "insideLate": int(late.sum()),
            "shortHolds": int((late & (result["holdTicks"] > 0) & (result["holdTicks"] < HOLD_TICKS)).sum()),
            "holdRestarts": int((result["holdBreaks"] > 0).sum()),
            "seconds": round(float(np.median(result["durations"][successful])), 3) if passed else None,
            "miss": float(np.median(result["errors"][successful])) if passed else None,
            "worst": float(np.max(result["errors"][successful])) if passed else None,
            "p95": float(np.percentile(result["errors"][successful], 95)) if passed else None}


def qualifies(result, count, standard=DRIVING[0]):
    return GROUND.rates_pass(result, count, standard)


def ready(result, teacher, standard=DRIVING[0]):
    return GROUND.passes(result, DEVELOPMENT, standard, standard.time_limit * teacher["seconds"])


def practice_level(stage, generation):
    # Driving fields share one course per rollout. Alternate complete batches
    # so 192 fresh starts out of every 384 revisit the missed course. The
    # generation also identifies the right course for prefetch and resume.
    correction = correcting(stage)
    if correction and (generation - correction["startedGeneration"]) % 2:
        return correction["level"]
    return stage["level"]


def verify_skill(bundle, run_id, report, driver):
    state = driver.state_dict()
    if (bundle["run"] != run_id or bundle["generation"] != report["generation"]
            or bundle["exams"] != report["exams"] or state.keys() != bundle["model"].keys()
            or not all(torch.equal(v.cpu(), bundle["model"][k]) for k, v in state.items())):
        raise RuntimeError("The saved driving skill does not match this training run")


def rank(result, teacher, standard):
    return (ready(result, teacher, standard), result["passed"],
            min(row[0] for row in result["groups"].values()),
            -(result["seconds"] or math.inf), -(result["miss"] or 0))


class BlindDriver:
    """A timed straight drive, brake and coast that never sees the target."""

    model = None

    def __init__(self):
        self.frame = 0

    def shard(self, start, end):
        return BlindDriver()

    def __call__(self, states):
        inputs = np.zeros((len(states), 2), np.float32)
        inputs[:, 0] = 1 if self.frame < 25 else -1 if self.frame < 30 else 0
        self.frame += 1
        return inputs


def blind_driver():
    return BlindDriver()


def course(seed, count, level, *, variant=0, practice=None, timing=None, standard=None, demos=None,
           fields=None, native_brake=False):
    """Time the reference on these exact spawns before the learner drives.

    A reference miss never discards the scenario or earns a free pass. Keep
    it with a finite timeout. A route that another driver solved cannot be
    made artificially easier by taking a detour before a target changes.
    """
    spec = standard or DRIVING[level - 1]
    radius = practice["practiceRadius"] if practice else spec.radius
    allowance = practice["practiceAllowance"] if practice else spec.allowance
    changes = int(variant in (2, 3)) * (2 if level >= 3 else 1)
    speed = practice["practiceSpeed"] if practice else spec.max_speed
    options = dict(fast=variant in (1, 3), redirects=changes, level=level, radius=radius, max_speed=speed)
    if fields is not None:
        options["fields"] = fields
        options["practice"] = practice is not None
    demo = controller(partial(instructor, aim=spec.aim, precision=spec.radius <= 2), native_brake=native_brake)
    collect = allowance is not None and practice is not None and demos is not None
    reference = run_batch(seed, count, demo, **options, deadlines=np.full(count, 12.), collect=collect)
    if collect:
        demos.append(reference)
    times = reference["durations"]
    if timing is not None:
        if not qualifies(reference, count):
            raise RuntimeError("Reference could not demonstrate the exam reliably")
        timing["timeBudget"] = float(np.median(times[np.isfinite(times)])) * spec.time_limit
    if allowance is not None:
        options["deadlines"] = np.where(np.isfinite(times), np.ceil((times + allowance) * HZ - 1e-6) / HZ, 12.)
    options["benchmark"] = (reference, spec.time_limit)
    return options


def braking_states(batch, reference):
    """Pair a missed stop or interrupted hold with a successful approach.

    Include the first decision of each hold, where another tap could undo
    a good stop. Never multiply its training weight by the stationary tail.
    """
    missed = ~batch["proficient"] | (batch["holdBreaks"] > 0)
    solved = missed & np.isfinite(reference["durations"])
    def approaching(run):
        states = run["states"]
        close = np.hypot(states[:, 0], states[:, 1]) <= TURN_CLEARANCE
        # Collected rows are time-major with one row for each active car.
        owners = run["owners"]
        prior = np.argsort(owners, kind="stable")
        repeat = ((owners[prior[1:]] == owners[prior[:-1]]) & run["holding"][prior[:-1]]
                  & run["holding"][prior[1:]])
        close[prior[1:][repeat]] = False
        return states[solved[owners] & close]
    return np.concatenate((approaching(batch), approaching(reference)))


def tune_stop(driver, generation):
    """Try one change to a discrete maneuver on a matched practice run."""
    # Explore the recovery and coast actions separately. Include the old
    # behavior so a setting that stops helping can be learned away.
    if generation % 2:
        options = (1.8, 1.65, 1.9, 1.75, 1.85, 0.)
        setting = driver.release_distance
    else:
        options = (TURN_CLEARANCE, 380., 440., 0.)
        setting = driver.turn_clearance
    index = generation // 2 % len(options) if setting.item() else 0
    if abs(options[index] - setting.item()) < 1e-5:
        index = (index + 1) % len(options)
    setting.fill_(options[index])


def prefer_update(stage, candidate, incumbent, focus=None):
    """More reliable stops come first. Never buy them with failing precision."""
    if candidate["passed"] < incumbent["passed"]:
        return False
    controlled = stage["level"] == len(DRIVING)
    if controlled:
        if not GROUND.practice_credit(stage, score(candidate)):
            return False
        def weakest(run):
            return min(p / n for p, n in run["groups"].values() if n)
        if weakest(candidate) < weakest(incumbent):
            return False
        if candidate["passed"] == incumbent["passed"]:
            def clean(run):
                return int((run["proficient"] & (run["holdBreaks"] == 0)).sum())
            if clean(candidate) != clean(incumbent):
                return clean(candidate) > clean(incumbent)
    if candidate["passed"] > incumbent["passed"]:
        return True
    before = driving_rewards(GROUND, stage, incumbent)
    after = driving_rewards(GROUND, stage, candidate)
    if focus is None:
        focus = training_focus(before, controlled=controlled)
    return (learning_values(after, focus, controlled=controlled).mean() >
            learning_values(before, focus, controlled=controlled).mean())


def explore(policy, count, seed):
    """Try a small sustained change to one control per start, never in exams."""
    rng = np.random.default_rng(seed)
    scale = np.ones((count, 2), np.float32)
    delta = rng.uniform(.025, .10, count) * rng.choice([-1, 1], count)
    scale[np.arange(count), rng.integers(2, size=count)] += delta

    policy.scale = scale
    return policy


def examine_course(seed, count, level, variant, drive, standard=None, *, retired=None, fields=None):
    timing = {}
    spec = standard or DRIVING[level - 1]
    options = course(seed, count, level, variant=variant, timing=timing, standard=spec, fields=fields,
                     native_brake=getattr(drive, "native_brake", False))
    run = run_batch(seed, count, drive, collect=retired is not None, **options)
    result = score(run)
    result.update(timing)
    result["qualified"] = GROUND.passes(result, count, spec, result["timeBudget"])
    if retired is not None:
        # Score before learning. Each random test is single-use, so after
        # scoring its observations can teach the next candidate. Never expose
        # the fixed development or qualifying courses to the optimizer.
        retired.append(torch.from_numpy(run["states"][::6].copy()))
    return result


class Academy:
    def __init__(self, folder):
        self.folder = folder
        self.path = folder / "training.pt"
        self.report = dict(version=1, skill=GROUND.name, generation=0, steps=0, examples=0,
                           attempts=0, batchSize=BATCH, examplesPerSecond=0, bestGeneration=0,
                           history=[], exams=[], startedAt=utc(), curriculum=lesson())
        self.development = None
        self.retired = []
        self.fields = None
        self.times = deque(maxlen=30)
        self.prefetch = False
        self.next_course = None

    @property
    def level(self):
        return self.report["curriculum"]["level"]

    @property
    def standard(self):
        return DRIVING[self.level - 1]

    def publish(self, phase, **status):
        self.report["suite"] = roadmap("driving")
        self.report.update(phase=phase, pid=os.getpid(), updatedAt=utc())
        if self.fields:
            status["resources"] = self.fields.snapshot()
        save_snapshot(self.folder / "status.json", dict(self.report, **status))

    def stopped(self):
        return (self.folder / "paused").exists() or not (self.folder / "enabled").is_file()

    def seed(self, split, generation=0):
        # Disjoint IDs for initialization, data sampling, driving, development
        # and each attempt at a closed exam. A resumed exam reuses its own ID.
        # Python's scenario RNG accepts arbitrary-width seeds. CUDA receives
        # a separate 64-bit stream below, never a scenario or exam identifier.
        return ((self.level - 1) << 62) + (self.run_id << 24) + 16 * generation + split

    def checkpoint(self):
        remember_exam(self.report, "driving")
        save(self.path, dict(format=FORMAT, run=self.run_id, report=self.report, retired=self.retired,
                             model=self.model.state_dict(), optimizer=self.optimizer.state_dict()))

    def precision_model(self):
        # Keep learned movement weights. The additional pedal head learns at
        # a smaller step size with a fresh optimizer for the expanded model.
        expanded = Driver(precision=True).cuda()
        expanded.net.load_state_dict(self.model.net.state_dict())
        self.model = expanded
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=PRECISION_LR, fused=True)

    def record(self, result):
        r = self.report
        r["current"], r["trace"] = score(result), result["trace"]
        r["history"] = (r["history"] + [dict(generation=r["generation"], passed=result["passed"],
                                           total=result["total"])])[-100:]
        if not r.get("best") or (rank(r["current"], r["teacher"], self.standard) >=
                                rank(r["best"], r["teacher"], self.standard)):
            r["best"], r["bestGeneration"] = r["current"], r["generation"]
            save(self.folder / "best.pt", dict(format=FORMAT, run=self.run_id,
                 generation=r["generation"], model=self.model.state_dict(), score=r["best"]))

    def initialize(self):
        if not torch.cuda.is_available():
            raise RuntimeError("Driving practice requires CUDA in the neural Python environment")
        saved = load(self.path) if self.path.exists() else None
        if saved is None and any((self.folder / name).exists() for name in ("best.pt", "ground.pt")):
            raise RuntimeError("Missing training.pt. Preserve the existing driving checkpoints before restarting.")
        self.run_id = saved["run"] if saved else secrets.randbits(38)
        torch.manual_seed(self.seed(0))
        self.untrained = Driver()
        self.model = deepcopy(self.untrained).cuda()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=.003, fused=True)
        if saved:
            self.report = saved["report"]
            self.retired = saved.get("retired", [])
            # The original controlled-stop checkpoint predates level metadata.
            if "curriculum" not in self.report:
                first = self.report["curriculum"] = lesson()
                if (self.folder / "ground.pt").exists():
                    # Do not invent a practice tally for an existing certificate.
                    first["needed"] = 0
                    tighten(first, 0)
            if "pedals.0.weight" in saved["model"]:
                self.precision_model()
            self.model.load_state_dict(saved["model"])
            self.optimizer.load_state_dict(saved["optimizer"])
            if self.model.pedals is not None:
                for group in self.optimizer.param_groups:
                    group["lr"] = PRECISION_LR
            GROUND.refresh_requirements(self.report["curriculum"])
            if self.certificate().exists():
                verify_skill(load(self.certificate()), self.run_id, self.report, self.model)
                if self.level < len(DRIVING):
                    stage = self.report["curriculum"]
                    if len(stage["cleared"]) < self.level:
                        exams = self.report["exams"]
                        row = dict(level=self.level, name=stage["name"], generation=self.report["generation"],
                                   passed=sum(s["passed"] for s in exams), total=sum(s["total"] for s in exams))
                        stage["cleared"].append(row)
                    for row in stage["cleared"]:
                        old = DRIVING[row["level"] - 1]
                        row.update(radius=old.radius, maxSpeed=old.max_speed)
                    self.report["curriculum"] = lesson(self.level + 1, stage["cleared"])
                    self.begin_level()
            elif (self.model._version == 1 or "proficiency" not in self.report.get("current", {}) or
                  self.level == len(DRIVING) and "holdRestarts" not in self.report["current"]):
                self.model.resume_practice()
                self.regrade()
        self.report["gpu"] = torch.cuda.get_device_name()
        self.report.pop("throughput", None)
        if not saved:
            self.begin_level()

    def regrade(self):
        """Re-drive unfinished legacy candidates before considering any exams."""
        r = self.report
        r["curriculum"].update(retention=[], graduation=[])
        r.update(exams=[], history=[])
        r.pop("reward", None)
        r["blind"] = score(self.develop(blind_driver()))
        r["baseline"] = score(self.develop(controller(self.untrained.eval())))
        r["teacher"] = score(self.develop(controller(partial(
            instructor, aim=self.standard.aim, precision=self.standard.radius <= 2))))
        best = self.folder / "best.pt"
        if r.get("best") and best.is_file():
            saved = load(best)
            if saved["run"] != self.run_id or saved["generation"] != r["bestGeneration"]:
                raise RuntimeError("The saved best driver does not match this training run")
            model = Driver(precision=self.model.pedals is not None)
            model.load_state_dict(saved["model"])
            model.resume_practice()
            r["best"] = score(self.develop(controller(model.eval())))
        else:
            r["best"] = None
        self.record(self.develop(self.policy()))
        self.checkpoint()

    def certificate(self):
        return self.folder / ("ground.pt" if self.level == 1 else f"ground-{self.level}.pt")

    def develop(self, policy):
        if self.development is None:
            options = course(self.seed(1), DEVELOPMENT, self.level, variant=2 if self.level >= 3 else 0,
                             fields=self.fields)
            self.development = partial(run_batch, self.seed(1), DEVELOPMENT, **options)
        return self.development(policy)

    def begin_level(self):
        self.model.resume_practice()
        self.development = None
        self.next_course = None
        r = self.report
        r.pop("reward", None)
        r.pop("throughput", None)
        self.times.clear()
        if self.standard.radius <= 2 and self.model.pedals is None:
            self.precision_model()
        r.update(exams=[], history=[], best=None)
        r["blind"] = score(self.develop(blind_driver()))
        r["teacher"] = score(self.develop(controller(partial(
            instructor, aim=self.standard.aim, precision=self.standard.radius <= 2))))
        if r["blind"]["passed"] >= DEVELOPMENT // 10:
            raise RuntimeError("Driving course awards too much credit for fixed inputs")
        if not qualifies(r["teacher"], DEVELOPMENT):
            raise RuntimeError("Reference driver failed the development course")
        r["baseline"] = score(self.develop(controller(self.untrained.eval())))
        self.record(self.develop(self.policy()))
        self.checkpoint()
        self.publish("learning")

    def policy(self):
        # Keep physics and small control batches together on the host. The
        # entire optimizer, scenario generator and label calculation run on CUDA.
        return controller(deepcopy(self.model).cpu().eval())

    def compare(self, seed, generation, options, batch):
        """Use the same frozen network, starts, target changes and deadlines twice."""
        stage = self.report["curriculum"]
        normal = driving_rewards(GROUND, stage, batch)
        # Freeze the priorities before testing a change. Neither the alternative
        # nor the post-update replay can set its own criteria for winning.
        controlled = self.level == len(DRIVING)
        prior = self.report.get("reward", {})
        previous = prior.get("focus") if prior.get("level") == self.level else None
        focus = training_focus(normal, previous, controlled=controlled)
        challenger = deepcopy(self.model).cpu().eval()
        # Multiplying a neutral pedal by a random factor still yields zero.
        # Try a different release point or turn recovery on identical starts.
        calibrate = (challenger.pedals is not None and challenger.neutral.item() > 0
                     and ("reward" not in self.report or generation % 4 == 0))
        tune = controlled and not calibrate and generation % 3 != 0
        if calibrate:
            challenger.neutral.zero_()
            drive = controller(challenger)
        elif tune:
            tune_stop(challenger, generation - generation // 3)
            drive = controller(challenger)
        else:
            drive = explore(controller(challenger), batch["total"], self.seed(15, generation))
        trial = run_batch(seed, batch["total"], drive, collect=True, **options)
        alternate = driving_rewards(GROUND, stage, trial)
        gain = (learning_values(alternate, focus, controlled=controlled) -
                learning_values(normal, focus, controlled=controlled))
        samples = preferred_actions(batch, trial, gain)
        self.report["reward"] = dict(**normal.summary(), level=self.level, generation=generation,
                                     attempts=batch["total"], passed=batch["passed"], focus=focus,
                                     comparisons=trial["total"], improved=int((alternate.total > normal.total).sum()))
        if controlled:
            self.report["reward"]["profile"] = STOP_PROFILE
        if tune and prefer_update(stage, trial, batch, focus):
            self.model.release_distance.copy_(challenger.release_distance)
            self.model.turn_clearance.copy_(challenger.turn_clearance)
            return samples, trial
        if (calibrate and trial["passed"] >= .85 * batch["total"] and gain.mean() > .01
                and prefer_update(stage, trial, batch, focus)):
            self.model.neutral.zero_()
            return samples, trial
        return samples, batch

    def plan(self, generation, stage):
        # Vary both the start and type of approach. Earlier situations stay
        # in rotation while the *current* pass conditions keep tightening.
        level = practice_level(stage, generation)
        variant = (0, 1, 2, 0, 2)[generation % 5] if self.level > 1 else 0
        if level != self.level:
            variant = 2 if level >= 3 else 0
        elif self.level == len(DRIVING):
            # Revisit the failed family on fresh starts.
            variant = secrets.randbelow(4)
            if stage.get("graduation") and not stage["graduation"][-1]["qualified"]:
                variant = (0, 1, 3)[len(stage["graduation"]) - 1]
        seed = self.seed(2, generation)
        demos = []
        options = course(seed, ROLLOUT, level, variant=variant, practice=stage, demos=demos,
                         standard=self.standard, fields=self.fields)
        return seed, options, demos

    def generation(self):
        started = time.perf_counter()
        r = self.report
        generation = r["generation"] + 1
        stage = r["curriculum"]
        planned, self.next_course = self.next_course, None
        # An exam between planning and use can start or finish correction.
        if (planned is None or planned[0] != self.seed(2, generation) or stage.get("graduation")
                or planned[1]["level"] != practice_level(stage, generation)):
            planned = self.plan(generation, stage)
        seed, options, demos = planned
        batch = run_batch(seed, ROLLOUT, self.policy(), collect=True, **options)
        preferred, incumbent = self.compare(seed, generation, options, batch)
        protect = self.model.pedals is not None and incumbent["passed"] >= .85 * ROLLOUT
        if protect:
            saved = deepcopy((self.model.state_dict(), self.optimizer.state_dict()))
        visits = batch["states"]
        if demos:
            corrections = braking_states(batch, demos[0])
            # Up to a quarter of the simulator samples focus on late stops.
            # Keep the full distribution, including clean stops, for retention.
            if len(corrections):
                n = min(len(visits) // 3, 4 * len(corrections))
                visits = np.concatenate((visits, corrections[np.arange(n) % len(corrections)]))
        if self.retired:
            visits = np.concatenate((visits, torch.cat(self.retired).numpy()))
            self.retired.clear()
        torch.manual_seed((self.seed(3, generation) ^ (self.level << 48)) % (1 << 64))
        # Once the practice requirements are fully tightened the next
        # instructor run is independent of both the update and its rollback.
        # Join before using the same physics workers to verify this candidate.
        overlap = (self.prefetch and self.level == len(DRIVING)
                   and stage["successes"] >= stage["needed"])
        with ThreadPoolExecutor(max_workers=1) as background:
            ahead = background.submit(self.plan, generation + 1, stage.copy()) if overlap else None
            start = time.perf_counter()
            loss = learn(self.model, self.optimizer, visits, steps=UPDATES,
                         batch_size=BATCH, aim=self.standard.aim, preferred=preferred)
            elapsed = time.perf_counter() - start
            if ahead:
                self.next_course = ahead.result()
        accepted = True
        if protect:
            # Re-drive the same practice starts before accepting any changes.
            updated = run_batch(seed, ROLLOUT, self.policy(), **options)
            if not prefer_update(stage, updated, incumbent, r["reward"]["focus"]):
                self.model.load_state_dict(saved[0])
                self.optimizer.load_state_dict(saved[1])
                accepted = False
        # Only the unmodified policy counts toward the next difficulty.
        tighten(stage, GROUND.practice_credit(stage, score(batch)))
        r.update(generation=generation, attempts=r["attempts"] + ROLLOUT, steps=r["steps"] + UPDATES,
                 examples=r["examples"] + BATCH * UPDATES,
                 examplesPerSecond=round(BATCH * UPDATES / elapsed))
        correction = correcting(stage)
        if correction:
            practice_progress(stage, ROLLOUT, ROLLOUT if options["level"] == correction["level"] else 0)
        if accepted or incumbent is not batch:
            if correction:
                correction["changed"] = True
            # A rollback preserves a failed exam. An unchanged candidate
            # must never draw new tests repeatedly until it gets lucky.
            r["exams"] = []
            stage.update(retention=[], graduation=[])
            self.record(self.develop(self.policy()))
        else:
            # Exact model and fixed development course from the last report.
            # Preserve its trace and grade, without awarding a new best.
            r["history"] = (r["history"] + [dict(generation=generation, passed=r["current"]["passed"],
                                                 total=DEVELOPMENT)])[-100:]
        self.checkpoint()
        self.times.append((time.perf_counter() - started, elapsed, accepted))
        r["throughput"] = throughput(self.times, self.fields.workers if self.fields else 1)
        self.publish("learning")
        print(f"Generation {generation} | loss {loss:.5f} | development {r['current']}", flush=True)

    def retest(self, level, drive, *, readiness=False):
        # Splits 7–12 are formal retests. The readiness check never supplies
        # practice data and cannot substitute for any of the formal scores.
        seed = self.seed(13 if readiness else 6 + level, self.report["generation"])
        strict = GROUND.retention_standard(self.level, level)
        mark = examine_course(seed, DEVELOPMENT, level, 2 if level >= 3 else 0, drive, strict,
                              fields=self.fields)
        return dict(**mark, level=level, name=DRIVING[level-1].name)

    def examine(self):
        r = self.report
        stage = r["curriculum"]
        if stage["successes"] < stage["needed"] or not ready(r["current"], r["teacher"], self.standard):
            return False
        # Reload the saved candidate once. No updates, demonstrations or replay
        # buffers during exams. A failed round retires this candidate.
        if (any(not s.get("qualified") for s in r["exams"])
                or any(not s["qualified"] for s in stage["retention"] + stage.get("graduation", []))):
            return False
        correction = correcting(stage)
        if correction and (not readiness_due(stage) or correction["practice"] != 2 * correction["focused"]
                           or self.stopped()):
            return False
        frozen = Driver(precision=self.model.pedals is not None)
        frozen.load_state_dict(load(self.path)["model"])
        drive = controller(frozen.eval())
        if correction:
            correction["checking"] = True
            self.publish("learning")
            mark = self.retest(correction["level"], drive, readiness=True)
            record_readiness(stage, mark, r["generation"])
            self.checkpoint()
            self.publish("learning")
            if not mark["qualified"] or self.stopped():
                return False
        if len(r["exams"]) < ROUNDS:
            if not r["exams"]:
                stage.pop("correction", None)
                if r.pop("lastExam", None):
                    self.checkpoint()
            self.publish("exam")
            for i in range(len(r["exams"]), ROUNDS):
                if self.stopped():
                    return False
                seed = self.seed(4 + i, r["generation"])
                mark = examine_course(seed, EXAM, self.level, i, drive, fields=self.fields)
                r["exams"].append(mark)
                self.checkpoint()
                self.publish("exam")
                print(f"Exam {i + 1} | {mark}", flush=True)
                if not mark["qualified"]:
                    return False
        for level in range(len(stage["retention"]) + 1, self.level):
            if self.stopped():
                return False
            mark = self.retest(level, drive)
            stage["retention"].append(mark)
            note_retest(stage, mark, r["generation"], target=ROLLOUT)
            self.checkpoint()
            self.publish("exam")
            if not mark["qualified"]:
                return False
        if self.level == len(DRIVING):
            tests = stage["graduation"]
            for index in range(len(tests), ROUNDS):
                if self.stopped():
                    return False
                # Draw a fresh, disjoint set only after formal qualification.
                seed = (1 << 128) | secrets.randbits(128)
                result = examine_course(seed, EXAM, self.level, (0, 1, 3)[index], drive,
                                        retired=self.retired, fields=self.fields)
                result["seed"] = str(seed)
                result["qualified"] = GROUND.graduation_passes(result, EXAM)
                tests.append(result)
                self.checkpoint()
                self.publish("exam")
                if not result["qualified"]:
                    return False
        if not GROUND.can_advance(stage, r["current"], r["teacher"], r["blind"],
                                  r["exams"], DEVELOPMENT, EXAM):
            raise ValueError("Incomplete evidence for skill certification")
        self.retired.clear()
        # Only a fully examined snapshot may become the transferable skill.
        mastered = self.certificate()
        if not mastered.exists():
            save(mastered, dict(format=FORMAT, run=self.run_id, generation=r["generation"],
                                model=self.model.state_dict(), exams=r["exams"], curriculum=stage))
        verify_skill(load(mastered), self.run_id, r, self.model)
        if len(stage["cleared"]) < self.level:
            stage["cleared"].append(completed(stage, r["generation"], r["exams"]))
            self.checkpoint()
        if self.level < len(DRIVING):
            r["curriculum"] = lesson(self.level + 1, stage["cleared"])
            self.begin_level()
            return False
        return True

    def run(self, watch):
        self.prefetch = bool(watch and self.fields and self.fields.workers > 1)
        self.publish("starting")
        try:
            require_capacity()
            self.initialize()
            self.publish("learning")
            if self.examine():
                return True
            while not self.stopped():
                self.generation()
                if self.examine():
                    return True
                if not watch:
                    break
            self.publish("paused")
        except (MemoryPressure, MemoryError) as error:
            (self.folder / "paused").touch()
            if self.fields:
                self.fields.close()
            print(f"Pausing Academy for memory safety: {error}", flush=True)
            if self.path.exists():
                self.report = load(self.path)["report"]
            self.publish("paused", pauseReason="memory")
        except Exception:
            self.publish("error")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Practice until paused or qualified.")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=DEFAULT_WORKERS)
    args = parser.parse_args()
    folder = HOME / "academy"
    torch.set_num_threads(1)
    with exclusive("academy"), exclusive("neural"):
        trainer = Academy(folder)
        if not trainer.stopped():
            trainer.fields = DrivingFields(args.workers)
            try:
                mastered = trainer.run(args.watch)
            finally:
                trainer.fields.close()
            if mastered:
                from academy_mechanics import Mechanics
                Mechanics(folder, trainer.run_id, trainer.model, trainer.report["generation"],
                          workers=args.workers, last_exam=trainer.report.get("lastExam")).run(args.watch)


if __name__ == "__main__":
    main()
