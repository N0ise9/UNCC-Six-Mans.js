"""Resumable architecture trials with matched practice and assessments per round."""
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import os
from secrets import randbits
from time import monotonic

import numpy as np
import torch

from academy_train import save
from academy_workers import SimulationPool, league_capacity, league_memory
from league_design import NAMES
import league_design_check as check
from league_design_lessons import Student, batches, teach
from league_design_sim import Practice
import league_exam
from league_inverse import Inverse
import league_replay as replay
from match_freedom import DirectLearner, PRESSES
from policy import save_snapshot


# Training games, mirrored full-game draws per mode and surviving designs.
RUNGS = ((384, 2, 3), (768, 4, 2), (1536, 6, 1))
CONTINUE = 2048
REVISIT = 8
SIM_INTERVAL = 24
CHECKPOINT = "design-search.pt"
ENABLED = "design.enabled"


def restore(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def row(name, student):
    return dict(name=name, params=sum(t.numel() for t in student.model.parameters()),
                active=True, updates=0, examples=0, simSteps=0, seconds=0.,
                validation=None, match=None, drills=None)


def initial(legacy, students):
    cursor = legacy["school"]["cursor"]
    return dict(version=1, cycle=1, stage="practice", epoch=1, rung=1, rungs=len(RUNGS),
                waves=0, target=RUNGS[0][0], index=0, total=cursor["total"] if cursor else 0,
                champion=legacy["champion"]["update"], incumbent=None, games=0, planned=0,
                trained=0, validation=0, skipped=0, simulations=0, airLabels=0,
                designs=[row(n, v) for n, v in students.items()], message="Preparing the replay reader")


class Corpus:
    """Read from the old stopping point, then wrap once to cover the prefix too."""
    def __init__(self, home, search, start, state=None):
        self.home, self.s = home, search
        self.reader = None
        self.cursor = start
        self.origin = (start or {}).get("index", 0)
        self.wrapped = False
        self.seen = set()
        self.keys = bytearray()
        if state:
            self.cursor, self.origin, self.wrapped = state["cursor"], state["origin"], state["wrapped"]
            self.keys.extend(state["keys"].numpy().tobytes())
            if len(self.keys)%32:
                raise ValueError("Incomplete architecture game index")
            self.seen = {self.keys[i:i+32].hex() for i in range(0, len(self.keys), 32)}

    def state(self):
        return dict(cursor=self.cursor, origin=self.origin, wrapped=self.wrapped,
                    keys=torch.from_numpy(np.frombuffer(self.keys, np.uint8).copy()))

    def close(self):
        if self.reader is not None:
            self.reader.close()
            self.reader = None

    def next(self):
        if self.reader is None:
            self.reader = replay.decoded(self.home, self.cursor, self.seen, 3)
        item = next(self.reader, None)
        if item is None:
            self.close()
            if not self.cursor:
                raise FileNotFoundError("No games in the neural replay source")
            if self.wrapped or not self.origin:
                self.finish()
            else:
                self.cursor = dict(self.cursor, index=0)
                self.wrapped = True
            return None
        after, key, source, frames = item
        if self.cursor and after["signature"] != self.cursor["signature"]:
            # The stream restarts at zero on a changed manifest. Keep all
            # learned keys and avoid training a second time on duplicates.
            self.origin = 0
            self.wrapped = False
        self.cursor = after
        self.s["total"] = after["total"]
        self.s["index"] = (after["total"] if self.wrapped else 0) + after["index"]-self.origin
        if key in self.seen or frames is None:
            self.s["skipped"] += 1
            result = None
        else:
            self.seen.add(key)
            self.keys.extend(bytes.fromhex(key))
            result = frames, source, replay.held_out(key)
        if self.wrapped and after["index"] == self.origin:
            self.close()
            self.finish()
        return result

    def finish(self):
        if not self.seen:
            raise RuntimeError("No decodable games in the neural replay library")
        self.s["epoch"] += 1
        self.s["index"] = 0
        self.cursor = dict(self.cursor, index=self.origin)
        self.wrapped = False
        self.seen.clear()
        self.keys.clear()


class Search:
    save_interval = 12.
    requires_nexto = True

    def __init__(self, home, workers):
        self.home = home
        self.root = home/"competitive"
        self.folder = self.root/"league"
        self.file = self.folder/CHECKPOINT
        self.workers = workers
        self.report = dict(version=2, league=True)
        self.pool = self.corpus = None
        self.learning = None
        self.world = None
        self.sim = Practice()
        self.probe = None
        self.last_save = self.last_news = 0.
        self.pace = deque()

    def stopped(self):
        return ((self.root/"paused").exists() or not (self.folder/ENABLED).is_file() or
                any(not (self.home/task/"enabled").is_file() for task in ("academy", "match", "competitive")))

    def publish(self, phase="learning", **extra):
        self.report["hostMemory"] = league_memory()
        if "architecture" in self.report:
            self.s["peakVRAMMiB"] = round(torch.cuda.max_memory_allocated()/2**20)
            self.measure_pace(monotonic(), phase)
        save_snapshot(self.root/"status.json", dict(self.report, pid=os.getpid(), phase=phase,
                      updatedAt=datetime.now(timezone.utc).isoformat(), **extra))
        self.last_news = monotonic()

    def measure_pace(self, now, phase):
        # Wall time includes validation, self-play and matches. Use the
        # training count so a failed decode never makes the rate look better.
        s = self.s
        s.pop("trainingPerMinute", None)
        if phase != "learning":
            self.pace.clear()
            return
        self.pace.append((now, s["trained"]))
        while len(self.pace) > 1 and self.pace[1][0] <= now-60:
            self.pace.popleft()
        start, before = self.pace[0]
        if now-start >= 60:
            s["trainingPerMinute"] = round(60*(s["trained"]-before)/(now-start))

    def load_base(self):
        from neural_sparring import available
        from gpu_fields import _load
        torch.set_num_threads(1)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        if not torch.cuda.is_available() or not hasattr(_load(), "norm_load_device"):
            raise RuntimeError("Architecture search requires the GPU simulator")
        if self.requires_nexto and not available(self.home/"sparring/nexto"):
            raise RuntimeError("Missing independent Nexto opponent")
        if torch.cuda.mem_get_info()[0] < 4*2**30:
            raise MemoryError("Too little available GPU memory for architecture search")
        league_capacity()
        base = self.folder/replay.REPLAY_FILE
        self.source = sha256(base.read_bytes()).hexdigest()
        old = restore(base)
        self.report = old["report"]
        if self.report.get("league") is not True or not old.get("school"):
            raise ValueError("Expected the saved replay learner")
        self.publish("starting")
        replay.prepare_reader()
        return old

    def open(self):
        from match_train import _pool_capacity
        old = self.load_base()
        saved = restore(self.file) if self.file.is_file() else None
        if saved and (saved["version"] != 1 or saved["source"] != self.source):
            raise ValueError("Search belongs to a different league checkpoint")
        self.teacher = DirectLearner("cuda").model.requires_grad_(False)
        self.teacher.load_state_dict(old["school"]["imitation"]["candidate"])
        self.teacher.bias_offset = torch.as_tensor(PRESSES, device="cuda")
        self.template = old["champion"]
        self.champion = saved["champion"] if saved else self.template
        self.ledger = saved["ledger"] if saved else []
        self.trial = saved["trial"] if saved else None
        self.test = saved["test"] if saved else None
        torch.manual_seed(818539)
        self.students = {name: Student(name, "cuda", saved and saved["students"][name]) for name in NAMES}
        self.s = saved["search"] if saved else initial(old, self.students)
        self.rows = {row["name"]: row for row in self.s["designs"]}
        if (list(self.rows) != list(NAMES) or self.s["champion"] != self.champion["update"] or
                self.s["stage"] not in ("practice", "assessment", "confirmation") or
                (self.s["stage"] == "confirmation") != (self.test is not None) or
                (self.s["stage"] == "assessment") != (self.trial is not None)):
            raise ValueError("Inconsistent saved search")
        self.report["architecture"] = self.s
        self.report["device"] = torch.cuda.get_device_name(0)
        self.corpus = Corpus(self.home, self.s, old["school"]["cursor"], saved and saved["corpus"])
        self.inverse = (Inverse.restore(saved["inverse"], "cuda") if saved else Inverse.fit("cuda"))
        self.s["inverseEnabled"] = bool(self.inverse.enabled)
        self.s["inverseValidation"] = self.inverse.report
        if saved:
            torch.set_rng_state(saved["random"])
            torch.cuda.set_rng_state(saved["cuda"])
        self.pool = SimulationPool(_pool_capacity(self.workers, capacity_check=league_capacity),
                                   capacity_check=league_capacity)
        self.save()
        if "design" in self.champion:
            self.promote()

    def save(self):
        save(self.file, dict(version=1, source=self.source, search=self.s, ledger=self.ledger,
                            champion=self.champion, trial=self.trial, test=self.test,
                            inverse=self.inverse.state(), corpus=self.corpus.state(),
                            students={key: student.state() for key, student in self.students.items()},
                            **({"learning": self.learning.state()} if self.learning else {}),
                            **({"world": self.world.state()} if self.world is not None else {}),
                            **({"rewardHistory": self.reward_history} if hasattr(self, "reward_history") else {}),
                            random=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()))
        self.last_save = monotonic()

    def capacity(self):
        from league_train import available_workers
        from match_train import _lan_playing
        n = available_workers(self.pool, _lan_playing(self.home), replay=True)
        self.report["workers"] = n
        return n

    def active(self):
        return {k: v for k, v in self.students.items() if self.rows[k]["active"]}

    def practice(self):
        s = self.s
        if s["waves"] < s["target"]:
            self.study_one()
        if s["waves"] >= s["target"] and not self.stopped():
            self.begin_assessment()

    def study_one(self):
        """Consume one source item without implicitly scheduling another exam."""
        s = self.s
        s["message"] = "Reading high-level replays"
        item = self.corpus.next()
        if item is None:
            return
        frames, source, validation = item
        students = self.active()
        examples = {name: self.rows[name]["examples"] for name in students}
        seconds = {name: 0. for name in students}
        totals = {name: None for name in students}
        air = count = steps = 0
        size, = {student.batch_size for student in students.values()}
        extra = {}
        if not validation and s.get("teamwork"):
            extra["aerials"] = s["teamwork"]["practice"]["aerials"]
            extra["passes"] = s["teamwork"]["practice"]["passes"]
        for batch in batches(frames, "cuda", self.inverse, large=s.get("large", False),
                             validation=validation, **extra):
            if self.world is not None:
                self.observe_world(students["large"], frames, batch, count, validation)
            if validation:
                for name, student in students.items():
                    metrics = student.validation.measure(student.model, batch, student.bias)
                    totals[name] = metrics if totals[name] is None else totals[name]+metrics
            else:
                if s.get("planning"):
                    self.observe_training(students["large"], frames, batch, count)
                teach(students, batch, source, self.teacher, examples, seconds)
                if self.learning is not None:
                    self.learning.retention.observe(batch, int(frames[0, 1]), source, s["trained"]+1)
                air += int(batch.actions[:, 2].isfinite().sum())
                steps += (len(batch.x)+size-1)//size
                for name in examples:
                    examples[name] += len(batch.x)
                if len(batch.x) >= 64:
                    self.probe = (batch.x[:64].cpu().numpy(), batch.history[:64].cpu().numpy())
            count += len(batch.x)
        if validation:
            for name, student in students.items():
                student.validation.rows.append(totals[name].tolist())
                self.rows[name]["validation"] = student.validation.result()
            s["validation"] += 1
            return
        s["airLabels"] += air
        s["trained"] += 1
        s["waves"] += 1
        for name in students:
            self.rows[name]["seconds"] += seconds[name]
            self.rows[name]["updates"] += steps
            self.rows[name]["examples"] += count
        if s["trained"] >= s.get("nextSim", 1):
            self.simulate(students, frames)

    def simulate(self, students, frames):
        from league_brain import watch
        s = self.s
        seed = 13761+s["trained"]
        s["message"] = "Practicing from the same replay positions in GPU self-play"
        self.publish()
        # Saved state is always between source games, never between two
        # candidates on a game. A failed simulation repeats the whole wave.
        times = {}
        scene = s["simulations"]
        name = tuple(students)[scene % len(students)]
        viewer = watch(self.home, self.report["parentGeneration"], self.rows[name]["updates"])
        steps = self.sim.practice(students, frames, seed, seconds=times,
                                  viewer=(viewer, name, scene) if viewer else None)
        if not steps:
            return
        for name in students:
            self.rows[name]["simSteps"] += steps[name]
            self.rows[name]["seconds"] += times[name]
        s["simulations"] += 1
        s["nextSim"] = s["trained"]+SIM_INTERVAL

    def begin_assessment(self):
        s = self.s
        if len(self.active()) != 1 or s.get("reviews", 0)+1 >= REVISIT:
            self.corpus.close()
            self.sim.close()
            torch.cuda.empty_cache()
        if not s["simulations"] or not s["validation"]:
            raise RuntimeError("Assessment requires held-out examples and physical practice")
        if s["incumbent"] and len(self.active()) == 1:
            name = s["incumbent"]
            s["message"] = f"Checking {name} controls, kickoffs and drills"
            self.publish()
            frozen = self.freeze(name)
            self.rows[name]["drills"] = check.drills(frozen)
            self.begin_confirmation(frozen)
            return
        seed = randbits(63)
        games = 6*RUNGS[s["rung"]-1][1]*len(self.active())
        self.trial = dict(seed=seed, scores={}, drivers={})
        s.update(stage="assessment", games=0, planned=games, message="Freezing matched challengers")
        for name in self.active():
            self.rows[name].update(match=None, drills=None)
        self.save()
        self.publish()

    def freeze(self, name):
        update = self.report["updates"]+self.s["trained"]*len(NAMES)+NAMES.index(name)+1
        frozen = check.freeze(self.students[name].model, update, self.template, self.champion, self.probe)
        self.rows[name]["latencyMs"] = frozen["handoff"]["latencyMs"]
        return frozen

    def assess(self):
        s, trial = self.s, self.trial
        jobs = check.plan(trial["seed"], RUNGS[s["rung"]-1][1])
        for name in self.active():
            if self.stopped():
                return
            row = self.rows[name]
            scores = trial["scores"].setdefault(name, {})
            if len(scores) == len(jobs):
                continue
            if name not in trial["drivers"]:
                s["message"] = f"Checking {name} controls, kickoffs and drills"
                self.publish()
                frozen = self.freeze(name)
                row["drills"] = check.drills(frozen)
                trial["drivers"][name] = frozen
                self.save()
            s["message"] = f"Playing mirrored games against the champion with {name}"
            def record(changed):
                row["match"] = check.results(scores, jobs)
                s["games"] = sum(map(len, trial["scores"].values()))
                self.record(changed)
            check.compare(self.home, self.pool, self.capacity, jobs, trial["drivers"][name],
                          self.champion, scores, self.stopped, record)
            self.save()
        if self.stopped():
            return
        if s["games"] != s["planned"]:
            raise RuntimeError("Missing matched games")
        best, ranking = check.select(s["designs"], RUNGS[s["rung"]-1][2])
        self.remember(dict(cycle=s["cycle"], rung=s["rung"], seed=trial["seed"], ranking=ranking))
        self.trial = None
        if s["rung"] == len(RUNGS):
            s["incumbent"] = best
            self.begin_confirmation(trial["drivers"][best])
        else:
            s.update(stage="practice", games=0, planned=0, rung=s["rung"]+1, waves=0,
                     target=RUNGS[s["rung"]][0], message="Continuing with the leading designs")
            self.save()
            self.publish()

    def record(self, changed):
        if changed or monotonic()-self.last_save > 12.:
            self.save()
        if changed or monotonic()-self.last_news >= 1.:
            self.publish()

    def begin_confirmation(self, frozen):
        self.test = league_exam.begin(frozen, self.champion)
        self.rows[self.s["incumbent"]]["match"] = None
        self.s.update(stage="confirmation", games=0, planned=league_exam.TOTAL,
                      message="Independent full games against the champion and Nexto")
        self.prepare_overlap()
        self.save()
        self.publish()

    def prepare_overlap(self):
        # Absence of 'parallel' identifies a checkpoint from the serial
        # scheduler. Its waves belong to the *completed* practice block.
        s = self.s
        if "parallel" not in s:
            s.update(parallel=s.get("reviews", 0)+1 < REVISIT, waves=0, target=CONTINUE)

    def advance_during_review(self):
        s = self.s
        if not s["parallel"] or s["waves"] >= s["target"]:
            return False
        league_capacity()
        self.study_one()
        if s["waves"] == s["target"]:
            s["message"] = "Next practice block complete. Finishing the frozen match test."
        return True

    def confirmation(self):
        s = self.s
        self.prepare_overlap()
        def record(changed):
            status = league_exam.summary(self.test)
            s.update(games=status["completed"], planned=status["total"])
            self.rows[s["incumbent"]]["match"] = dict(status["headToHead"], byMode={
                m: g["headToHead"] for m, g in status["modes"].items()})
            self.record(changed)
        result = check.confirm(self.home, self.pool, self.capacity, self.test, self.stopped, record,
                               self.advance_during_review if s["parallel"] else None)
        if not self.test["done"]:
            return
        self.remember(dict(cycle=s["cycle"], confirmation=result, overlap=s["waves"]))
        if result["promote"]:
            self.champion = self.test["candidate"]
            s["champion"] = self.champion["update"]
        s.pop("parallel")
        s.update(stage="practice", planned=0, games=0,
                 message="Training the best design on the remaining library", lastDecision=result["reason"])
        s["reviews"] = s.get("reviews", 0)+1
        if s["reviews"] >= REVISIT and not s.get("large"):
            # Re-open the budget to every saved learner. No optimizer is
            # discarded and the confirmed champion stays frozen.
            s.update(cycle=s["cycle"]+1, reviews=0, rung=1, target=RUNGS[0][0],
                     message="Reassessing all six saved designs on the next games")
            for info in self.rows.values():
                info.update(active=True, match=None, drills=None)
                self.students[info["name"]].validation.rows.clear()
                info["validation"] = None
        self.test = None
        self.save()
        if result["promote"]:
            self.promote()
        self.publish()

    def remember(self, item):
        self.ledger = (self.ledger+[deepcopy(item)])[-64:]

    def promote(self):
        from league_live import publish_design
        archive = self.folder/"champions"
        archive.mkdir(exist_ok=True)
        path = archive/f"design-{self.champion['update']}.pt"
        if not path.exists():
            save(path, self.champion)
        publish_design(self.folder, self.champion, self.report["parentGeneration"], self.report["academy"])

    def run(self, watch=True):
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            self.open()
            self.publish()
            while not self.stopped():
                league_capacity()
                if self.s["stage"] == "practice":
                    self.practice()
                elif self.s["stage"] == "assessment":
                    self.assess()
                else:
                    self.confirmation()
                if monotonic()-self.last_save > self.save_interval:
                    self.save()
                if monotonic()-self.last_news > .8:
                    self.publish()
                if not watch:
                    break
            self.save()
            self.publish("paused")
        except Exception as exc:
            # Don't save in-flight gradients or an advanced cursor after a failure.
            (self.root/"paused").touch()
            self.publish("error", error=f"{type(exc).__name__}: {exc}"[:240])
            raise
        finally:
            self.sim.close()
            if self.corpus:
                self.corpus.close()
            if self.pool:
                self.pool.close()
