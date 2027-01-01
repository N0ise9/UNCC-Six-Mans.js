"""Continuous large-driver training with independent, frozen match checks."""
from hashlib import sha256
import logging
from time import monotonic

import torch

from academy_train import save
from academy_workers import SimulationPool, league_capacity
from league_brain import watch
from league_design import NAMES
import league_design_check as check
import league_exam
import league_memory
import league_reward_diagnostics as diagnostics
import league_shadow_lan
import league_world_data
from league_world import World
from neural_sparring import available
from league_inverse import Inverse
from league_large_lessons import LargeStudent, Reference
from league_large_play import LeaguePractice, Handover, GROUP, SEATS, block, branch_sources
import league_skill_practice
from league_search import CHECKPOINT, Corpus, Search, initial, restore
from match_freedom import _parameters
from league_large_accuracy import BUTTONS
from league_progress import Progress
from league_learning import Learning
from league_teamwork import Teamwork

FILE = "large-training.pt"
ENABLED = "large.enabled"
FIRST, BLOCK = 384, 1024


def champion_history(ledger):
    """Recent final decisions, including direct results from older mixed exams."""
    split = {item["candidate"] for item in ledger if "retiredMixed" in item}
    rows = []
    for item in reversed(ledger):
        result = item.get("confirmation")
        if not isinstance(result, dict):
            continue
        kind, phase = result.get("kind", "legacy"), result.get("phase")
        if kind not in ("champion", "legacy") or phase not in ("screen", "confirmation"):
            continue
        direct = kind == "champion"
        games = league_exam.CHAMPION_TOTAL if phase == "screen" else league_exam.CHAMPION_CONFIRMED
        total = games if direct else (league_exam.TOTAL if phase == "screen" else league_exam.CONFIRMED)
        update, champion = result.get("candidateUpdate"), result.get("championUpdate")
        promote, reason = result.get("promote"), result.get("reason")
        score = result.get("headToHead")
        if (type(update) is not int or type(champion) is not int or not 0 <= champion < update
                or rows and update >= rows[-1]["candidateUpdate"]
                or result.get("completed") != total or result.get("total") != total
                or type(promote) is not bool or promote and phase == "screen"
                or not isinstance(reason, str) or not reason or not isinstance(score, dict)):
            continue
        counts = {k: score.get(k) for k in ("games", "wins", "draws", "losses", "goalsFor", "goalsAgainst")}
        if (any(type(v) is not int or v < 0 for v in counts.values()) or counts["games"] != games
                or counts["wins"]+counts["draws"]+counts["losses"] != games):
            continue
        row = dict(candidateUpdate=update, championUpdate=champion, promote=promote,
                   phase=phase, reason=reason, headToHead=counts)
        # A mixed exam timed both opponents together. When a legacy check
        # resumed under the split schedule, only the remaining games were timed.
        seconds = result.get("activeSeconds")
        if direct and update not in split and type(seconds) is int and seconds >= 0:
            row["activeSeconds"] = seconds
        rows.append(row)
        if len(rows) == 5:
            break
    return rows


def planning_state():
    counts = dict.fromkeys(("replay", "regulation", "alternatives", "targeted", "unavailable",
                            "groups", "diverged", "opportunities", "attempts", "completed",
                            "retained", "pressureAttempts", "pressureCompleted", "better",
                            "observed", "contrasts"), 0)
    return dict(version=1, mix=[35, 35, 20, 10], focus="air", **counts)


def rehearsal_focus(done, counts):
    # Alternate air setups with the weakest press F1 on training games.
    # Rotate through the others occasionally. Held-out games never choose
    # what the learner rehearses, even when their sample is much larger.
    if done % 2 == 0:
        return "air"
    if done % 6 == 5:
        return BUTTONS[(done//6) % len(BUTTONS)]
    def score(i):
        matched, expected, predicted = counts[i]
        return (2.*matched+1.)/(expected+predicted+1.) if expected > 5 else 2.
    return BUTTONS[min(range(3), key=score)]


class LargeTraining(Search):
    # Save at every stage boundary and pause. Batch match reports between
    # saves so that a 100+ MiB checkpoint isn't rewritten for every result.
    save_interval = 60.
    requires_nexto = False

    def __init__(self, home, workers):
        super().__init__(home, workers)
        self.file = self.folder/FILE
        self.sim = LeaguePractice(self.home / "match")
        self.handover = None
        self.world_probe = None
        self.progress = None
        self.last_observer = None
        self.last_learner = None
        self.reward_history = []

    def save(self):
        super().save()
        # LAN consumes a frozen CPU export. Never let a locked optional
        # preview file invalidate a durable training checkpoint or approval.
        update = self.s["offset"]+self.s["trained"]
        if self.last_learner != update:
            from league_live import publish_learner
            try:
                learner = check.packet(self.students["large"].model, update, self.template)
                learner["directSpawns"] = self.champion.get("directSpawns", 0)
                publish_learner(self.folder, learner, self.report["parentGeneration"], self.report["academy"])
                self.last_learner = update
                self.s["lanLearner"] = update
                self.s.pop("lanExportIssue", None)
            except (OSError, ValueError):
                logging.exception("Could not refresh optional LAN learner")
                self.s["lanExportIssue"] = True
        # This optional export is consumed by the LAN display worker only.
        if (self.last_observer is None or monotonic()-self.last_observer >= self.save_interval
                or self.stopped()):
            if league_shadow_lan.publish(self.home, self.students["large"], self.world):
                self.last_observer = monotonic()

    def run(self, watch=True):
        try:
            super().run(watch)
        finally:
            if self.progress is not None:
                self.progress.close()

    def stopped(self):
        return super().stopped() or not (self.folder/ENABLED).is_file()

    def open(self):
        from match_train import _pool_capacity
        import league_replay_alignment
        old = self.load_base()
        previous = self.folder/CHECKPOINT
        design = restore(previous)
        if design["source"] != self.source or design["version"] != 1:
            raise ValueError("The previous driver and replay checkpoints do not match")
        self.source = sha256(previous.read_bytes()).hexdigest()
        saved = restore(self.file) if self.file.is_file() else None
        if saved and (saved["version"] != 1 or saved["source"] != self.source):
            raise ValueError("Refusing to change the large driver's reference mid-training")
        league_replay_alignment.migrate(saved)
        self.teacher = Reference(design["students"]["residual"]["model"], "cuda")
        self.template = old["champion"]
        self.champion = (saved or design)["champion"]
        self.ledger = saved["ledger"] if saved else []
        self.trial = saved["trial"] if saved else None
        self.test = saved["test"] if saved else None
        torch.manual_seed(6235109)
        student = LargeStudent("cuda", saved and saved["students"]["large"])
        # Only the approved launch library may demonstrate a kickoff.
        if self.template.get("moves") is not None:
            student.launch_reference = self.template["moves"], self.champion.get("directSpawns", 0)
        self.students = {"large": student}
        self.s = s = saved["search"] if saved else initial(old, self.students)
        self.reward_history = (saved or {}).get("rewardHistory", [])[-diagnostics.WINDOWS:]
        s["replayAlignment"] = league_replay_alignment.VERSION
        self.rows = {r["name"]: r for r in s["designs"]}
        if not saved:
            reference = self.report["updates"]+design["search"]["trained"]*len(NAMES)+NAMES.index("residual")+1
            critic = sum(t.numel() for t in student.model.critic.parameters())
            counts = dict.fromkeys(("decisions", "optimized", "steps", "regulation", "handovers",
                                    "finished", "goals", "touches", "draws", "duel", "doubles", "standard"), 0)
            s.update(large=True, incumbent="large", rungs=1, target=FIRST,
                     history=student.model.history_shape[0], actorParams=self.rows["large"]["params"]-critic,
                     champion=self.champion["update"], reference=reference, simStats=counts,
                     offset=max(reference+len(NAMES), self.champion["update"]))
        if (not s.get("large") or s["incumbent"] != "large" or list(self.active()) != ["large"]
                or s["champion"] != self.champion["update"] or
                s["stage"] not in ("practice", "assessment", "confirmation") or
                (s["stage"] == "confirmation") != (self.test is not None) or
                (s["stage"] == "assessment") != (self.trial is not None) or
                (s["stage"] != "practice") != bool(s.get("parallel"))):
            raise ValueError("Inconsistent large-driver checkpoint")
        self.restore_review()
        if "world" in s and (not saved or not saved.get("world")):
            raise ValueError("Missing trained world model")
        self.world = World(student.bias.device, saved and saved.get("world"))
        self.world.start_reward_review(s["offset"]+s["trained"], self.reward_history)
        s["rewardDiagnostics"] = diagnostics.report(self.reward_history)
        self.teams = Teamwork(self.home, s, student.bias.device)
        s["world"] = self.world.report()
        s.update(regulationSeats=GROUP*SEATS, history=league_memory.SHORT,
                 memoryTimes=list(league_memory.TIMES), matchMemory=True)
        self.rows["large"]["params"] = sum(p.numel() for p in student.model.parameters())
        s["actorParams"] = self.rows["large"]["params"]-sum(p.numel() for p in student.model.critic.parameters())
        s.setdefault("planning", planning_state())
        s.setdefault("practiceTiming", [[0., 0., 0.] for _ in BUTTONS])
        if s["planning"]["version"] != 1:
            raise ValueError("Unknown planning checkpoint")
        if not 0 <= s.setdefault("pendingRegulation", 0) < GROUP:
            raise ValueError("Invalid number of pending regulation windows")
        self.report.update(architecture=s, device=torch.cuda.get_device_name(0))
        self.corpus = Corpus(self.home, s, design["corpus"]["cursor"], saved and saved["corpus"])
        self.inverse = Inverse.restore((saved or design)["inverse"], "cuda")
        s.update(inverseEnabled=bool(self.inverse.enabled), inverseValidation=self.inverse.report)
        if saved:
            torch.set_rng_state(saved["random"])
            torch.cuda.set_rng_state(saved["cuda"])
        self.pool = SimulationPool(_pool_capacity(self.workers, capacity_check=league_capacity),
                                   capacity_check=league_capacity)
        self.progress = Progress(self.home, s)
        self.progress.tick(student, self.inverse, self.template)
        self.learning = Learning(self.home, self.folder, self.source, saved and saved.get("learning"))
        self.update_learning()
        self.save()
        if self.champion.get("design", {}).get("name") == "large":
            self.promote()

    def study_one(self):
        before = self.s["trained"]
        super().study_one()
        student = self.students["large"]
        if self.learning is not None and self.s["trained"] > before:
            self.learning.rehearse(student, self.s["trained"], self.rows["large"]["examples"],
                                   world=self.world)
            self.update_learning()
        if self.world is not None:
            if self.world_probe is not None:
                self.sim.validate_world(student, self.world_probe, self.world, 901022+self.s["validation"])
                # Synthetic evaluation continues when this held-out replay
                # does not contain any usable grounded reset positions.
                if self.world.planner.ready:
                    self.sim.check_scenarios(student, self.world, self.s["validation"]//4)
                self.world_probe = None
            self.world.pending = None
            self.s["world"] = self.world.report()
        if self.progress is not None and not self.stopped():
            self.progress.tick(student, self.inverse, self.template)

    def observe_world(self, student, frames, batch, count, validation):
        # Keep the same whole-game split as imitation. No held-out scene can
        # enter gradient updates, rehearsal, PPO or the in-game viewer.
        labels = {}
        data = league_world_data.replay(batch, frames, count, capture=labels)
        if not validation:
            self.world.learn(student, data, **labels)
            return
        self.world.validate(student, data, **labels)
        if not count and self.s["validation"] % 4 == 0:
            self.world_probe = Handover(frames, 901023+self.s["validation"], student.bias.device,
                                        "alternatives", None, held_out=True)
        if self.world_probe is not None:
            self.world_probe.collect(batch.history, batch.x, count)

    def update_learning(self):
        student = self.students["large"]
        self.learning.assess(student, self.inverse, self.s["trained"], self.s["progress"].get("keys", ()))
        self.s["learning"] = self.learning.report(student, self.rows["large"]["examples"])

    def remember(self, item):
        # Archive the exact frozen exam packet, even when the live learner
        # has advanced by hundreds of games since that candidate was chosen.
        if self.learning is not None and "confirmation" in item:
            self.learning.consider(self.test["candidate"], item["confirmation"])
            self.update_learning()
        super().remember(item)

    @torch.no_grad()
    def observe_training(self, student, frames, batch, count):
        if self.learning is not None:
            self.learning.observe_controls(batch, 2*int(frames[0, 1]), count, self.s["trained"])
        if not count:
            self.measure_training(student, batch)
            plan = self.s["planning"]
            plan["focus"] = rehearsal_focus(plan["targeted"], self.s["practiceTiming"])
            kind = block(plan["replay"], self.s["pendingRegulation"])
            self.handover = Handover(frames, 104322+self.s["trained"], student.bias.device,
                                     kind, plan["focus"], held_out=False) if kind else None
        if self.handover is not None:
            self.handover.collect(batch.history, batch.x, count)

    @torch.no_grad()
    def measure_training(self, student, batch):
        # A systematic sample of the current replay, before augmentation
        # or fitting. Avoid striding by a multiple of the roster size.
        from league_imitation import known_controls
        take = slice(None, None, 23)
        x = batch.x[take].clone()
        known_controls(x)
        prediction, _ = student.model(x, batch.history[take])
        on = _parameters(prediction, torch.tanh)[2]+student.bias >= 0.
        y = batch.actions[take, 5:]
        valid = (batch.play[take, -3:] == 0.) & y.isfinite()
        hits = torch.stack((valid & on & (y == 1.), valid & (y == 1.), valid & on), -1)
        counts = hits.sum(0).tolist()
        running = self.s["practiceTiming"]
        for i, row in enumerate(counts):
            running[i] = [.97*a+b for a, b in zip(running[i], row, strict=True)]

    def simulate(self, students, frames):
        s, row = self.s, self.rows["large"]
        viewer = watch(self.home, self.report["parentGeneration"], s["offset"]+s["trained"], record=True)
        if viewer is not None:
            viewer.world = self.world
        stats = s["simStats"]
        plan = s["planning"]
        mode, report, seconds, s["pendingRegulation"] = self.sim.run(
            students["large"], frames, 104321+s["trained"], s["trained"]-1,
            stats["regulation"], s["pendingRegulation"], viewer, planning=plan, handover=self.handover,
            world=self.world)
        self.handover = None
        self.teams.tick(self.sim.handovers, students["large"], self.champion, s, frames, self.stopped)
        if mode is None:
            s["message"] = "Learning from replays and preparing the next GPU match batch"
            return
        if report.get("regulation"):
            s["rewardDiagnostics"] = diagnostics.record(
                self.reward_history, mode, s["offset"]+s["trained"], self.sim.pool[mode].reward_sample)
        # Every fourth regulation batch rotates through all three team
        # sizes. Keep the match, replay handovers and their exam split intact.
        if report.get("regulation") and stats["regulation"] % 4 == 0:
            began = monotonic()
            extra = league_skill_practice.practice(self.sim.handovers, students["large"],
                                                    self.world.adaptive, mode,
                                                    7043911+s["trained"], branch_sources)
            for name, count in zip(("decisions", "optimized", "steps"), extra, strict=True):
                report[name] += count
            seconds += monotonic()-began
        s["simulations"] += 1
        report[("duel", "doubles", "standard")[mode-1]] = 1
        for metric, value in report.items():
            stats[metric] = stats.get(metric, 0)+value
        row["simSteps"] += report["decisions"]
        row["seconds"] += seconds
        if s["stage"] == "practice":
            s["message"] = "Learning from replays and continuous GPU matches"
        elif s["stage"] == "assessment":
            s["message"] = "Benchmarking against Nexto while learning continues"
        else:
            s["message"] = "Testing against the champion while learning continues"

    def record(self, changed):
        if self.progress is not None:
            self.progress.poll()
        if monotonic()-self.last_save > self.save_interval:
            self.save()
        if changed or monotonic()-self.last_news >= 1.:
            self.publish()

    def begin_assessment(self):
        s, row = self.s, self.rows["large"]
        if not s["simStats"].get("optimized") or not s["validation"]:
            raise RuntimeError("Missing held-out validation or physical practice")
        s.update(message="Verifying the frozen controls, kickoffs and drills")
        self.publish()
        frozen = check.freeze(self.students["large"].model, s["offset"]+s["trained"],
                              self.template, self.champion, self.probe)
        row["latencyMs"] = frozen["handoff"]["latencyMs"]
        row["drills"] = check.drills(frozen)
        s.update(parallel=True, waves=0, target=BLOCK)
        self.start_challenge(frozen)
        self.save()
        self.publish()

    def start_challenge(self, frozen):
        self.trial = None
        self.test = league_exam.begin(frozen, self.champion, kind="champion")
        self.s.update(independentNexto=True, stage="confirmation", candidate=frozen["update"],
                      challengedChampion=self.champion["update"], nexto=None, nextoUnavailable=False,
                      message="Playing the frozen champion")
        self.review_progress(self.test)

    def restore_review(self):
        """Resume the same frozen driver, including a pre-split review in flight."""
        s = self.s
        if not s.get("independentNexto"):
            s.pop("comparison", None)
            s.update(independentNexto=True, nexto=None, nextoUnavailable=False)
            if self.trial is not None:
                # A partial Residual check is historical only. Its candidate and
                # all overlapping learner updates carry into the direct exam.
                old = self.trial
                self.remember(dict(candidate=s["candidate"], retiredResidual=dict(
                    seed=old["seed"], scores=old["scores"])))
                self.start_challenge(old["candidate"])
            elif self.test is not None:
                old = self.test
                direct, benchmark = league_exam.separate(old)
                self.remember(dict(candidate=s["candidate"], retiredMixed={
                    k: old[k] for k in ("seed", "scores", "evidence", "activeSeconds") if k in old}))
                # Only the original matched starts can be reused as benchmark
                # draws. Never copy driver tensors into the history ledger.
                direct["benchmarkScores"] = benchmark["scores"]
                self.test = direct
                s.update(challengedChampion=old["champion"]["update"], message="Playing the frozen champion")
            else:
                last = next((r["confirmation"] for r in reversed(self.ledger) if "confirmation" in r), None)
                if last and last["candidateUpdate"] == s.get("candidate"):
                    s["challengedChampion"] = last["championUpdate"]
        s["championHistory"] = champion_history(self.ledger)
        review = self.test if self.test is not None else self.trial
        if review is not None:
            if (review.get("kind") != ("champion" if self.test is not None else "nexto")
                    or review["candidate"]["update"] != s["candidate"]
                    or review["champion"]["update"] != s["challengedChampion"]
                    or self.test is not None and s["challengedChampion"] != s["champion"]):
                raise ValueError("Inconsistent frozen review identity")
            self.review_progress(review)

    def review_progress(self, review):
        status = league_exam.summary(review)
        self.s.update(games=status["completed"], planned=status["total"])
        direct = review["kind"] == "champion"
        key = "headToHead" if direct else "candidateNexto"
        match = dict(status[key], byMode={m: g[key] for m, g in status["modes"].items()})
        if direct:
            self.rows["large"]["match"] = match
        else:
            self.s["nexto"] = match

    def run_review(self, review):
        def record(changed):
            self.review_progress(review)
            self.record(changed)
        result = check.confirm(self.home, self.pool, self.capacity, review, self.stopped, record,
                               self.advance_during_review)
        self.review_progress(review)
        return result

    def confirmation(self):
        s, test = self.s, self.test
        result = self.run_review(test)
        if not test["done"]:
            return
        self.remember(dict(cycle=s["cycle"], confirmation=result, overlap=s["waves"]))
        s["championHistory"] = champion_history(self.ledger)
        if result["promote"]:
            self.champion = test["candidate"]
            s["champion"] = self.champion["update"]
            self.sim.approved_launches(self.students["large"], self.champion.get("directSpawns", 0))
        # Commit the decision before any external games. The learner can be
        # hundreds of updates ahead, so reuse the actual tested packet.
        self.trial = league_exam.begin(test["candidate"], test["champion"], seed=test["seed"], kind="nexto")
        self.trial["scores"] = test.get("benchmarkScores", {})
        self.trial["done"] = len(self.trial["scores"]) == league_exam.NEXTO_TOTAL
        self.test = None
        s.update(stage="assessment", reviews=s.get("reviews", 0)+1, lastDecision=result["reason"],
                 message="Benchmarking the tested candidate against Nexto")
        self.review_progress(self.trial)
        self.save()
        if result["promote"]:
            self.promote()
        self.publish()

    def assess(self):
        s, trial = self.s, self.trial
        if trial["done"] or available(self.home/"sparring/nexto"):
            result = self.run_review(trial)
            if not trial["done"]:
                return
            self.remember(dict(candidate=s["candidate"], benchmark=result))
        else:
            s["nextoUnavailable"] = True
            self.remember(dict(candidate=s["candidate"], nextoUnavailable=True, partial=s["nexto"]))
        self.trial = None
        s.pop("parallel")
        s.update(stage="practice", games=0, planned=0, message="Learning from replays and continuous GPU matches")
        self.save()
        self.publish()

    def promote(self):
        from league_live import publish_design
        if self.champion["design"]["name"] != "large":
            raise ValueError("Only an approved large driver can replace the live large champion")
        archive = self.folder/"champions"
        archive.mkdir(exist_ok=True)
        path = archive/f"large-{self.champion['update']}.pt"
        if not path.exists():
            save(path, self.champion)
        publish_design(self.folder, self.champion, self.report["parentGeneration"], self.report["academy"])
