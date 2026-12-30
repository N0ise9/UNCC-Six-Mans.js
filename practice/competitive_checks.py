"""One background RocketSim wave at a time. The learner owns all course state."""
from concurrent.futures import ThreadPoolExecutor

import competitive_course as course
import competitive_precision as precision


# Two complete rotations even when half the schedule is dedicated to one mode.
PRACTICE_WAVES = 12


def freeze(model, update):
    """Own every byte. A detached tensor may still alias its optimizer's weights."""
    import torch
    moves = model.export().moves
    return dict(update=update, precision=getattr(model, "precision", False),
                model={k: v.detach().to("cpu", copy=True) for k, v in model.model.state_dict().items()},
                moves=[torch.from_numpy(a.copy()) for a in moves.arrays()])


def driver(snapshot):
    from dataclasses import replace
    from gpu_moves import restore
    from match_freedom import Direct, DirectLearner
    copy = DirectLearner("cpu")
    copy.model.load_state_dict(snapshot["model"])
    fast = snapshot.get("precision", False)
    if type(fast) is not bool:
        raise ValueError("Invalid league control cadence")
    moves = restore(snapshot["moves"])
    if "directSpawns" in snapshot:
        moves = replace(moves, direct_spawns=snapshot["directSpawns"])
        if moves.direct_spawns and not fast:
            raise ValueError("A direct kickoff requires the precision driver")
    design = None
    if "design" in snapshot:
        from league_live import _design
        if not fast:
            raise ValueError("A design requires the precision driver")
        design = _design(snapshot["design"])
    return Direct(copy.export().weights, moves, precision=fast, design=design)


def pin(trainer):
    """Also migrate a partially graded legacy paper, whose learner was paused."""
    r, state = trainer.report, trainer.state
    pending = state["pending"]
    if not pending:
        if "frozen" in state:
            raise ValueError("Orphaned exam snapshot")
        return
    paper = course.current(r, pending["area"])[pending["kind"]]
    if "frozen" not in state:
        if paper["update"] != r["updates"]:
            raise ValueError("Missing frozen exam weights")
        state["frozen"] = freeze(trainer.model, r["updates"])
    if state["frozen"]["update"] != paper["update"] or paper["update"] > r["updates"]:
        raise ValueError("Exam weights do not match the paper")
    r["testingUpdate"] = paper["update"]


def grade(trainer, rows):
    """Placement, graduation and every retention test use ONE immutable driver."""
    r, state = trainer.report, trainer.state
    frozen = state["frozen"]
    pending = state["pending"]
    kind, area = pending["kind"], pending["area"]
    course.assessed(r, state, rows)
    r["testedStarts"] = r.get("testedStarts", 0) + len(rows)
    if pending is state["pending"]:
        return
    result = course.current(r, area)[kind]
    if state["pending"]:
        # begin() used the live step. The next paper still belongs to this copy.
        nxt = state["pending"]
        course.current(r, nxt["area"])[nxt["kind"]]["update"] = frozen["update"]
        return
    if result["qualified"] and kind in ("exam", "retention"):
        # Never attribute a passed exam to newer, untested weights.
        trainer.snapshot("qualified.pt", frozen)
        r["qualifiedUpdate"] = frozen["update"]
    r.pop("testingUpdate")
    del state["frozen"]
    state["gpuWindow"] = 0


class Examiner:
    """No queued backlog and no shared, mutable model or report in the worker."""
    def __init__(self, trainer, episode):
        self.trainer = trainer
        self.episode = episode
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="RocketSim-exams")
        self.future = self.task = self.frozen = self.driver = None

    def poll(self, wait=False):
        if self.future is None or (not wait and not self.future.done()):
            return False
        t = self.trainer
        result = self.future.result()
        self.future = None
        kind, request = self.task
        self.task = None
        if kind == "precision":
            precision.record(t.report, t.state, *request, result)
            t.state["nextPrecision"] = t.report["updates"] + 20
        else:
            rows = course.validate(result, request)
            t.pool.completed(False, len(rows))
            grade(t, rows)
        t.report["resources"] = t.pool.snapshot()
        return True

    def schedule(self, workers, playing):
        if self.future is not None:
            return
        t = self.trainer
        r, state = t.report, t.state
        if state["pending"]:
            pin(t)
            if self.frozen is not state["frozen"]:
                self.frozen = state["frozen"]
                self.driver = driver(self.frozen)
            jobs = course.plan(r, state, workers)
            placement = state["pending"]["kind"] == "placement"
            self.task = ("paper", jobs)
            self.future = self.executor.submit(t.pool.wave, self.episode, [
                (t.home, t.reference, self.driver, job, placement) for job in jobs])
            return
        self.frozen = self.driver = None
        if not playing and r["updates"] >= state.get("nextPrecision", 0):
            request = precision.next_paper(state)
            if request:
                self.task = ("precision", request)
                self.future = self.executor.submit(precision.check, t.home / "academy", t.pool, *request)

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
