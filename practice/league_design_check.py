"""Frozen matches for resource allocation. Only an independent league exam can promote."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from queue import Empty
from random import Random
from secrets import randbits
from time import monotonic, perf_counter_ns, sleep

import numpy as np
import torch

from competitive_checks import driver
import league_competency
import league_exam
from league_handoff import openings
from league_workers import Round
from match_freedom import INPUTS, PRESSES, _parameters, history_shape


def plan(seed, pairs):
    draws = Random(seed)
    return [(mode, draw, color, "headToHead") for _ in range(pairs) for mode in (1, 2, 3)
            for draw in [draws.getrandbits(61)] for color in (0, 1)]


def results(scores, jobs):
    if not scores:
        return None
    table = league_exam._rows()
    for i, (a, b) in scores.items():
        if not 0 <= i < len(jobs) or min(a, b) < 0:
            raise ValueError("Invalid architecture assessment result")
        league_exam._add(table, jobs[i][0], "headToHead", a, b)
    return dict(table["headToHead"], byMode={k: v["headToHead"] for k, v in table["modes"].items()})


def ranking(row):
    # All contenders receive exactly the same number of games per mode.
    # Match points are primary. Prefer balanced play on ties, then the goal
    # differential and execution. Validation is never a promotion criterion.
    g, skills = row["match"], row["drills"]
    return (2*g["wins"] + g["draws"], min(2*m["wins"]+m["draws"] for m in g["byMode"].values()),
            g["goalsFor"]-g["goalsAgainst"], skills["defense"], skills["recovery"],
            skills["approaches"], -row["params"])


@torch.no_grad()
def parity(model, cpu, probe=None):
    if probe is None:
        random = np.random.default_rng(7366)
        x = random.normal(0., .3, (64, INPUTS)).astype(np.float32)
        x[:, -8:] = 0
        x[:, 193] = np.arange(len(x))%2
        h = random.normal(0., .3, (len(x), *history_shape(cpu))).astype(np.float32)
        h[:, :, -1] = 1.
        h[:8] = 0
    else:
        x, h = probe
    if len(x) < 5 or h.shape != (len(x), *history_shape(cpu)):
        raise ValueError("Invalid driver probe history or sample count")
    device = next(model.parameters()).device
    raw = model(torch.as_tensor(x, device=device), torch.as_tensor(h, device=device))[0].cpu().numpy()
    times, out = [], []
    for i, (v, w) in enumerate(zip(x, h, strict=True)):
        start = perf_counter_ns()
        out.append(cpu(v, w))
        if i >= 4:
            times.append((perf_counter_ns()-start)/1e6)
    actual = np.stack(out)
    if not np.allclose(raw, actual, atol=.00015, rtol=.0001):
        raise ValueError("Design export differs from trained controller")
    m, _, p = _parameters(raw, np.tanh)
    n, _, q = _parameters(actual, np.tanh)
    if not np.array_equal(p+PRESSES >= 0, q+PRESSES >= 0):
        raise ValueError("Design export changed a button")
    return dict(decisions=len(x), maxAnalogError=float(np.abs(m-n).max()),
                latencyMs=round(float(np.percentile(times, 95)), 4))


def packet(model, update, template):
    export = model.export()
    export["weights"] = {k: torch.from_numpy(v) for k, v in export["weights"].items()}
    return dict(update=update, precision=True, model=template["model"], moves=template["moves"],
                design=export)


def drills(snapshot, *, pace=False):
    report = league_competency.evaluate(snapshot, pace=pace)
    scores = dict(approaches=report["left"]["hits"]+report["right"]["hits"],
                  recovery=report["recovery"]["hits"], defense=report["defense"]["hits"],
                  positioning=report["positioning"]["hits"])
    if pace:
        scores.update({key: report[key]["hits"] for key in ("quickApproach", "quickRecovery")})
    return scores


def compare(home, pool, capacity, jobs, candidate, champion, scores, stopping, record, practice=None):
    """Pause on a ten-second match slice and replay only unfinished draws on resume."""
    trial = Round(pool, capacity(), jobs, scores, league_exam._slice, home,
                  randbits(96), (driver(candidate), driver(champion)))
    with ThreadPoolExecutor(1) as executor:
        task = executor.submit(trial.run)
        deadline = 0.
        try:
            while True:
                if stopping():
                    trial.stop.set()
                done = task.done()
                changed = False
                while True:
                    try:
                        idx, score, *_ = trial.ready.get_nowait()
                    except Empty:
                        break
                    if idx in scores:
                        raise RuntimeError("Repeated architecture game")
                    scores[idx] = score
                    changed = True
                if changed or monotonic() > deadline:
                    trial.workers = capacity()
                    record(changed)
                    deadline = monotonic()+1.
                if done:
                    task.result()
                    return
                if practice is None or stopping() or not practice():
                    sleep(.15)
        finally:
            trial.stop.set()


def freeze(model, update, template, champion, probe):
    snapshot = packet(model, update, template)
    actor = driver(snapshot)
    audit = parity(model, actor.design, probe)
    mask, launches = openings(actor, driver(champion))
    snapshot.update(directSpawns=mask, handoff=dict(audit, kickoffs=launches))
    return snapshot


def confirm(home, pool, capacity, test, stopping, record, practice=None):
    # Fresh league seeds are independent of every ranking match. Preserve
    # the ordinary full-match screen, Nexto checks and confirmation logic.
    examiner = league_exam.Examiner(home, pool)
    try:
        while not test["done"] and not stopping():
            examiner.schedule(test, capacity())
            # The workers own immutable exam packets. Keep all mutations of
            # the training state and poll/save operations on the main thread.
            # Never advance beyond the next checkpoint while its predecessor
            # is still competing, even during extended 144-game tests.
            deadline = monotonic()+.35
            while not stopping() and monotonic() < deadline:
                if practice is None or not practice():
                    sleep(max(0., deadline-monotonic()))
                    break
            record(examiner.poll(test))
        if examiner.future is not None:
            record(examiner.poll(test, wait=True))
    finally:
        examiner.close()
    return league_exam.summary(test)


def select(rows, remaining):
    active = [row for row in rows if row["active"]]
    if not active or any(not r.get("match") or not r.get("drills") for r in active):
        raise ValueError("Missing matched performance evidence")
    if len({r["match"]["games"] for r in active}) != 1:
        raise ValueError("Unequal match budgets")
    ordered = sorted(active, key=ranking, reverse=True)
    for index, row in enumerate(ordered):
        row["active"] = index < remaining
    return ordered[0]["name"], deepcopy(ordered)
