"""Offline match learning. Keeps the Academy and LAN policies read-only."""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from collections import deque
from contextlib import ExitStack
from concurrent.futures import Future, ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing
from random import Random

import psutil

import match_creation
import match_opponents
import match_rehearsal
from match_rollout import play, summarize, FINISHES, STARTS
from policy import HOME, save_snapshot
from run import exclusive

# Mode, seconds per rollout, name and concrete held-out qualification.
STAGES = (
    (1, 12, "Reading the play", "Find an open-play touch in at least half of the test games."),
    (1, 16, "Deciding under pressure", "Produce a shot or save in at least one third of the test games."),
    (1, 20, "Linking skills", "Link two different touches without losing possession in 1 of 6 games."),
    (1, 30, "Competitive 1v1", "Outscore the test field and win at least one third of the games."),
    (2, 30, "Teamwork in 2v2", "Combine with a teammate in 1 of 6 games and hold an even goal difference."),
    (3, 30, "Rotations in 3v3", "Combine in 1 of 6 games, hold an even goal difference and limit double commits to 1% of play."),
    (0, 45, "Continuous competition", "Rotate 1v1, 2v2 and 3v3. Keep testing against frozen opponents and Nexto."),
)
EVERY = 32
FORMAT = 8
SCRIPT = ("balanced", "patient", "rush")


def describe(r):
    mode, _, name, goal = STAGES[r["stage"]-1]
    r.update(mode=mode or 1 + (r["stageUpdates"]//EVERY) % 3,
             stageName=name, stageGoal=goal + (" Pass two consecutive checks." if mode else ""))


def initial():
    report = dict(version=1, generation=0, approvedGeneration=0, stage=1, stageUpdates=0, stageProgress=0.,
                  streak=0, evaluations=0, history=[], benchmarks=[], totals=dict(games=0, decisions=0),
                  lastEvaluation="Baseline pending.")
    describe(report)
    return report


def seed(generation, i, test=False):
    # Each held-out seed is used only by its matched pairs. Never use a
    # held-out decision, reward, or exam row for a gradient update.
    return (1 << (95 if test else 80)) + generation*1024+i


def practice_jobs(home, r, pool, workers, nexto):
    g, stage, mode = r["generation"]+1, r["stage"], r["mode"]
    duration = STAGES[stage-1][1]
    rand = Random(seed(g, 999))
    jobs = []
    rivals = match_opponents.rivals(g, stage, workers, nexto, r.get("ladder"), mode)
    # Sometimes swap an opening with the single Nexto field. Use a separate
    # stream so other matchups and their seeds are unaffected by the swap.
    swap = 0
    if stage == 7 and workers >= 6 and 0 in rivals:
        opening = Random(seed(g, 989))
        draw = opening.random()
        if draw < .30:
            swap = opening.randint(1, workers//6)
        elif draw < .50:
            swap = opening.randint(workers//6+1, 2*(workers//6))
    for i in range(workers):
        size = mode
        if mode > 1 and i and i % 7 == 0 and stage < 7:
            size = rand.randrange(1, mode)
        rival = rand.choice(pool) if rand.random() < min(.7, .2+stage*.1) else rand.choice(SCRIPT)
        rival = rivals.get(i, rival)
        field = swap if i == 0 else (0 if i == swap else i)
        start = STARTS[(field+g) % len(STARTS)]
        if stage >= 2 and 1 <= field <= workers//6:
            start = FINISHES[(field+g) % len(FINISHES)]
        elif stage == 7 and workers//6 < field <= 2*(workers//6):
            # Teach creating a chance earlier in the possession. Leave the
            # opponent, field budget and separate finishing windows intact.
            start = match_creation.STARTS[(field+g) % len(match_creation.STARTS)]
        # Include whole regulation clocks, real score changes and kickoff
        # resets. The other workers continue to sample short tactical plays.
        full = stage >= 4 and g % 16 == 0 and i == workers-1
        jobs.append((home, pool[-1], rival, mode if full else size, rand.randrange(2),
                     "kickoff" if full else start, seed(g, i), 300 if full else duration, True))
    return jobs


LAN_WORKERS = 9
_slots = None


def _lan_playing(home):
    """Only a fresh, live LAN watcher can request CPU time, including pack-only games."""
    try:
        status = json.loads((home/"match/play-status.json").read_bytes())
        pid, gen = status["pid"], status["generation"]
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(status["updatedAt"])).total_seconds()
        return (type(status["version"]) is int and status["version"] == 1 and status["phase"] == "playing"
                and type(gen) is int and gen >= 0 and type(pid) is int and 0 < pid < 2**31
                and 0 <= age < 10 and psutil.pid_exists(pid))
    except (OSError, ValueError, TypeError, KeyError, OverflowError, psutil.Error):
        return False


def _pool_capacity(requested, *, capacity_check=None):
    """Check the same startup reserve for each smaller pool. Never shrink a batch."""
    from academy_workers import MemoryPressure, require_capacity
    check = capacity_check or require_capacity
    for n in range(requested, 0, -1):
        try:
            check(n)
            return n
        except MemoryPressure:
            if n == 1:
                raise


def _init_worker(slots):
    global _slots
    _slots = slots


def _simulate(home, *args, independent=False):
    # The first nine fields incur no status I/O. Additional fields wait
    # between games only, never pausing the simulation or its control clock.
    acquired = _slots is not None and _slots.acquire(False)
    try:
        while _slots is not None and not acquired and _lan_playing(home):
            acquired = _slots.acquire(timeout=.5)
        if independent:
            from match_free_play import play as direct
            return direct(home, *args)
        return play(home, *args)
    finally:
        if acquired:
            _slots.release()


def batch(executor, jobs):
    # Only the parent loads Nexto and Torch. Workers map immutable NumPy
    # motors and run bounded RocketSim windows without creating CUDA contexts.
    work = [executor.submit(_simulate, *j) if not match_opponents.is_nexto(j[2]) else None
            for j in jobs]
    result = {}
    for i, future in enumerate(work):
        if future is None:
            result[i] = play(*jobs[i])
    return [f.result() if f is not None else result[i] for i, f in enumerate(work)]


def trial(home, w, opponent, mode, generation, seconds, n, offset, start_index=None):
    start_index = generation if start_index is None else start_index
    return [(home, w, opponent, mode, side, STARTS[(i+start_index) % len(STARTS)],
             seed(generation, offset+i, True), seconds, False)
            for i in range(n) for side in (0, 1)]


def approval_trials(home, w, opponent, r, seconds, offset, counter):
    """Use the same 12 mirrored starts, split equally across modes in Stage 7."""
    g = r["generation"]
    if r["stage"] != len(STAGES):
        return trial(home, w, opponent, r["mode"], g, seconds, 12, offset)
    # Sparse finalists may qualify in the same mode repeatedly. Rotate by
    # completed sets, independent of the mode or generation that qualified.
    # Each start appears twice per set and twice per mode over three sets.
    turn = r.get(counter, 0)
    r[counter] = turn+1
    jobs = []
    for i in range(3):
        jobs.extend(trial(home, w, opponent, i+1, g, seconds, 4, offset+4*i, 2*(turn+i)))
    return jobs


def stage_test(stage, games):
    """Count distinct games, never a single long dribble as many successes."""
    stats = summarize(games)
    n = stats["games"]
    if n < 12 or stats["longDecisions"] > .01*stats["actions"]:
        return False, "Incomplete games or too many slow controls."
    def amount(*keys):
        return sum(any(row["counts"].get(k, 0) > 0 for k in keys) for row in games)
    if stage <= 3:
        keys, label, divisor = (
            (("openTouches",), "Open touches", 2),
            (("shots", "saves"), "Shots or saves", 3),
            (("chains",), "Linked touches", 6),
        )[stage-1]
        count = amount(*keys)
        return count*divisor >= n, f"{label} in {count} of {n} tests, {(n+divisor-1)//divisor} required."
    if stage == 4:
        return (margin(stats) > 0 and stats["wins"]*3 >= n,
                f"{stats['wins']} wins in {n} tests, goal difference {margin(stats)}.")
    if stage in (5, 6):
        plays = amount("teamPlays")
        if stage == 6 and not stats["rotationSamples"]:
            return False, "Missing open-play rotation measurements."
        overlap = 100*stats["doubleCommits"]/max(1, stats["rotationSamples"])
        result = f"Team plays in {plays} of {n} tests, goal difference {margin(stats)}."
        if stage == 6:
            detail = " (over limit)" if 1. < overlap < 1.005 else ""
            result += f" Double commits {overlap:.2f}%{detail}."
        return plays*6 >= n and margin(stats) >= 0 and (stage == 5 or overlap <= 1.), result
    return False, "Continuous competition."


def margin(stats):
    return stats["goalsFor"] - stats["goalsAgainst"]


def clear_win(stats):
    return (stats["games"] >= 24 and stats["wins"] >= stats["losses"]+2 and margin(stats) > 0)


def beats(candidate, challenge, reference):
    return (clear_win(candidate) and challenge is not None and reference is not None
            and challenge["games"] == reference["games"] >= 24
            and margin(challenge) >= margin(reference)
            and challenge["wins"]-challenge["losses"] >= reference["wins"]-reference["losses"])


def progression(r, passed):
    if r["stage"] == len(STAGES):
        r["stageProgress"] = 1.
        return
    r["streak"] = r["streak"]+1 if passed else 0
    if r["streak"] >= 2:
        r.update(stage=r["stage"]+1, stageUpdates=0, streak=0)
        describe(r)
    r["stageProgress"] = 1. if r["stage"] == len(STAGES) else r["streak"]*.5


def record(r, name, games, mode=None):
    stats = summarize(games)
    row = dict(stats, generation=r["generation"], opponent=name, mode=mode or r["mode"])
    r["benchmarks"] = (r["benchmarks"] + [row])[-48:]
    return stats


def mode_results(r, name, jobs, games):
    groups = {}
    for job, game in zip(jobs, games, strict=True):
        groups.setdefault(job[3], []).append(game)
    return {mode: record(r, name, rows, mode) if name else summarize(rows)
            for mode, rows in groups.items()}


def regressions(results, references=None):
    """A one-goal or one-net-win swing is allowed in each small eight-game sample."""
    failed = []
    for mode in (1, 2, 3):
        candidate = results[mode]
        reference = references[mode] if references else None
        goal_delta = margin(candidate) - (margin(reference) if reference else 0)
        win_delta = candidate["wins"]-candidate["losses"]
        if reference:
            win_delta -= reference["wins"]-reference["losses"]
        if candidate["games"] != 8 or (reference and reference["games"] != 8) or min(goal_delta, win_delta) < -1:
            failed.append(f"{mode}v{mode}")
    return ", ".join(failed)


def evaluate(home, executor, r, w, champion, nexto, baseline=False, heartbeat=None):
    from match_learn import retention
    mode, g = r["mode"], r["generation"]
    sec = STAGES[r["stage"]-1][1]
    frozen = trial(home, w, champion, mode, g, sec, 6, 0)
    # Stage 7 advances mode at exactly the same rate as the old script
    # rotation. Advance a given mode's opponent after a full 1v1–3v3 cycle.
    continuous = r["stage"] == len(STAGES)
    cycle = max(0, r["stageUpdates"]-1) // (3*EVERY)
    style = cycle+mode-1 if continuous else r["evaluations"]
    standard = trial(home, w, SCRIPT[style % len(SCRIPT)], mode, g, sec, 6, 16)
    tests = batch(executor, frozen+standard)
    head = record(r, f"Frozen G{r['approvedGeneration']}", tests[:len(frozen)])
    record(r, standard[0][2].title(), tests[len(frozen):])
    confirmation = challenge = reference = None
    weak_confirmation = weak_nexto = ""
    r["retention"] = check = retention(home/"academy", g, r["evaluations"])
    r["evaluations"] += 1
    retained = check["passed"] >= .98*check["checked"]
    met, detail = stage_test(r["stage"], tests)
    even = margin(head) >= 0 and head["wins"] >= head["losses"]
    passed = not baseline and retained and met and even
    # A small screen is useful feedback. Confirm any apparent improvement
    # on fresh starts and compare against the incumbent over the same field.
    screening = (not baseline and retained and nexto and margin(head) > 0
                 and head["wins"] >= head["losses"]+2)
    if screening:
        extra = approval_trials(home, w, champion, r, sec, 64, "confirmationSets")
        results = batch(executor, extra)
        confirmation = summarize(results)
        groups = mode_results(r, f"Confirm G{r['approvedGeneration']}", extra, results)
        if continuous:
            weak_confirmation = regressions(groups)
    finalist = confirmation is not None and clear_win(confirmation) and not weak_confirmation
    if nexto:
        candidate_games, reference_games = [], []
        # Reuse the exact same held-out jobs, replacing only the weights.
        if finalist:
            jobs = approval_trials(home, w, "Nexto", r, 16, 32, "pairedSets")
        else:
            start = 2*(cycle+mode-1) if continuous else g
            jobs = trial(home, w, "Nexto", mode, g, sec, 2, 32, start)
        for i in range(0, len(jobs), 2):
            if heartbeat and i % 6 == 0:
                heartbeat()
            pair = jobs[i:i+2]
            candidate_games.extend(batch(executor, pair))
            if finalist:
                reference_games.extend(batch(executor, [(home, champion, *job[2:]) for job in pair]))
        candidates = mode_results(r, "Nexto", jobs, candidate_games)
        if reference_games:
            challenge = summarize(candidate_games)
            reference = summarize(reference_games)
            references = mode_results(r, None, jobs, reference_games)
            if continuous:
                weak_nexto = regressions(candidates, references)
            refs = {size: dict(stats, generation=r["approvedGeneration"], testedAt=g, mode=size)
                    for size, stats in references.items()}
            r["pairedReferences"] = list(refs.values())
            r["pairedReference"] = refs[mode]
    promoted = finalist and not weak_nexto and beats(confirmation, challenge, reference)
    status = "Baseline recorded" if baseline else ("Stage check passed" if passed else "Continuing practice")
    if not baseline and not even:
        status += ". Behind frozen Norm"
    if not retained:
        status += ". Academy recheck below 98%"
    if not nexto:
        status += ". Nexto unavailable, approval on hold"
    if weak_confirmation:
        status += f". Confirmation slipped in {weak_confirmation}"
    elif screening and not finalist:
        status += ". Confirmation missed"
    if weak_nexto:
        status += f". Matched Nexto slipped in {weak_nexto}"
    elif finalist and not promoted:
        status += ". Behind on matched Nexto tests"
    if promoted:
        r["approvedGeneration"] = g
        status += ". New approved model"
    r["lastEvaluation"] = (f"G{g} stage {r['stage']}. {status}. {detail} "
                           f"Against frozen Norm, {head['wins']} W, {head['draws']} D, {head['losses']} L.")
    progression(r, passed)
    return promoted


class Training:
    def __init__(self, home, workers, cpu=False):
        self.home = home
        self.folder = home/"match"
        self.path = self.folder/"training.pt"
        self.workers = self.pool_limit = workers
        self.cpu = cpu
        self.report = initial()
        self.lessons = self.independent = self.competition = None

    def stopped(self):
        return ((self.folder/"paused").exists() or not (self.folder/"enabled").is_file()
                or not (self.home/"academy"/"enabled").is_file())

    def publish(self, phase, **extra):
        limit = min(self.pool_limit, LAN_WORKERS) if _lan_playing(self.home) else self.pool_limit
        save_snapshot(self.folder/"status.json", dict(self.report, pid=os.getpid(), phase=phase,
                      workers=self.workers, memoryWorkerLimit=self.pool_limit, simulationWorkerLimit=limit,
                      updatedAt=datetime.now(timezone.utc).isoformat(), **extra))

    def open(self):
        import torch
        from academy_workers import require_capacity
        from match_learn import network, frozen, restore
        from match_replays import ReplayLessons
        from match_coach import Coaching
        from match_skills import Skills
        from neural_sparring import available
        torch.set_num_threads(1)
        torch.manual_seed(1729)
        # Recheck the full pool after restoring the model and optimizer.
        require_capacity(1)
        academy = Skills.validate(self.home/"academy", export=self.folder/"skills")
        use_gpu = not self.cpu and torch.cuda.is_available()
        self.model = network().to("cuda" if use_gpu else "cpu")
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=.00045)
        self.origin = self.champion = frozen(self.model)
        self.recent, self.league = [], []
        self.pre_execution = self.pre_rotation = self.pre_attack = None
        self.pre_coach = self.coach_motor = coach_state = self.pre_motion = None
        self.pre_touch = None
        state = data = None
        if self.path.is_file():
            data = torch.load(self.path, map_location="cpu", weights_only=True)
            if data["format"] not in (1, 2, 3, 4, 5, 6, 7, FORMAT) or data["report"]["academy"] != academy:
                raise ValueError("Match checkpoint and Academy do not match")
            restore(self.model, self.opt, data)
            if data["format"] == 1:
                # Reconstruct the original six-parameter G0 for verification
                # of the earliest checkpoints which predate a stored origin.
                self.origin = {k:v for k,v in self.origin.items() if k.split(".")[0].isdecimal()}
            self.champion, self.league = data["champion"], data["league"]
            self.report, self.recent, state = data["report"], data["recent"], data["replays"]
            if "origin" in data:
                self.origin = data["origin"]
            elif self.report["approvedGeneration"]:
                # Pre-confirmation promotions remain available for sparring.
                # Require the exact original tensors before reestablishing G0.
                if not self.league or any(not torch.equal(t, self.league[0][k])
                                          for k, t in self.origin.items()):
                    raise ValueError("Cannot verify the original frozen model")
                self.league = self.league[1:]+[self.champion]
                self.champion = self.origin
                self.report.update(approvedGeneration=0, streak=0, stageProgress=0.,
                                   lastEvaluation="Restored G0 for expanded confirmation tests.")
            self.pre_execution = data.get("pre_execution")
            if data["format"] < 3:
                self.pre_execution = data["model"]
                self.report["executionBaseline"] = self.report["generation"]
            self.pre_rotation = data.get("pre_rotation")
            if data["format"] < 4:
                # Never mix a proximity-only result with physical challenges.
                self.pre_rotation = data["model"]
                self.recent = []
                self.report.pop("training", None)
                self.report.update(rotationBaseline=self.report["generation"])
                if self.report["stage"] == 6:
                    self.report.update(streak=0, stageProgress=0.,
                                       lastEvaluation="Awaiting the first team challenge check.")
            self.pre_attack = data.get("pre_attack")
            if data["format"] < 5:
                self.pre_attack = data["model"]
                self.recent = []
                self.report.pop("training", None)
                self.report["attackBaseline"] = self.report["generation"]
            self.pre_coach = data.get("pre_coach")
            if data["format"] < 6:
                self.pre_coach = data["model"]
                self.recent = []
                self.report.pop("training", None)
            else:
                coach_state = data["coaching"]
            self.pre_motion = data.get("pre_motion")
            if data["format"] < 7:
                self.pre_motion = data["model"]
                self.report["motionBaseline"] = self.report["generation"]
                self.recent.clear()
                self.report.pop("training", None)
            self.pre_touch = data.get("pre_touch")
            if data["format"] < FORMAT:
                self.pre_touch = data["model"]
                self.report["touchBaseline"] = self.report["generation"]
                self.recent.clear()
                self.report.pop("training", None)
        # The policy architecture is unchanged. Preserve the last pre-update
        # model and separate windows using the previous kickoff measurement.
        self.pre_pressure = data.get("pre_pressure") if data is not None else None
        if "pressureBaseline" not in self.report:
            if data is not None:
                self.pre_pressure = data["model"]
            self.report["pressureBaseline"] = self.report["generation"]
            self.recent.clear()
            self.report.pop("training", None)
        # Keep all weights and learning history. Start the short rolling
        # sample anew so stale eligibility rules cannot skew its results.
        for baseline in ("skillWindowBaseline", "saveBaseline", "creationBaseline"):
            if baseline not in self.report:
                self.report[baseline] = self.report["generation"]
                self.recent.clear()
                self.report.pop("training", None)
        self.report.setdefault("pressurePractice", match_rehearsal.pressure_stats())
        self.pressure_scenes = {mode: deque(maxlen=8) for mode in (1, 2, 3)}
        self.report.setdefault("touchBaseline", 0)
        self.report.setdefault("motionBaseline", 0)
        self.report.setdefault("rehearsal", match_rehearsal.empty())
        self.situations = {mode: deque(maxlen=12) for mode in (1, 2, 3)}
        self.report.setdefault("attackBaseline", 0)
        self.nexto = available(self.home/"sparring"/"nexto")
        self.coach = Coaching(self.report["generation"], coach_state)
        self.report["demonstrations"] = self.coach.metrics()
        if self.nexto:
            self.coach_motor = Skills(self.home/"academy", export=self.folder/"skills")
        self.lessons = ReplayLessons(self.home, state)
        self.report.update(academy=academy, workers=self.workers, nexto=self.nexto,
                           device=torch.cuda.get_device_name(0) if use_gpu else "CPU",
                           replays=self.lessons.metrics())
        if self.report["stage"] == len(STAGES):
            from match_independent import Independent
            self.independent = Independent(self.report, self.model, data and data.get("independent"))

    def save(self):
        from academy_train import save
        from match_learn import export, frozen
        from match_live import publish
        snapshot = frozen(self.model)
        save(self.path, dict(format=FORMAT, model=snapshot, optimizer=self.opt.state_dict(),
                             report=self.report, recent=self.recent, replays=self.lessons.state,
                             champion=self.champion, league=self.league, origin=self.origin,
                             pre_execution=self.pre_execution, pre_rotation=self.pre_rotation,
                             pre_attack=self.pre_attack, pre_coach=self.pre_coach,
                             pre_motion=self.pre_motion, pre_touch=self.pre_touch, pre_pressure=self.pre_pressure,
                             coaching=self.coach.state(),
                             independent=self.independent.state() if self.independent else None))
        try:
            publish(self.folder, self.report, export(snapshot))
            if self.independent:
                from match_controls import publish_controls
                publish_controls(self.folder, self.report, self.independent.reference,
                                 self.independent.published())
        except OSError as error:
            # Optional local play must not take down the match training loop.
            print(f"Could not refresh the LAN player. Retrying after the next checkpoint. {error}", flush=True)

    def check(self, executor, baseline=False):
        from match_learn import export, frozen
        r = self.report
        self.publish("evaluating")
        w = export(frozen(self.model))
        if evaluate(self.home, executor, r, w, export(self.champion), self.nexto, baseline,
                    heartbeat=lambda: self.publish("evaluating")):
            self.league = (self.league+[self.champion])[-4:]
            self.champion = frozen(self.model)
        print(r["lastEvaluation"], flush=True)
        self.save()

    def step(self, executor):
        from match_learn import export, frozen, update
        r = self.report
        describe(r)
        players = [export(s) for s in self.league+[self.champion, frozen(self.model)]]
        jobs = practice_jobs(self.home, r, players, self.workers, self.nexto)
        extra = match_rehearsal.attempts(self.home, players, r["mode"], r["generation"]+1,
                                         self.situations[r["mode"]], min(3, self.workers))
        # Keep the same scheduled opponents, difficulty and approval games.
        # Add at most eight seconds of full-speed play to a native field.
        full_speed = any(job[2] == "Nexto" for job in jobs)
        pair = []
        if full_speed and r["stage"] == len(STAGES):
            pair = match_rehearsal.pressure_pair(self.home, players[-1], r["mode"], r["generation"]+1,
                                                 self.pressure_scenes[r["mode"]])
        scheduled = jobs+extra+pair
        pending = None
        examples = self.lessons.batch(r["generation"]+1)
        if executor is not None and r["stage"] == len(STAGES):
            if self.independent is None:
                from match_independent import Independent
                self.independent = Independent(r, self.model)

            def submit(*args):
                if getattr(args[4], "rival", None) == "Nexto":
                    from match_free_play import play as direct
                    ready = Future()
                    ready.set_result(direct(self.home, *args))
                    return ready
                return executor.submit(_simulate, self.home, *args, independent=True)
            if self.competition is not None:
                def heartbeat():
                    self.publish("learning")
                heartbeat()
                self.competition.start(self.home, players[-1], r["generation"]+1, self.nexto, heartbeat, examples=examples)
            else:
                # Collect the one-time bootstrap before full games are possible.
                pending = self.independent.practice(submit, r["generation"]+1, home=self.home,
                                                    standard=players[-1], examples=examples, nexto=self.nexto)
                autonomous = self.independent.autonomy.practice(submit, self.independent.reference,
                                                                 players[-1], r["generation"]+1, self.nexto)
        played = batch(executor, scheduled)
        pressure_paths = [p for job, game in zip(scheduled, played, strict=True)
                          if match_opponents.is_nexto(job[2]) for p in game["trajectories"]]
        paths = [p for game in played for p in game.pop("trajectories")]
        contacts = [row for game in played for row in game.pop("contactRows", ())]
        games = played[:len(jobs)]
        split = len(jobs)+len(extra)
        match_rehearsal.record(r["rehearsal"], played[len(jobs):split])
        match_rehearsal.record_pair(r["pressurePractice"], played[split:])
        for job, game in zip(jobs, games, strict=True):
            if job[2] == "Nexto" and job[8]:
                self.coach.collect(game.pop("demonstrations"), self.coach_motor)
                scenes = game.pop("situations")
                self.situations[job[3]].extend(scenes)
                if scenes and r["stage"] == len(STAGES):
                    # Vary the play selected even when every game starts the same way.
                    duel = match_rehearsal.select_duel(scenes, Random(job[6]))
                    self.pressure_scenes[job[3]].append(duel)
        sample = self.coach.sample(r["generation"]+1)
        if self.competition is not None:
            pending, autonomous = self.competition.finish(submit, heartbeat)
        discoveries = self.independent.learn(pending, autonomous) if pending else []
        learned_controls = bool(pending)
        if learned_controls:
            # Drop worker payloads before the Standard update and evaluations.
            del pending, autonomous
        learned = update(self.model, self.opt, paths, examples, demonstrations=sample, contacts=contacts,
                         discoveries=discoveries,
                         pressure_paths=pressure_paths, full_speed=full_speed)
        r["totals"]["contactExamples"] = r["totals"].get("contactExamples", 0)+len(contacts)
        r["demonstrations"] = self.coach.metrics()
        if learned["replayUsed"] != len(examples):
            raise ValueError("Inconsistent replay lesson count")
        stats = summarize(games)
        r["ladder"] = match_opponents.update(r.get("ladder"), jobs, games)
        # Keep the rolling sample within one stage, mode and scoring system.
        # Preserve the model, cumulative totals, stage progress and history.
        if (not r["stageUpdates"] or r["stage"] == 7 and r["stageUpdates"] % EVERY == 0
                or self.recent and "fieldDecisions" not in self.recent[0]["counts"]):
            self.recent.clear()
        self.recent = (self.recent+games)[-20*self.workers:]
        r["generation"] += 1
        r["stageUpdates"] += 1
        for key in ("games", "decisions"):
            r["totals"][key] += stats[key]
        r["totals"]["fullGames"] = r["totals"].get("fullGames", 0)+sum(j[7] == 300 for j in jobs)
        r.update(training=summarize(self.recent), replays=self.lessons.metrics(), optimizer=learned)
        sample = {k: stats[k] for k in ("reward", "goalsFor", "goalsAgainst", "games")}
        sample.update({k: r[k] for k in ("generation", "stage", "mode")})
        r["history"] = (r["history"] + [sample])[-100:]
        if learned_controls:
            self.independent.report["exchange"]["returnedTactics"] += learned["discoverySamples"]
            initial_moves = self.independent.report["autonomous"].get("retention", {}).get("assessedAt") == 0
            if (initial_moves or self.independent.learner.steps % EVERY == 0 or
                    (self.nexto and "kickoffs" not in self.independent.report) or
                    self.independent.autonomy.report["updates"] == 1 or
                    "buttons" not in (self.independent.report.get("benchmark") or {})):
                self.independent.compare(submit, r["generation"])
                if self.nexto and not self.stopped():
                    self.independent.compare_nexto(self.home, r["generation"])
                    if not self.stopped():
                        self.independent.compare_kickoffs(self.home, r["generation"])
                if not self.stopped():
                    self.independent.select_driver(submit, r["generation"])
                    if self.competition is not None:
                        self.independent.challenge(r["generation"], self.nexto)
            if self.competition is not None and not self.stopped():
                self.independent.promotion.advance(self.home, self.independent.reference,
                                                   r["generation"], self.nexto)
        self.save()
        self.publish("learning")

    def run(self, watch):
        if self.stopped():
            raise RuntimeError("Enable match training and resume it from the Study dashboard.")
        self.publish("starting")
        try:
            self.open()
            from academy_workers import require_capacity
            context = multiprocessing.get_context("spawn")
            while not self.stopped():
                self.pool_limit = _pool_capacity(self.workers)
                slots = context.BoundedSemaphore(LAN_WORKERS) if self.pool_limit > LAN_WORKERS else None
                with ExitStack() as stack:
                    count = self.pool_limit
                    if self.independent is not None and self.independent.autonomy.learner is not None:
                        from match_competition import Competition
                        from match_stream_pool import StreamPool
                        self.independent.autonomy.enable_moves(self.home, self.independent.reference)
                        self.independent.install_incumbent(self.report["generation"])
                        lanes = stack.enter_context(StreamPool(count, context, slots))
                        count -= lanes.reserved
                        self.competition = Competition(self.independent, lanes, self.report["generation"])
                        stack.callback(self.competition.clear)
                    executor = stack.enter_context(ProcessPoolExecutor(
                        count, mp_context=context, initializer=_init_worker, initargs=(slots,)))
                    while not self.stopped():
                        require_capacity()
                        r = self.report
                        # Evaluations can be resumed after a stop at a complete update.
                        if r["evaluations"] <= r["generation"] // EVERY:
                            self.check(executor, baseline=r["generation"] == 0)
                        if self.stopped():
                            break
                        self.step(executor)
                        if not watch:
                            break
                        # Reserve persistent lanes immediately after bootstrap.
                        # Resizing an active pool would discard regulation matches.
                        if self.competition is not None:
                            continue
                        if self.independent is not None and self.independent.autonomy.learner is not None:
                            break
                        if self.pool_limit < self.workers and not _lan_playing(self.home):
                            if _pool_capacity(self.workers) == self.workers:
                                break
                if not watch:
                    break
            self.publish("paused")
        except Exception as exc:
            (self.folder/"paused").touch()
            self.publish("error", error=type(exc).__name__)
            raise
        finally:
            if self.lessons is not None:
                self.lessons.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12, choices=range(1, 13))
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    options = parser.parse_args()
    with exclusive("match-learning"), exclusive("match"):
        Training(HOME, options.workers, options.cpu).run(options.watch)


if __name__ == "__main__":
    main()
