"""Train in short simulated plays and compare on a fresh set of starts."""
import json
import os
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from time import monotonic_ns, time_ns
from uuid import uuid4

from controller import Controller
from driver import Driver
from policy import HOME, Model, Policy, TRAINING, PROMOTED, save_snapshot
from replay_prior import ReplayBook
from scenes import load_scenes
from simulation import Simulation
from skills import fit
from workers import Workers, pool

DRILLS = ("attack", "defend", "midfield", "kickoff")
SIZES = (1, 2, 3)
CHECKS = 128
# 96 balances every drill, car slot, team and opponent type for each mode.
# Change the benchmark version when the reference setup or scoring changes.
BENCHMARK = 1
REFERENCE_PLAYS = 96
REFERENCE_SEEDS = {1: 259237639713, 2: 146638279277, 3: 779025615439}
BATCH = HOME / "batch.json"


class StopTraining(Exception):
    """Cooperative stop between complete drills. Never promote a partial trial."""


class ReplayPractice:
    """Freeze one generation of starts. Only count plays that actually finish."""

    def __init__(self, scenes, stop=None):
        self.scenes = scenes
        self.stop = stop
        self.stats = {"replayScenes": sum(map(len, scenes.values())), "replayDrills": 0, "proDrills": 0}

    def pairs(self, size, seed):
        # Give professional starts twice the weight without letting one
        # rare recording crowd out the rest of a mode's situations.
        rng = Random(seed)
        deck = self.scenes[size].copy()
        deck += [s for s in deck if s["source"] == "pro"]
        while deck:
            rng.shuffle(deck)
            for scene in deck:
                yield scene
                yield scene

    def record(self, scene):
        self.stats["replayDrills"] += 1
        self.stats["proDrills"] += int(scene["source"] == "pro")


def run_drills(model: Model, opponent: Model, episodes: int, seed: int, *, train: bool, book=None,
               size=1, progress=None, experience=None, outcomes=None, replay=None) -> Counter:
    sim = Simulation(seed, size) if experience is None else None
    if experience is None:
        policy = Policy(model, explore=0.17 if train else 0, seed=seed)
    else:
        if train:
            raise ValueError("A reference run cannot train on live experience.")
        # Reproduce the live driver's blend with one frozen match snapshot.
        # Read-only drivers look up timing on policy.model.
        timing = model.tuning.get(str(size), {}) | fit(experience.skills)
        policy = Policy(replace(experience, tuning={str(size): timing}), prior=model, explore=0, seed=seed)
    player = Driver(policy, learning=train, book=book)
    others = [Driver(Policy(opponent, explore=0), learning=False) for _ in range(2 * size)]
    chase = Controller()
    results = Counter()
    mixed = train and replay is not None and bool(replay.scenes[size])
    if mixed:
        pairs = replay.pairs(size, seed)
    for i in range(episodes):
        # Face both a constant challenger and a frozen copy of the last
        # accepted policy. Attack and defend alternate between both sides.
        # Keep each four-drill rotation intact. Between rotations, play
        # two recorded starts twice each, with the same car under control
        # but a different opponent response and fresh exploratory choices.
        turn, index = divmod(i, len(DRILLS))
        scene = next(pairs) if mixed and turn % 2 else None
        if mixed:
            turn //= 2
        drill = DRILLS[index]
        # Rotate through the lead, wing and deep slots on both teams. Only the
        # learner changes. The other cars use the same frozen policy in both tests.
        slot = turn % len(others)
        team = slot % 2
        challenge = index % 2 if scene else (turn // len(others)) % 2
        chaser = slot ^ 1 if challenge else None
        if experience is not None:
            # A fresh arena isolates each test from earlier contacts, scores,
            # boost availability and differences in how long the last play ran.
            sim = Simulation(seed + i, size, reference=True)
        if scene:
            sim.reset_scene(scene)
        else:
            sim.reset(drill)
        drivers = others.copy()
        drivers[slot] = player
        for driver in drivers:
            driver.reset()
        chase.reset()
        touched = False
        for _ in range(60 * 10):
            controls = [chase.drive(sim.frame(j), "challenge") if j == chaser else driver.step(sim.frame(j))
                        for j, driver in enumerate(drivers)]
            goal = sim.step(*controls)
            touched |= sim.frame(slot).touched
            if goal:
                break
        scores = sim.frame(slot).scores
        if outcomes is not None:
            outcomes.append(scores[team] - scores[1 - team])
        player.finish(scores)
        results["scored"] += scores[team]
        results["conceded"] += scores[1 - team]
        results["with_touch"] += int(touched)
        results["drills"] += 1
        if train:
            model.counts["drills"] += 1
            if scene:
                replay.record(scene)
        if progress and ((i + 1) % 10 == 0 or i + 1 == episodes):
            progress(i + 1)
    return results


def summary(result: Counter) -> str:
    return (f'{result["scored"]} scored, {result["conceded"]} conceded, '
            f'touched the ball in {result["with_touch"]}/{result["drills"]} plays.')


def improved(candidate: Counter, incumbent: Counter) -> bool:
    # A touch count alone can never win promotion.
    return (candidate["drills"] == incumbent["drills"] >= 96 and
            candidate["scored"] - candidate["conceded"] >
            incumbent["scored"] - incumbent["conceded"])


def split(model: Model) -> dict[int, Model]:
    counts = model.simulation_modes()
    # All training slots contribute to one pool of physical measurements.
    # Return estimates and approved controls stay separate for each mode.
    return {s: Model({k: v for k, v in model.values.items() if k.startswith(f"{s}/")},
                     counts.get(str(s), Counter()).copy(), skills=model.skills,
                     tuning={str(s): model.tuning[str(s)]} if str(s) in model.tuning else {}) for s in SIZES}


def combine(parts: dict[int, Model], revision="legacy") -> Model:
    values = {k: v for model in parts.values() for k, v in model.values.items()}
    modes = {str(s): model.counts.copy() for s, model in parts.items() if model.counts}
    result = Model(values, sum(modes.values(), Counter()), modes, revision)
    if revision == "legacy":
        result.skills = next(iter(parts.values())).skills
    result.tuning = {str(s): model.tuning[str(s)] for s, model in parts.items() if str(s) in model.tuning}
    result.simulation_modes()
    return result


@dataclass
class Trial:
    size: int
    model: Model
    opponent: Model
    count: int
    seed: int
    book: ReplayBook
    replay: ReplayPractice | None = None
    experience: Model | None = None
    stop: Path | None = None


def play_trial(job, publish):
    """Keep one complete sequence of decisions and physics in one process."""
    training = job.replay is not None
    options = {}
    outcomes = []
    if training:
        options["replay"] = job.replay
    if job.experience is not None:
        options.update(experience=job.experience, outcomes=outcomes)
    done = 0

    def snapshot():
        return (job.model, job.replay.stats) if training else None

    def progress(n):
        nonlocal done
        done = n
        if (job.stop and job.stop.exists()) or (n < job.count and publish(n, snapshot())):
            raise StopTraining

    try:
        if job.stop and job.stop.exists():
            raise StopTraining
        result = run_drills(job.model, job.opponent, job.count, job.seed, train=training,
                            size=job.size, book=job.book, progress=progress, **options)
    except StopTraining:
        return done, snapshot(), None
    if result["drills"] != job.count:
        raise ValueError("Incomplete simulation trial")
    return job.count, snapshot(), (result, outcomes)


class Phase:
    """Track cumulative per-trial progress. Only the coordinator writes to disk."""

    def __init__(self, name, totals, replay, workers, checkpoint=None):
        self.name, self.totals = name, totals
        self.replay, self.workers = replay, workers
        self.stop = replay.stop if replay else None
        self.checkpoint = checkpoint
        self.completed = Counter()
        self.latest = Counter()
        self.report(next(iter(totals)))

    def report(self, size):
        active = [s for s, n in self.totals.items() if self.completed[s] < n]
        save_snapshot(BATCH, {"version": 1, "pid": os.getpid(), "phase": self.name, "size": size,
                              "completed": sum(self.completed.values()), "total": sum(self.totals.values()),
                              "workers": min(self.workers.limit, len(self.totals) * (1 if self.checkpoint else 2)),
                              "activeSizes": active, **(self.replay.stats if self.replay else {})})

    def progress(self, key, done, snapshot):
        size = key[0]
        if done <= self.latest[key]:
            return
        self.completed[size] += done - self.latest[key]
        self.latest[key] = done
        if self.checkpoint:
            self.checkpoint(size, *snapshot)
        self.report(size)

    def run(self, jobs):
        if self.stop and self.stop.exists():
            raise StopTraining
        for job in jobs.values():
            job.stop = self.stop
        results = self.workers.run(jobs, play_trial, self.progress)
        if any(result is None for result in results.values()) or (self.stop and self.stop.exists()):
            raise StopTraining
        return results


def benchmark(previous, candidates, experience, book, results, *, replay=None, workers=None, started=None):
    """Measure a complete generation separately from its promotion trials."""
    path = HOME / "generations.json"
    rows = []
    if path.is_file():
        history = json.loads(path.read_bytes())
        if (not isinstance(history, dict) or history.get("version") != 1
                or history.get("benchmark") != BENCHMARK or not isinstance(history.get("rows"), list)):
            raise ValueError("Invalid generation history")
        rows = history["rows"]
    generation = rows[-1]["generation"] + 1 if rows else 1
    modes = {}
    phase = Phase("benchmarking", {s: REFERENCE_PLAYS * 2 for s in SIZES}, replay, workers or Workers(1))
    # Both face the same untrained reference cars. The independent fixed
    # starts never affect training or the promotion decision.
    trials = phase.run({
        (s, role): Trial(s, models[s], Model(), REFERENCE_PLAYS, REFERENCE_SEEDS[s], book, experience=experience)
        for s in SIZES for role, models in (("current", previous), ("next", candidates))
    })
    for size in SIZES:
        decision = results[str(size)]
        row = {"accepted": decision["accepted"], "timing": decision.get("skills", {}).get("accepted", False)}
        outcomes = {}
        for role in ("current", "next"):
            outcome, outcomes[role] = trials[size, role]
            if (len(outcomes[role]) != REFERENCE_PLAYS
                    or outcomes[role].count(1) != outcome["scored"]
                    or outcomes[role].count(-1) != outcome["conceded"]):
                raise ValueError("Incomplete generation measurement")
            row[role] = {key: outcome[key] for key in ("drills", "scored", "conceded", "with_touch")}
        row["better"] = sum(b > a for a, b in zip(outcomes["current"], outcomes["next"]))
        row["worse"] = sum(b < a for a, b in zip(outcomes["current"], outcomes["next"]))
        modes[str(size)] = row
    entry = {"generation": generation, "at": time_ns() // 1_000_000, "by_mode": modes}
    if started is not None:
        entry["elapsedMs"] = (monotonic_ns() - started) // 1_000_000
        print(f"Training and tests took {entry['elapsedMs'] / 1000:.1f} seconds.", flush=True)
    rows.append(entry)
    save_snapshot(path, {"version": 1, "benchmark": BENCHMARK, "rows": rows[-1000:]})
    print(f"Generation {generation} measured over {sum(phase.totals.values())} fixed reference drills.", flush=True)


def train(episodes: int, seed: int, *, stop=None, workers=1, background=False):
    try:
        with pool(workers, background) as group:
            train_batch(episodes, seed, stop=stop, workers=group)
    except StopTraining:
        print("Training stopped at a checkpoint.", flush=True)
    finally:
        BATCH.unlink(missing_ok=True)


def pooled_skills(base, additions):
    # Skill rows hold counts, signed sums and squared errors. Keep every
    # existing observation exactly once, then add each mode's latest delta.
    pooled = {key: row.copy() for key, row in base.items()}
    for skills in additions:
        for key, row in skills.items():
            total = pooled.setdefault(key, [0] * 6)
            for i, value in enumerate(row):
                total[i] += value
    return pooled


def train_batch(episodes: int, seed: int, *, stop=None, workers=None):
    started = monotonic_ns()
    workers = workers or Workers(1)
    incumbent = Model.load(PROMOTED)
    model = Model.load(TRAINING) if TRAINING.exists() else incumbent
    candidates, previous = split(model), split(incumbent)
    for size in SIZES:
        candidates[size].tuning = previous[size].tuning.copy()
    book = ReplayBook()
    if book.data:
        print(f"Using {book.data['library']:,} library and {book.data['local']} study matches.")
    print(f"Training seed {seed}. Starting from {model.counts['updates']} updates. "
          f"Up to {workers.limit} workers.", flush=True)
    replay = ReplayPractice(load_scenes(HOME / "replay-scenes.json"), stop)
    rng = Random(seed)
    sizes = SIZES[:episodes]
    counts = {s: (episodes + len(SIZES) - s) // len(SIZES) for s in sizes}
    additions, usage = {}, {}

    def checkpoint(size, updated, stats):
        additions[size] = updated.skills
        usage[size] = stats
        for key in ("replayDrills", "proDrills"):
            replay.stats[key] = sum(row[key] for row in usage.values())
        candidates[size] = replace(updated)
        shared = pooled_skills(model.skills, additions.values())
        for part in candidates.values():
            part.skills = shared
        combine(candidates).save(TRAINING)

    # Assign seeds before dispatch. Preserve the order of updates within
    # each mode and use only the last approved timing during training.
    phase = Phase("training", counts, replay, workers, checkpoint)
    try:
        trained = phase.run({
            (s, "training"): Trial(s, replace(candidates[s], skills={}), previous[s], counts[s],
                                    rng.getrandbits(63), book, replay=ReplayPractice({s: replay.scenes[s]}))
            for s in sizes
        })
    finally:
        combine(candidates).save(TRAINING)
    for size in sizes:
        print(f"{size}v{size} practice complete. {summary(trained[size, 'training'][0])}", flush=True)
    print(f"Replay starts: {replay.stats['replayDrills']}/{episodes} drills, "
          f"{replay.stats['proDrills']} from pro matches.", flush=True)

    # Freeze pooled corrections for all comparisons. Never feed evaluation
    # observations back into training or add live samples twice on resume.
    tuning = fit(candidates[1].skills)
    try:
        experience = Model.load(HOME / "matches.json")
        tuning.update(fit(experience.skills))
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        experience = None
    results = {}
    selected = previous.copy()
    changes = {s for s in sizes if previous[s].values and tuning and
               previous[s].tuning.get(str(s)) != tuning}
    phase = Phase("evaluating", {s: CHECKS * (2 + (s in changes)) for s in sizes}, replay, workers)
    seeds = {s: rng.getrandbits(63) for s in sizes}

    def check(s, policy):
        return Trial(s, policy, previous[s], CHECKS, seeds[s], book)

    # First compare timing only. Candidate tactics must use the winner
    # from the same mode and face the same opponent at the same starts.
    adjusted = {s: replace(previous[s], tuning={str(s): tuning}) for s in changes}
    baselines = {(s, "before"): check(s, previous[s]) for s in sizes}
    baselines.update({(s, "timing"): check(s, adjusted[s]) for s in changes})
    measured = phase.run(baselines)
    for size in sizes:
        before = measured[size, "before"][0]
        test = {}
        if size in changes:
            timing = measured[size, "timing"][0]
            passed = improved(timing, before)
            test["skills"] = {"accepted": passed, "before": before, "after": timing}
            print(f"{size}v{size} timing. {summary(timing)} {'Accepted.' if passed else 'Kept current timing.'}",
                  flush=True)
            if passed:
                selected[size], before = adjusted[size], timing
        if previous[size].values:
            candidates[size].tuning = selected[size].tuning
        elif tuning:
            candidates[size].tuning = {str(size): tuning}
        results[str(size)] = {**test, "before": before}
    challengers = phase.run({(s, "after"): check(s, candidates[s]) for s in sizes})
    for size in sizes:
        before = results[str(size)]["before"]
        after = challengers[size, "after"][0]
        accepted = improved(after, before)
        results[str(size)].update(accepted=accepted, after=after)
        print(f"{size}v{size} current. {summary(before)}")
        print(f"{size}v{size} candidate. {summary(after)} {'Accepted.' if accepted else 'Kept current tactics.'}",
              flush=True)
        if accepted:
            selected[size] = candidates[size]
    if experience is not None and sizes == SIZES:
        try:
            benchmark(previous, candidates, experience, book, results, replay=replay, workers=workers, started=started)
        except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as error:
            print(f"Could not record this generation ({type(error).__name__}). Kept previous history.", flush=True)
    if any(selected[s] is not previous[s] for s in sizes):
        combine(selected, uuid4().hex).save(PROMOTED)
        print("Published improved tactics for the live driver's next check.")
    save_snapshot(HOME / "evaluation.json", {"version": 1, "by_mode": results})
