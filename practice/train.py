"""Train in short simulated plays and compare on a fresh set of starts."""
import json
import os
from collections import Counter
from dataclasses import replace
from random import Random
from time import time_ns
from uuid import uuid4

from controller import Controller
from driver import Driver
from policy import HOME, Model, Policy, TRAINING, PROMOTED, save_snapshot
from replay_prior import ReplayBook
from scenes import load_scenes
from simulation import Simulation
from skills import fit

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


def report(phase, size, completed, total, replay=None):
    if replay and replay.stop and replay.stop.exists():
        raise StopTraining
    save_snapshot(BATCH, {"version": 1, "pid": os.getpid(), "phase": phase, "size": size,
                          "completed": completed, "total": total, **(replay.stats if replay else {})})


def benchmark(previous, candidates, experience, book, results, *, replay=None):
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
    completed, total = 0, REFERENCE_PLAYS * 2 * len(SIZES)
    for size in SIZES:
        decision = results[str(size)]
        row = {"accepted": decision["accepted"], "timing": decision.get("skills", {}).get("accepted", False)}
        outcomes = {"current": [], "next": []}
        for role, model in (("current", previous[size]), ("next", candidates[size])):
            def progress(done):
                report("benchmarking", size, completed + done, total, replay)
            progress(0)
            # Both face the same untrained reference cars. The independent
            # fixed starts never affect training or the promotion decision.
            outcome = run_drills(model, Model(), REFERENCE_PLAYS, REFERENCE_SEEDS[size],
                                 train=False, book=book, size=size, progress=progress, experience=experience,
                                 outcomes=outcomes[role])
            if (outcome["drills"] != REFERENCE_PLAYS or len(outcomes[role]) != REFERENCE_PLAYS
                    or outcomes[role].count(1) != outcome["scored"]
                    or outcomes[role].count(-1) != outcome["conceded"]):
                raise ValueError("Incomplete generation measurement")
            row[role] = {key: outcome[key] for key in ("drills", "scored", "conceded", "with_touch")}
            completed += REFERENCE_PLAYS
        row["better"] = sum(b > a for a, b in zip(outcomes["current"], outcomes["next"]))
        row["worse"] = sum(b < a for a, b in zip(outcomes["current"], outcomes["next"]))
        modes[str(size)] = row
    rows.append({"generation": generation, "at": time_ns() // 1_000_000, "by_mode": modes})
    save_snapshot(path, {"version": 1, "benchmark": BENCHMARK, "rows": rows[-1000:]})
    print(f"Generation {generation} measured over {completed} fixed reference drills.", flush=True)


def train(episodes: int, seed: int, *, stop=None):
    try:
        train_batch(episodes, seed, stop=stop)
    except StopTraining:
        print("Training stopped at a checkpoint.", flush=True)
    finally:
        BATCH.unlink(missing_ok=True)


def train_batch(episodes: int, seed: int, *, stop=None):
    incumbent = Model.load(PROMOTED)
    model = Model.load(TRAINING) if TRAINING.exists() else incumbent
    candidates, previous = split(model), split(incumbent)
    for size in SIZES:
        candidates[size].tuning = previous[size].tuning.copy()
    book = ReplayBook()
    if book.data:
        print(f"Using {book.data['library']:,} library and {book.data['local']} study matches.")
    print(f"Training seed {seed}. Starting from {model.counts['updates']} updates.", flush=True)
    replay = ReplayPractice(load_scenes(HOME / "replay-scenes.json"), stop)
    rng = Random(seed)
    sizes = SIZES[:episodes]
    completed = 0
    try:
        for size in sizes:
            count = (episodes + len(SIZES) - size) // len(SIZES)

            def checkpoint(done):
                combine(candidates).save(TRAINING)
                report("training", size, completed + done, episodes, replay)

            report("training", size, completed, episodes, replay)
            result = run_drills(candidates[size], previous[size], count, rng.getrandbits(63),
                                train=True, book=book, size=size, progress=checkpoint, replay=replay)
            completed += count
            print(f"{size}v{size} practice complete. {summary(result)}", flush=True)
    finally:
        combine(candidates).save(TRAINING)
    print(f"Replay starts: {replay.stats['replayDrills']}/{episodes} drills, "
          f"{replay.stats['proDrills']} from pro matches.", flush=True)

    # A gain in one mode must never promote a worse result in another.
    # Freeze pooled corrections for all comparisons. Never feed evaluation
    # observations back into training or add live samples twice on resume.
    tuning = fit(model.skills)
    try:
        experience = Model.load(HOME / "matches.json")
        tuning.update(fit(experience.skills))
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        experience = None
    results = {}
    selected = previous.copy()
    # Compare shared timing independently so a weaker tactical candidate
    # cannot block a useful mechanical change (or ride along with one).
    changes = {s for s in sizes if previous[s].values and tuning and
               previous[s].tuning.get(str(s)) != tuning}
    total = CHECKS * (2 * len(sizes) + len(changes))
    completed = 0
    for size in sizes:
        check_seed = rng.getrandbits(63)

        def check(model):
            nonlocal completed

            def progress(done):
                report("evaluating", size, completed + done, total, replay)
            progress(0)
            result = run_drills(model, previous[size], CHECKS, check_seed, train=False, book=book,
                                size=size, progress=progress)
            completed += CHECKS
            return result

        before = check(previous[size])
        test = {}
        if size in changes:
            adjusted = replace(previous[size], tuning={str(size): tuning})
            timing = check(adjusted)
            passed = improved(timing, before)
            test["skills"] = {"accepted": passed, "before": before, "after": timing}
            print(f"{size}v{size} timing. {summary(timing)} {'Accepted.' if passed else 'Kept current timing.'}",
                  flush=True)
            if passed:
                selected[size], before = adjusted, timing
        if previous[size].values:
            candidates[size].tuning = selected[size].tuning
        elif tuning:
            candidates[size].tuning = {str(size): tuning}
        after = check(candidates[size])
        accepted = improved(after, before)
        results[str(size)] = {**test, "accepted": accepted, "before": before, "after": after}
        print(f"{size}v{size} current. {summary(before)}")
        print(f"{size}v{size} candidate. {summary(after)} {'Accepted.' if accepted else 'Kept current tactics.'}",
              flush=True)
        if accepted:
            selected[size] = candidates[size]
    if experience is not None and sizes == SIZES:
        try:
            benchmark(previous, candidates, experience, book, results, replay=replay)
        except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as error:
            print(f"Could not record this generation ({type(error).__name__}). Kept previous history.", flush=True)
    if any(selected[s] is not previous[s] for s in sizes):
        combine(selected, uuid4().hex).save(PROMOTED)
        print("Published improved tactics for the live driver's next check.")
    save_snapshot(HOME / "evaluation.json", {"version": 1, "by_mode": results})
