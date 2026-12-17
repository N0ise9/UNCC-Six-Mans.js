"""Train in short simulated plays and compare on a fresh set of starts."""
import os
from collections import Counter
from dataclasses import replace
from random import Random
from uuid import uuid4

from controller import Controller
from driver import Driver
from policy import HOME, Model, Policy, TRAINING, PROMOTED, save_snapshot
from replay_prior import ReplayBook
from simulation import Simulation
from skills import fit

DRILLS = ("attack", "defend", "midfield", "kickoff")
SIZES = (1, 2, 3)
CHECKS = 128
BATCH = HOME / "batch.json"


def run_drills(model: Model, opponent: Model, episodes: int, seed: int, *, train: bool, book=None,
               size=1, progress=None) -> Counter:
    sim = Simulation(seed, size)
    player = Driver(Policy(model, explore=0.17 if train else 0, seed=seed), learning=train, book=book)
    others = [Driver(Policy(opponent, explore=0), learning=False) for _ in range(2 * size)]
    chase = Controller()
    results = Counter()
    for i in range(episodes):
        # Face both a constant challenger and a frozen copy of the last
        # accepted policy. Attack and defend alternate between both sides.
        drill = DRILLS[i % len(DRILLS)]
        # Rotate through the lead, wing and deep slots on both teams. Only the
        # learner changes. The other cars use the same frozen policy in both tests.
        slot = (i // len(DRILLS)) % len(others)
        team = slot % 2
        chaser = slot ^ 1 if (i // (len(others) * len(DRILLS))) % 2 else None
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
        player.finish(scores)
        results["scored"] += scores[team]
        results["conceded"] += scores[1 - team]
        results["with_touch"] += int(touched)
        results["drills"] += 1
        if train:
            model.counts["drills"] += 1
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


def report(phase, size, completed, total):
    save_snapshot(BATCH, {"version": 1, "pid": os.getpid(), "phase": phase, "size": size,
                          "completed": completed, "total": total})


def train(episodes: int, seed: int):
    try:
        train_batch(episodes, seed)
    finally:
        BATCH.unlink(missing_ok=True)


def train_batch(episodes: int, seed: int):
    incumbent = Model.load(PROMOTED)
    model = Model.load(TRAINING) if TRAINING.exists() else incumbent
    candidates, previous = split(model), split(incumbent)
    for size in SIZES:
        candidates[size].tuning = previous[size].tuning.copy()
    book = ReplayBook()
    if book.data:
        print(f"Using {book.data['library']:,} library and {book.data['local']} study matches.")
    print(f"Training seed {seed}. Starting from {model.counts['updates']} updates.", flush=True)
    rng = Random(seed)
    sizes = SIZES[:episodes]
    completed = 0
    try:
        for size in sizes:
            count = (episodes + len(SIZES) - size) // len(SIZES)

            def checkpoint(done):
                combine(candidates).save(TRAINING)
                report("training", size, completed + done, episodes)

            report("training", size, completed, episodes)
            result = run_drills(candidates[size], previous[size], count, rng.getrandbits(63),
                                train=True, book=book, size=size, progress=checkpoint)
            completed += count
            print(f"{size}v{size} practice complete. {summary(result)}", flush=True)
    finally:
        combine(candidates).save(TRAINING)

    # A gain in one mode must never promote a worse result in another.
    # Freeze pooled corrections for all comparisons. Never feed evaluation
    # observations back into training or add live samples twice on resume.
    tuning = fit(model.skills)
    try:
        tuning.update(fit(Model.load(HOME / "matches.json").skills))
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        pass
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
                report("evaluating", size, completed + done, total)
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
    if any(selected[s] is not previous[s] for s in sizes):
        combine(selected, uuid4().hex).save(PROMOTED)
        print("Published improved tactics for the live driver's next check.")
    save_snapshot(HOME / "evaluation.json", {"version": 1, "by_mode": results})
