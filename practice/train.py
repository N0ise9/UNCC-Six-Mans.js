"""Train in short simulated plays and compare on a fresh set of starts."""
from collections import Counter
from random import Random

from controller import Controller
from driver import Driver
from policy import HOME, Model, Policy, TRAINING, PROMOTED, save_snapshot
from replay_prior import ReplayBook
from simulation import Simulation

DRILLS = ("attack", "defend", "midfield", "kickoff")


def run_drills(model: Model, opponent: Model, episodes: int, seed: int, *, train: bool, book=None) -> Counter:
    sim = Simulation(seed)
    player = Driver(Policy(model, explore=0.17 if train else 0, seed=seed), learning=train, book=book)
    rival = Driver(Policy(opponent, explore=0), learning=False)
    chase = Controller()
    results = Counter()
    for i in range(episodes):
        # Face both a constant challenger and a frozen copy of the last
        # accepted policy. Attack and defend alternate between both sides.
        drill = DRILLS[i % len(DRILLS)]
        team = (i // len(DRILLS)) % 2
        chasing = (i // (2 * len(DRILLS))) % 2
        sim.reset(drill)
        player.reset()
        rival.reset()
        chase.reset()
        touched = False
        for _ in range(60 * 10):
            us = player.step(sim.frame(team))
            other = sim.frame(1 - team)
            them = chase.drive(other, "challenge") if chasing else rival.step(other)
            goal = sim.step(us, them) if team == 0 else sim.step(them, us)
            touched |= sim.frame(team).touched
            if goal:
                break
        scores = sim.frame(team).scores
        player.finish(scores)
        results["scored"] += scores[team]
        results["conceded"] += scores[1 - team]
        results["with_touch"] += int(touched)
        results["drills"] += 1
        if train:
            model.counts["drills"] += 1
            if (i + 1) % 100 == 0:
                model.save(TRAINING)
                print(f"Trained on {i + 1}/{episodes} plays. {summary(results)}", flush=True)
    return results


def summary(result: Counter) -> str:
    return (f'{result["scored"]} scored, {result["conceded"]} conceded, '
            f'touched the ball in {result["with_touch"]}/{result["drills"]} plays.')


def improved(candidate: Counter, incumbent: Counter) -> bool:
    # A touch count alone can never win promotion.
    return (candidate["drills"] == incumbent["drills"] >= 96 and
            candidate["scored"] - candidate["conceded"] >
            incumbent["scored"] - incumbent["conceded"])


def train(episodes: int, seed: int):
    model, incumbent = Model.load(TRAINING), Model.load(PROMOTED)
    book = ReplayBook()
    if book.data:
        print(f"Using {book.data['library']:,} library and {book.data['local']} study matches.")
    print(f"Training seed {seed}. Starting from {model.counts['updates']} updates.", flush=True)
    try:
        result = run_drills(model, incumbent, episodes, seed, train=True, book=book)
    finally:
        model.save(TRAINING)
    print(f"Practice complete. {summary(result)}", flush=True)
    # Two independent arenas with identical start seeds, opponents and sides.
    check_seed = Random(seed).getrandbits(63)
    print(f"Checking both versions on the same 128 fresh plays (seed {check_seed}).", flush=True)
    before = run_drills(incumbent, incumbent, 128, check_seed, train=False, book=book)
    after = run_drills(model, incumbent, 128, check_seed, train=False, book=book)
    print("Current version.", summary(before))
    print("New version.    ", summary(after))
    accepted = improved(after, before)
    if accepted:
        model.save(PROMOTED)
        print("Norm will use the new tactics as a starting point in the next exhibition.")
    else:
        print("Kept the current exhibition tactics. The next training run resumes from this checkpoint.")
    save_snapshot(HOME / "evaluation.json", {"version": 1, "accepted": accepted, "before": before, "after": after})
