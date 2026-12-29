"""Read-only RocketSim transfer check for two frozen driver checkpoints.

Run gpu_validate.py --candidate candidate.pt --parent parent.pt. Each seeded
start plays twice with colors exchanged, stopping at the first goal or the
time limit. These are paired probes, not match wins or promotion tests.
"""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from random import Random

if __name__ == "__main__":
    import os
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"

import torch

from arena import Controls
from gpu_moves import restore
from match_forecast import forecast
from match_free_play import Adapter, _values
from match_freedom import Direct, DirectLearner
from match_outcomes import Outcomes
from match_policy import goal_lane
from match_rollout import MOTOR_HZ, STARTS, reset
from match_rotation import Rotation
from policy import HOME
from simulation import Simulation


def _load(path, *, raw=False):
    snapshot = torch.load(BytesIO(Path(path).read_bytes()), map_location="cpu", weights_only=True)
    generation = snapshot.get("generation")
    if type(generation) is not int or generation < 0 or "model" not in snapshot:
        raise ValueError("Expected a frozen direct driver snapshot")
    driver = DirectLearner("cpu")
    driver.model.load_state_dict(snapshot["model"], strict=True)
    weights = driver.export()
    if not raw and snapshot.get("moves") is not None:
        weights = Direct(weights.weights, restore(snapshot["moves"]))
    return generation, snapshot.get("gpuUpdates", 0), weights


def _window(blue, orange, team_size, seed, start, seconds, *, foundation=None):
    sim = Simulation(seed, team_size, reference=True, stable_pickups=True)
    if not sim.stable_pickups:
        raise RuntimeError("Cannot verify stable boost pickups")
    reset(sim, start)
    slots = range(2 * team_size)
    sim.brake_slots = tuple(slots)
    drivers = [Adapter((blue, orange)[i % 2], None, home=HOME, foundation=foundation) for i in slots]
    rotations = (Rotation(), Rotation())
    outcomes = (Outcomes(0), Outcomes(1))
    totals = (Counter(), Counter())
    commands = [None] * len(slots)
    remaining = 300. if start == "kickoff" else float(seconds)
    for tick in range(seconds * MOTOR_HZ):
        frames = [sim.neural_frame(i, remaining) for i in slots]
        for side in (0, 1):
            roles = {}
            if team_size > 1:
                view = forecast(frames[side])
                roles, _ = rotations[side].observe(view, goal_lane(view, 1-side), Counter())
            for i in range(side, len(slots), 2):
                last = drivers[i].previous
                commands[i], _ = drivers[i].step(frames[i], roles.get(frames[i].me.id), None)
                cmd, move = commands[i], drivers[i].move
                totals[side]["jumpPresses"] += int(cmd.jump and not last.jump)
                totals[side]["boostTicks"] += int(cmd.boost)
                if move and move.taken:
                    totals[side]["academy" if move.features[-2] < 0 else
                                 "launch" if move.features[-3] else "retained"] += 1
        # Request the usual 120 Hz fractional brake pulses, retaining the
        # direct driver's held commands for the entire 15 Hz decision.
        goal = sim.step_neural(*commands, refine=lambda *_: commands)
        after = [sim.frame(i) for i in slots]
        for i, driver in enumerate(drivers):
            driver.executed(Controls(*_values(sim._cars[i].get_controls())))
        for side in (0, 1):
            outcomes[side].step(frames, after, [None] * team_size, tick, totals[side])
        if goal:
            break
        if not after[0].kickoff:
            remaining -= 1. / MOTOR_HZ
    scores = after[0].scores
    for side, counts in enumerate(totals):
        counts.update(goals=scores[side], conceded=scores[1-side], motorTicks=tick+1)
    return totals


def evaluate(candidate, parent, *, seeds=2, seconds=8, team_size=1, seed=71039,
             controller="auto"):
    """Head-to-head comparison with one pair per independent starting state."""
    if not 1 <= seeds <= 1000 or not 1 <= seconds <= 300 or team_size not in (1, 2, 3):
        raise ValueError("Expected 1–1000 seed pairs, 1–300 seconds and 1–3 cars per team")
    if controller not in ("auto", "raw", "portable", "academy"):
        raise ValueError("Unknown evaluation controller")
    candidate_generation, updates, child = _load(candidate, raw=controller == "raw")
    parent_generation, _, frozen = _load(parent, raw=controller == "raw")
    if (child.moves is None) != (frozen.moves is None):
        raise ValueError("Cannot compare different controllers. Use --controller raw for both")
    foundation = None
    if controller == "auto":
        controller = "raw" if child.moves is None else "portable"
    if controller != "raw" and child.moves is None:
        raise ValueError("Both checkpoints need movement libraries")
    if controller == "academy":
        from match_learn import export
        from match_live import _validate
        def reference(path):
            state = torch.load(path, map_location="cpu", weights_only=True).get("foundation")
            if not state:
                raise ValueError("Missing frozen Academy reference")
            return state
        ref, other = reference(parent), reference(candidate)
        if ref.keys() != other.keys() or any(not torch.equal(ref[k], other[k]) for k in ref):
            raise ValueError("Both checkpoints must use the same frozen Academy reference")
        foundation = export(ref)
        _validate(foundation)
    rng = Random(seed)
    results = {"candidate": Counter(), "parent": Counter()}
    pairs = dict(ahead=0, tied=0, behind=0)
    starts = Counter()
    breakdown = {}
    for i in range(seeds):
        number, start = rng.getrandbits(32), STARTS[i % len(STARTS)]
        starts[start] += 1
        row = breakdown.setdefault(start, dict(candidateGoals=0, parentGoals=0,
                                                ahead=0, tied=0, behind=0))
        net = 0
        for side in (0, 1):
            policies = (child, frozen) if side == 0 else (frozen, child)
            counts = _window(*policies, team_size, number, start, seconds, foundation=foundation)
            results["candidate"].update(counts[side])
            results["parent"].update(counts[1-side])
            row["candidateGoals"] += counts[side]["goals"]
            row["parentGoals"] += counts[1-side]["goals"]
            net += counts[side]["goals"] - counts[side]["conceded"]
        outcome = "ahead" if net > 0 else "behind" if net < 0 else "tied"
        pairs[outcome] += 1
        row[outcome] += 1
    fields = ("goals", "conceded", "shots", "kickoffShots", "saves", "ownGoalTouches",
              "touches", "openTouches", "giveaways", "completedPasses", "motorTicks",
              "jumpPresses", "boostTicks", "launch", "retained", "academy")
    return dict(candidateGeneration=candidate_generation, parentGeneration=parent_generation,
                gpuUpdates=updates, controller=controller,
                pairedStarts=starts, byStart=breakdown, candidatePairResults=pairs, windows=2 * seeds,
                teamSize=team_size, secondsPerWindow=seconds, seed=seed,
                **{name: {key: int(stats[key]) for key in fields} for name, stats in results.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--seconds", type=int, default=8)
    parser.add_argument("--team-size", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--seed", type=int, default=71039)
    parser.add_argument("--controller", choices=("auto", "portable", "academy", "raw"), default="auto")
    torch.set_num_threads(1)
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))
