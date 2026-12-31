"""Offline 3v3 transfer check with frozen large drivers.

Each paired start swaps the teams. Both sides see the LAN observations in
RocketSim. No kickoffs, training updates or publications.
Uses six seconds of open play or stops earlier at the first goal. These short
scrimmages test execution, not qualification for champion. Seeds repeat the
starts and exploration draws. Native collision ordering can vary.

Use --against to compare two deterministic drivers instead of sampling the
first driver's controls. Shot windows count exclusive team contacts with an
outgoing path through the goal mouth. Rates use actual open-play time.
"""
import argparse
from collections import Counter
import json
from math import hypot
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

from arena import Controls
from league_design_cpu import BITS
import league_live
from league_precision import midpoint
from match_exchange import values
from match_forecast import forecast
from match_free_play import Adapter
from match_freedom import Direct, PRESSES, _parameters, sample
from match_live import TeamPlan, load as foundation
from match_policy import goal_lane
from match_rollout import MOTOR_HZ, reset
from policy import HOME
from simulation import Simulation


STARTS = ("midfield", "attack", "loft", "defend", "transition")
SECONDS = 6
SEATS = 6


def load(home=HOME, checkpoint=None):
    """Default to the validated LAN export. Optional .pt requires the training venv."""
    if checkpoint is None:
        home = Path(home)
        _, update, actor = league_live.load(home, foundation(home)[0])
    else:
        import torch
        packet = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "students" in packet:
            search = packet["search"]
            update = search["offset"] + search["trained"]
            weights = packet["students"]["large"]["model"]
            design = dict(name="large", weights=weights, version=3 if "memory_pool.weight" in weights else 2)
        else:
            update, design = packet["update"], packet["design"]
        actor = Direct((), precision=True, design=league_live._design(design))
    if getattr(actor.design, "name", None) != "large" or not actor.design.planning:
        raise ValueError("Expected a large policy with planning outputs")
    return update, actor


def command(actor, x, *, selector=None, rng=None):
    """Recalculate the conditional axes after choosing the joint button state."""
    if selector is None and rng is None:
        return sample(actor, x, None)[0]
    activity = {}
    actor.design.trace(x, actor.motion_history, activity=activity)
    raw = activity["actor"]
    _, scale, shift = _parameters(raw, np.tanh)
    logits = shift + PRESSES
    if selector is not None:
        buttons = np.asarray(selector(raw, activity["plan"], x[-12:-9]))
        if buttons.shape != (3,) or buttons.dtype != np.bool_:
            raise ValueError("Expected three boolean buttons")
    else:
        buttons = rng.random(3) < 1. / (1. + np.exp(-logits))
    offsets = activity["offsets"].reshape(8, 5)
    adjusted = raw.copy()
    adjusted[:5] += offsets[int(buttons @ BITS)]
    axes = _parameters(adjusted, np.tanh)[0]
    if rng is not None:
        axes += rng.standard_normal(5, dtype=np.float32) * np.exp(scale)
    return Controls(*map(float, axes.clip(-1., 1.)), *map(bool, buttons))


def _clip(actor, seed, start, side, selector, against, totals):
    sim = Simulation(seed, 3, reference=True, stable_pickups=True)
    reset(sim, start)
    sim.brake_slots = tuple(range(SEATS))
    drivers = [Adapter(against if against is not None and i % 2 == side else actor, None)
               for i in range(SEATS)]
    teams = [TeamPlan(), TeamPlan()]
    rows = [totals[(i % 2) == side] for i in range(SEATS)]
    # Corresponding seats get the same noise stream on the color swap.
    sample = selector is None and against is None
    draws = [np.random.default_rng([seed, i//2]) if sample and i % 2 == side else None
             for i in range(SEATS)]
    last = [Controls() for _ in drivers]
    contacted = [False, False]

    def decide(i, obs, me):
        action = command(drivers[i].weights, obs, selector=selector if i % 2 == side else None,
                         rng=draws[i])
        row = rows[i]
        row["commands"] += 1
        row["jumps"] += int(action.jump and not last[i].jump)
        row["boost"] += int(action.boost)
        row["dry"] += int(action.boost and me.boost <= 0.)
        row["slides"] += int(action.handbrake and not last[i].handbrake)
        last[i] = action
        return action

    for tick in range(SECONDS*MOTOR_HZ):
        frames = [forecast(sim.neural_frame(i, 300.-tick/MOTOR_HZ)) for i in range(SEATS)]
        obs, controls = [], []
        for i, (f, driver) in enumerate(zip(frames, drivers)):
            role = teams[i % 2].assign(f, tick, (), Counter())
            obs.append(driver.prepare(f, role, None))
            driver.last = f
            controls.append(decide(i, obs[i], f.me))

        def refine(_, half):
            return [decide(i, midpoint(obs[i], f, controls[i]), f.me) for i, f in enumerate(half)]

        goal = sim.step_neural(*controls, refine=refine, midpoint_only=True)
        after = [sim.frame(i) for i in range(SEATS)]
        elapsed = after[0].time - frames[0].time
        for i, (f, driver) in enumerate(zip(frames, drivers)):
            # The next observation must include the final physical brake pulse.
            driver.executed(Controls(*values(sim._cars[i].get_controls())))
            rows[i]["speed"] += hypot(*f.me.vel)*elapsed
            rows[i]["airTouches"] += int(after[i].touched and after[i].me.pos[2] > 300)
        touches = [sum(f.touched for f in after[team::2]) for team in (0, 1)]
        for team in (0, 1):
            row = rows[team]
            row["seconds"] += elapsed
            row["touches"] += touches[team]
            if touches[team] and not touches[1-team]:
                row["firstContacts"] += int(not any(contacted))
                row["shotWindows"] += int(goal_lane(after[0], team))
        for team in (0, 1):
            contacted[team] |= touches[team] > 0
        if goal:
            break
    for team in (0, 1):
        rows[team]["clipsWithContact"] += int(any(contacted))
        rows[team]["teamContact"] += int(contacted[team])
        rows[team]["goals"] += after[0].scores[team]
        rows[team]["goalsAfterContact"] += after[0].scores[team] * int(contacted[team])


def _metrics(row, clips):
    minutes = round(row["seconds"]*120)/(120*60.)
    return dict(goals=row["goals"], goalsPerMinute=row["goals"]/minutes,
                goalsAfterTeamContact=row["goalsAfterContact"],
                teamContactPerClip=row["teamContact"]/clips,
                touches=row["touches"], touchesPerMinute=row["touches"]/minutes,
                touchesAbove300PerMinute=row["airTouches"]/minutes,
                shotWindowsPerMinute=row["shotWindows"]/minutes,
                firstContactPerClip=row["firstContacts"]/clips,
                meanSpeed=row["speed"]/(3*row["seconds"]),
                jumpPressesPerCarMinute=row["jumps"]/(3*minutes),
                slidePressesPerCarMinute=row["slides"]/(3*minutes),
                boostRequestFraction=row["boost"]/row["commands"],
                emptyBoostRequestFraction=row["dry"]/row["commands"])


def compare(actor, selector=None, *, pairs=3, seed=7091, against=None):
    """Baseline vs training samples, selector(raw, plan, previous), or another actor."""
    if pairs <= 0 or seed < 0:
        raise ValueError("Expected positive pairs and a nonnegative seed")
    if selector is not None and against is not None:
        raise ValueError("Choose either a selector or a second deterministic driver")
    totals = Counter(), Counter()
    for i in range(pairs):
        for side in (0, 1):
            _clip(actor, seed+i, STARTS[i % len(STARTS)], side, selector, against, totals)
    result = dict(seed=seed, pairs=pairs, clips=2*pairs, seconds=round(totals[0]["seconds"], 6),
                  clipsWithContact=totals[0]["clipsWithContact"], lan=_metrics(totals[0], 2*pairs))
    key = "against" if against is not None else "alternative" if selector is not None else "sampled"
    result[key] = _metrics(totals[1], 2*pairs)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7091)
    parser.add_argument("--checkpoint", type=Path, help="Optional large-training.pt or frozen large driver .pt")
    parser.add_argument("--against", type=Path, help="Optional second deterministic driver .pt")
    args = parser.parse_args()
    update, actor = load(checkpoint=args.checkpoint)
    other, rival = load(checkpoint=args.against) if args.against else (None, None)
    report = compare(actor, pairs=args.pairs, seed=args.seed, against=rival)
    if rival is not None:
        report["againstUpdate"] = other
    print(json.dumps(dict(update=update, **report), indent=2))
