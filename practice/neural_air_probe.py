"""Measure closed-loop takeoff and first contact on winnable airborne races."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from random import Random

import torch

from neural_air_lessons import _start, _trial
from neural_features import History
from neural_live import driver_path, load_approved
from neural_match_probe import _factory
from neural_play import ScriptedTeam, threat
from policy import HOME
from simulation import Simulation


def _cases(sim, size, seed, count):
    """Fix the verified set independently of the model, balancing teams and seats."""
    rng = Random(f"air-probe-v1/{seed}/{size}")
    accepted = 0
    for _ in range(count * 80):
        slot = accepted % (size * 2)
        # Separate from the trainer's 60-bit seeds and approval's bit 80.
        key = (1 << 96) | rng.getrandbits(63)
        high = _trial(sim, size, slot, key)
        if not high:
            continue
        contact, steps, _ = high
        launch = next(i for i, (frame, cmd) in enumerate(steps) if frame.me.grounded and cmd.jump)
        if len(steps)-launch < 6:
            continue
        lost = _trial(sim, size, slot, key, ground=True)
        if lost is None or not 2 <= lost-contact <= 17:
            continue
        yield slot, key, steps, launch
        accepted += 1
        if accepted == count:
            return
    raise RuntimeError("Insufficient verified races for a complete comparison")


def _play(sim, size, driver, slot, seed, steps, launch):
    """Let the model steer before the commitment and through the consequences."""
    lead, _, clock, scores = _start(sim, size, slot, seed)
    start, side = lead - 3, slot % 2
    mates = ScriptedTeam("control" if seed % 2 else "defensive")
    rivals = ScriptedTeam("aggressive" if seed % 3 else "control")
    history, past, previous = History(), [], None
    sent, takeoff = None, None
    outcome = Counter(cases=1, lowBoost=int(steps[launch][0].me.boost < 16))
    for tick in range(lead + 41):
        frames = [sim.neural_frame(i, clock - tick/15) for i in range(2*size)]
        frame = replace(frames[slot], scores=scores)
        controls = [None] * len(frames)
        controls[side::2] = mates(frames[side::2], tick == 0)
        controls[1-side::2] = rivals(frames[1-side::2], tick == 0)
        if tick < start:
            past.append(history.observe(frame, previous))
            previous = controls[slot] = steps[tick][1]
            sim.step_neural(*controls)
            continue
        if tick == start:
            # Only history from before handoff enters NeuralTeam. All later
            # controls, pad states, ball movement and contacts are live.
            driver.history[frame.me.id] = (history, past[-2], past[-1], previous)
        controls[slot], = driver([frame], False)
        goal = sim.step_neural(*controls)
        after = sim.frame(slot)
        hits = [i for i, f in enumerate(sim._frames) if f.touched]
        if takeoff is None and frame.me.grounded and controls[slot].jump and not after.me.grounded:
            takeoff = tick
            outcome["launched"] = 1
            outcome["onTime" if abs(tick-launch) <= 1 else "early" if tick < launch else "late"] = 1
        if (after.me.demolished or after.scores[1-side] or threat(after, -frame.me.direction) > .08
                or sim._cars[slot].get_state().car_contact_cooldown_timer > 0):
            break
        if any(i != slot for i in hits):
            break
        if sent is not None:
            if goal or tick-sent >= 8:
                if goal or (after.ball[1]-origin)*frame.me.direction > 305:
                    outcome["useful"] = 1
                    outcome["lowUseful"] = outcome["lowBoost"]
                break
            continue
        if hits:
            outcome["firstTouches"] = 1
            if takeoff is None or after.me.grounded or after.me.pos[2] <= 250:
                break
            outcome["highTouches"] = 1
            if ((after.velocity[1]-frame.velocity[1])*frame.me.direction <= 300
                    or after.velocity[1]*frame.me.direction <= 600):
                break
            sent, origin = tick, after.ball[1]
        if goal:
            break
    return outcome


@torch.inference_mode()
def benchmark(weights, *, cases=24, seed=81743, sizes=(1, 2, 3)):
    """Compare with the winning pilot on the same starts, never against qualification.

    These are selected opportunities where the pilot already succeeded and
    the opposing car won the grounded retry. Rates are conditional on those
    opportunities, not the rate at which such chances arise during a game.
    """
    sizes = tuple(sizes)
    if (not sizes or any(type(n) is not int or n not in (1, 2, 3) for n in sizes)
            or type(seed) is not int or type(cases) is not int or cases < 1):
        raise ValueError("Use positive whole cases, an integer seed and valid team sizes.")
    make_driver = _factory(weights)
    rows = []
    for size in sizes:
        sim = Simulation(seed, size, reference=True)
        totals = Counter()
        for case in _cases(sim, size, seed, cases):
            totals.update(_play(sim, size, make_driver(), *case))
        fields = ("cases", "launched", "early", "onTime", "late", "firstTouches",
                  "highTouches", "useful", "lowBoost", "lowUseful")
        rows.append(dict(size=size, pilotUseful=cases, **{k: totals[k] for k in fields},
                         highTouchRate=totals["highTouches"]/cases, usefulRate=totals["useful"]/cases))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=driver_path(HOME/"neural"/"exhibition.npz"))
    parser.add_argument("--cases", type=int, default=24, help="Number of verified races per team size")
    parser.add_argument("--seed", type=int, default=81743)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 3])
    options = parser.parse_args()
    torch.set_num_threads(1)
    generation, model = load_approved(options.export)
    result = benchmark(model, cases=options.cases, seed=options.seed, sizes=options.sizes)
    print(json.dumps(dict(generation=generation, seed=options.seed, rows=result)))
