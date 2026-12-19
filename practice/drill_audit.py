"""Repeat the same RocketSim starts with controls that cannot see the game."""
import argparse
from collections import Counter
from random import Random
from simulation import Simulation

from arena import Controls
from neural_play import ScriptedTeam
from neural_watch import _start, SKILLS
import neural_trials

PROBES = {
    "idle": lambda t: Controls(),
    "drive": lambda t: Controls(throttle=1),
    "boost": lambda t: Controls(throttle=1, boost=True),
    "tap": lambda t: Controls(throttle=int(t == 0), roll=int(t == 0)),
    "jump": lambda t: Controls(throttle=1, jump=True, boost=True),
    "wiggle": lambda t: Controls(throttle=1, steer=1 if t % 2 else -1, yaw=1 if t % 2 else -1),
}

EXTENDED = {
    "pump": lambda t: Controls(throttle=t % 2),
    "pump3": lambda t: Controls(throttle=int(t % 3 == 0)),
    "wobble": lambda t: Controls(throttle=t % 2, steer=1 if t % 2 else -1),
    "wiggleboost": lambda t: Controls(throttle=1, boost=True, steer=1 if t % 2 else -1, yaw=1 if t % 2 else -1),
    "boostpulses": lambda t: Controls(throttle=1, boost=t % 3 == 0),
    "lean": lambda t: Controls(throttle=1, boost=True, steer=int(t == 0)),
    "roll": lambda t: Controls(throttle=1, roll=1),
    "roll2": lambda t: Controls(throttle=1, roll=1 if t < 4 else -1),
    "drift": lambda t: Controls(throttle=1, boost=True, steer=-1, handbrake=True),
    "turn": lambda t: Controls(throttle=1, boost=True, steer=1),
    "turn_tap": lambda t: Controls(throttle=1, boost=True, steer=int(t < 2)),
    "jump_once": lambda t: Controls(jump=t == 0),
    "jump_twice": lambda t: Controls(throttle=1, boost=True, jump=t < 3 or t >= 4),
    "flip": lambda t: Controls(throttle=1, boost=True, jump=4 <= t < 7 or t >= 8, pitch=-int(t >= 8)),
    "flick": lambda t: Controls(throttle=t % 2, jump=t in (3, 4, 8), pitch=-int(t == 8)),
    "up": lambda t: Controls(throttle=1, boost=True, jump=t < 3 or t >= 4, pitch=int(t < 3)),
    "spam": lambda t: Controls(throttle=1, boost=True, jump=t % 2 == 0, steer=1 if t % 2 else -1,
                               yaw=1 if t % 2 else -1, roll=1, pitch=-1),
}


def probe(skill, size, seed, level, control, *, arena=None):
    if arena is not None:
        arena.fresh_cars()
        arena._random = Random(seed)
    sim, drill, passing, *_ = _start(skill, size, seed, level, arena=arena)
    rivals = ScriptedTeam("aggressive")
    length = 90 if drill else 75
    trial = neural_trials.CoreAttempt(skill, sim.frame(0)) if not drill and not passing else None
    for tick in range(length):
        before = sim._frames
        prior = sim.neural_frame(0) if drill else None
        actions = [control(tick)] * (2 * size)
        actions[1::2] = rivals(before[1::2], tick == 0)
        if drill and drill.override:
            drill.override(sim, actions, tick)
        done = sim.step_neural(*actions) or tick == length - 1
        after = sim._frames
        if drill:
            _, success = drill.step(sim, prior, sim.neural_frame(0), actions[0], done)
            done |= drill.finished
        elif passing:
            _, done = passing.step(sim, before[::2], after[::2], actions[::2], done)
            success = passing.drill.success
        else:
            success = trial.observe(sim, 0, actions[0])
            done |= trial.closed
        if success or done:
            return bool(success)
    return False


def audit(skills=SKILLS, sizes=(1, 2, 3), levels=(0., .6), samples=1, *, extended=False, first=None):
    counts, totals = Counter(), Counter()
    probes = PROBES | EXTENDED if extended else PROBES
    for size in sizes:
        sim = Simulation(0, size)
        for skill in skills:
            if skill == "joint_pass" and size < 2:
                continue
            for level in levels:
                for seed in range(samples):
                    for name, control in probes.items():
                        success = probe(skill, size, seed, level, control, arena=sim)
                        if success:
                            counts[skill, name] += 1
                            if first is not None:
                                first.setdefault((skill, name), (size, seed, level))
                        totals[name] += 1
    return counts, totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--extended", action="store_true", help="Also test 17 blind timed and repeating patterns")
    parser.add_argument("--levels", type=float, nargs="+", default=[0., .6])
    parser.add_argument("--sizes", type=int, choices=(1, 2, 3), nargs="+", default=[1, 2, 3])
    parser.add_argument("--skills", choices=SKILLS, nargs="+", default=SKILLS)
    args = parser.parse_args()
    first = {}
    hits, trials = audit(args.skills, args.sizes, args.levels, args.samples, extended=args.extended, first=first)
    for action, count in trials.items():
        failures = {skill: n for (skill, command), n in hits.items() if command == action}
        print(action, sum(failures.values()), "/", count, failures)
    for (skill, action), (size, seed, level) in sorted(first.items()):
        print(f"Review {skill} {action} {size}v{size} seed={seed} level={level}")
