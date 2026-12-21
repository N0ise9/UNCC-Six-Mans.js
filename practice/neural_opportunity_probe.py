"""Read-only 15 Hz aerial opportunities in ordinary, side-swapped RocketSim play.

An opportunity is a prospective ETA estimate, never a guaranteed interception.
Windows follow the original challenger to the first touch or a two-second cutoff.
The race teacher is queried for diagnostics only, after both policies have acted.
"""
import argparse
from collections import Counter
import json
from math import cos, dist, hypot, sin
from pathlib import Path

import torch

from neural_aerial_teacher import plan
from neural_intercept import intercepts
from neural_live import MODE_FILES, driver_path, load_approved
from neural_match_probe import ROOT, STARTS, _factory
from neural_play import _lane, rotation, threat
from neural_races import advice
from neural_trials import _play
from simulation import Simulation


METRICS = ("highBallFloorDecisions", "below16Boost", "flightPlans", "jumpLabels", "jumpAgreements",
           "windows", "lowBoostWindows", "risingWindows", "launchWindows", "stayedDown", "offeredWindows",
           "simultaneous", "noTouch", "highFirst", "otherFirst", "usefulHighFirst", "mateFirst", "rivalFirst")


def _offered(frame):
    """Would the training race coach label this first player's jump?"""
    if _lane(frame, "first") is not None:
        return False
    return bool((advice(frame) or {}).get("jump"))


def _open(frame, hits):
    """Check approach, height, time and competing cars without requiring a full tank."""
    car = frame.me
    if frame.kickoff or frame.touched or car.demolished or not car.grounded or car.pos[2] > 35:
        return False
    hit = hits[car.id]
    x, y, z = hit.point
    if not .4 <= hit.time <= 1.65 or z < 320 or abs(x) > 3750 or abs(y) > 4800:
        return False
    dx, dy = x - car.pos[0], y - car.pos[1]
    if dx*cos(car.yaw) + dy*sin(car.yaw) < .65 * max(450., hypot(dx, dy)):
        return False
    for rival in hits.values():
        if rival.car.id == car.id:
            continue
        buffer = (.14 if rival.car.grounded else .30) if rival.car.team == car.team else -.06
        if rival.time < hit.time + buffer:
            return False
    return True


class _Watch:
    def __init__(self, policy, counts):
        self.policy = policy
        self.counts = counts
        self.seat = None

    def __call__(self, frames, reset):
        self.frames = frames
        self.actions = self.policy(frames, reset)
        return self.actions

    def observe(self, sim, steps, touched, ended):
        c = self.counts
        roles = rotation(self.frames)
        first = roles.index("first") if "first" in roles else None
        offered = False
        if first is not None:
            frame = self.frames[first]
            me = frame.me
            if not me.demolished and not frame.kickoff and me.grounded and me.pos[2] <= 35:
                # Include rising balls and low-boost states independently of the
                # flight planner. Requiring a plan here hides missed situations.
                if frame.ball[2] >= 240:
                    c["highBallFloorDecisions"] += 1
                    c["below16Boost"] += int(me.boost < 16)
                    c["flightPlans"] += int(plan(frame) is not None)
                offered = _offered(frame)
                c["jumpLabels"] += int(offered)
                c["jumpAgreements"] += int(offered and self.actions[first].jump)
                if self.seat is None and _open(frame, intercepts(frame)):
                    self.seat = first
                    self.steps = 0
                    self.launched = self.advised = False
                    c["windows"] += 1
                    c["lowBoostWindows"] += int(me.boost < 16)
                    c["risingWindows"] += int(frame.ball[2] < 240 and frame.velocity[2] > 0)
        if self.seat is None:
            return
        i = self.seat
        before = self.frames[i]
        slot = 2 * i + before.me.team
        after = sim.frame(slot)
        self.steps += steps
        self.advised |= first == i and offered
        self.launched |= (before.me.grounded and before.me.pos[2] <= 35 and self.actions[i].jump
                          and not after.me.grounded and after.me.vel[2] > 0)
        hits = sum(touched)
        if not hits and not ended and self.steps < 120:
            return
        c["launchWindows" if self.launched else "stayedDown"] += 1
        c["offeredWindows"] += int(self.advised)
        if hits != 1:
            c["simultaneous" if hits else "noTouch"] += 1
        elif touched[slot]:
            high = not after.me.grounded and after.me.pos[2] > 250
            c["highFirst" if high else "otherFirst"] += 1
            d = after.me.direction
            if high and dist(before.velocity, after.velocity) > 220 and (
                    d * after.velocity[1] > 300 or threat(before, -d) - threat(after, -d) > .1):
                c["usefulHighFirst"] += 1
        else:
            c["mateFirst" if touched.index(True) % 2 == before.me.team else "rivalFirst"] += 1
        self.seat = None


def _match(size, key, start, pair, seconds):
    sim = Simulation(key, size, reference=True)
    elapsed, scores = 0, (0, 0)
    teams = [_Watch(factory(), counts) for factory, counts in pair]
    while elapsed < 60 * seconds:
        sim.reset(start if not elapsed else "kickoff")
        for steps, goal, touched in _play(sim, size, teams, None, 60 * seconds - elapsed,
                                          elapsed, scores, 60 * 300):
            elapsed += steps
            for team in teams:
                team.observe(sim, steps, touched, goal or elapsed == 60 * seconds)
        if goal:
            scores = tuple(a + b for a, b in zip(scores, sim.frame(0).scores, strict=True))


def benchmark(candidate, opponent=None, *, sizes=(1, 2, 3), pairs=2, seconds=60, seed=302552):
    """Replay the match probe's starts, retaining each team's estimates separately."""
    sizes = tuple(sizes)
    if (not sizes or any(type(n) is not int or n not in MODE_FILES for n in sizes)
            or type(pairs) is not int or pairs < 1 or type(seconds) is not int or not 1 <= seconds <= 300):
        raise ValueError("Choose supported team sizes, at least one pair, and 1 to 300 seconds")
    ours = _factory(candidate)
    records = []
    for size in sizes:
        gen, weights = ((None, opponent) if opponent is not None else
                        load_approved(driver_path(ROOT / MODE_FILES[size]), size))
        factories = (ours, _factory(weights))
        counts = [Counter(dict.fromkeys(METRICS, 0)) for _ in factories]
        pair = list(zip(factories, counts, strict=True))
        for i in range(pairs):
            key = f"match-probe-v1/{seed}/{size}/{i}"
            for order in (pair, pair[::-1]):
                _match(size, key, STARTS[i % len(STARTS)], order, seconds)
        records.append(dict(size=size, games=2*pairs, seconds=seconds, opponentGeneration=gen,
                            candidate=counts[0], opponent=counts[1]))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=driver_path(ROOT / "exhibition.npz"))
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--seed", type=int, default=302552)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    torch.set_num_threads(1)
    generation, model = load_approved(args.export)
    rows = benchmark(model, sizes=args.sizes, pairs=args.pairs, seconds=args.seconds, seed=args.seed)
    print(json.dumps(dict(generation=generation, seed=args.seed, rows=rows)))
