"""Read-only six-second RocketSim attacks by the installed offline Nexto team."""
import argparse
from collections import Counter
import json
from math import atan2, cos, dist, sin
from pathlib import Path
from random import Random

import RocketSim as rs
import torch

from neural_live import driver_path, load_approved
from neural_match_probe import ROOT, _factory
from neural_sparring import NextoTeam
from neural_trials import _car, _on_target, _play
from policy import HOME
from simulation import Simulation


def _start(size, key, side, wide):
    """Rotate one attack 180 degrees so the candidate defends both colors."""
    sim = Simulation(key, size, reference=True)
    sim._begin(False)
    rng = Random(key)
    u, d, flank = rng.uniform, 2*side-1, rng.choice((-1, 1))
    x = flank * (u(1450, 2050) if wide else u(230, 900))
    y = u(1390, 2240)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(d*x, d*y, rs.RLConst.BALL_REST_Z),
                                         vel=rs.Vec(d*flank*u(-160, 200), d*u(180, 445), 0)))

    def car(slot, cx, cy, tx, ty, speed):
        yaw = atan2(d*(ty-cy), d*(tx-cx)) + u(-.19, .19)
        sim._cars[slot].set_state(_car(d*cx, d*cy, 17, yaw, speed, u(20, 88)))

    # Nexto has a lead on a loose ball, a passing option and (in 3s) cover.
    # It must supply the shot itself. No ball is fired at a stationary keeper.
    attack = 1-side
    angle = atan2(5120-y, u(-580, 580)-x)
    gap = u(485, 770)
    car(attack, x-gap*cos(angle), y-gap*sin(angle), x, y, u(970, 1370))
    car(attack+2, -flank*u(1120, 2260), u(-200, 950), 0, 3450, u(850, 1260))
    car(side, -flank*u(150, 805), u(4170, 4770), x, y, u(120, 530))
    car(side+2, flank*u(2980, 3350), u(410, 1300), 0, 4450, u(1120, 1690))
    if size == 3:
        car(attack+4, u(-750, 750), u(-2420, -1340), x, y, u(650, 1190))
        car(side+4, flank*u(180, 1100), u(3100, 3530), x, y, u(425, 740))
    sim._observe()
    return sim


def _shot(frame):
    # The frame is always from the attacking team's perspective. Preserve
    # spin and use ball-only RocketSim flight, including posts and rebounds.
    return frame.velocity[1]*frame.me.direction > 350 and _on_target(frame)


def _clear(before, after):
    """Require a real on-net shot to become safe after a defender's touch."""
    return (not any(after.scores) and dist(before.velocity, after.velocity) > 300
            and _shot(before) and not _on_target(after)
            and (after.velocity[1]*after.me.direction < -350
                 or abs(after.ball[0]+.5*after.velocity[0]) > 1350))


def _trial(sim, size, side, defender, nexto):
    attack = 1-side
    teams = [defender, NextoTeam(nexto, sim, range(attack, 2*size, 2))]
    if side:
        teams.reverse()
    before = sim.neural_frame(attack)
    counts, shot, pending = Counter(), False, None
    for steps, goal, hits in _play(sim, size, teams, None, 6*60, regulation=180*60):
        after = sim.neural_frame(attack)
        counts["ticks"] += steps
        depth = after.ball[1]*after.me.direction
        counts["pressure"] += steps * (depth > 1700)
        if any(hits):
            sole = hits.index(True) % 2 if sum(hits) == 1 else None
            if not counts["contacts"]:
                counts["attackFirst"] = int(sole == attack)
            counts["contacts"] += 1
            if sole == attack and (after.scores[attack] or _shot(after)):
                counts["shotsAgainst"] += int(not shot)
                shot = True
            else:
                if shot and sole == side and _clear(before, after):
                    pending = counts["ticks"]
                shot = False
        if pending is not None:
            # A block tapped straight back to a shooter is not a safe save.
            if goal or any(hits[attack::2]) or _shot(after):
                pending = None
            elif counts["ticks"] - pending >= 30:
                counts["saves"] += int(depth < 3800 or abs(after.ball[0]) > 1350)
                pending = None
        before = after
    counts["goalsAgainst"] = after.scores[attack]
    counts["goalsFor"] = after.scores[side]
    return counts


def benchmark(candidate, *, sizes=(2, 3), pairs=12, seed=59317, nexto=HOME / "sparring" / "nexto"):
    """Same independent starts for any frozen policy. No kickoffs or retries.

    Each pair is a central or wide attack, first against Blue then Orange.
    Results stop at first goal or six seconds. The per-start string uses
    A for conceded, F for scored and - for held. Pressure is the fraction
    of actual playing time the ball spent in Norm's defensive third.
    """
    sizes = tuple(sizes)
    if (not sizes or any(type(s) is not int or s not in (2, 3) for s in sizes)
            or type(pairs) is not int or pairs < 1 or type(seed) is not int):
        raise ValueError("Use 2v2 or 3v3, positive whole pairs and an integer seed.")
    make = _factory(candidate)
    rows = []
    for size in sizes:
        totals, outcomes = Counter(), []
        for index in range(pairs):
            key = f"defense-probe-v1/{seed}/{size}/{index}"
            for side in (0, 1):
                sim = _start(size, key, side, index % 2)
                c = _trial(sim, size, side, make(), nexto)
                totals.update(c)
                outcomes.append("A" if c["goalsAgainst"] else "F" if c["goalsFor"] else "-")
        rows.append(dict(size=size, pairs=pairs, games=2*pairs, seconds=6,
                         goalsAgainst=totals["goalsAgainst"], goalsFor=totals["goalsFor"],
                         attackFirst=totals["attackFirst"], shotsAgainst=totals["shotsAgainst"],
                         saves=totals["saves"], pressureSeconds=round(totals["pressure"]/60, 2),
                         pressureRate=round(totals["pressure"]/totals["ticks"], 4), outcomes="".join(outcomes)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=driver_path(ROOT / "exhibition.npz"))
    parser.add_argument("--baseline", type=Path, help="Optional earlier frozen export for identical starts")
    parser.add_argument("--sizes", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=59317)
    args = parser.parse_args()
    torch.set_num_threads(1)
    options = dict(sizes=args.sizes, pairs=args.pairs, seed=args.seed)
    generation, model = load_approved(args.export)
    if args.baseline:
        earlier, baseline = load_approved(args.baseline)
    report = dict(generation=generation, seed=args.seed, rows=benchmark(model, **options))
    if args.baseline:
        report.update(baselineGeneration=earlier, baseline=benchmark(baseline, **options))
    print(json.dumps(report))
