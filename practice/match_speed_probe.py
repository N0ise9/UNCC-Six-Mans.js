"""Read-only, paired open-play pace and boost benchmark against full Nexto.

Run python -B match_speed_probe.py --baseline 34817c7 --sizes 2 3
Speed is in game units per second. Percentages use live car ticks at 120 Hz.
An away dodge is a real flip impulse over 1,000 units from the ball. Only
Norm exposes travel intent, so Nexto has no travel-specific counters.
"""
import argparse
from collections import Counter
import json
from math import dist, hypot

from match_attack_probe import BASELINE, OPEN, baseline_team, scenarios
from match_live import load
from match_rollout import MatchTeam, MOTOR_HZ, reset
from neural_sparring import NextoTeam
from policy import HOME
from simulation import Simulation, rs


class CarStats:
    """Detect native jump and flip edges independently of button presses."""
    def __init__(self, state):
        self.jumped, self.flipped = state.has_jumped, state.has_flipped
        self.travel = None

    def observe(self, state, ball, counts, sequence=None):
        if state.is_demoed:
            self.travel = None
        else:
            counts["ticks"] += 1
            counts["speed"] += hypot(*state.vel.as_tuple())
            counts["supersonic"] += int(state.is_supersonic)
            counts["boost"] += state.boost
            counts["empty"] += int(state.boost < 1.)
            counts["boosting"] += int(state.boosting_time > 0.)
            # The archived Travel class and current class have different
            # identities. Match by module, then track the precise instance.
            if state.has_jumped and not self.jumped and type(sequence).__module__ == "match_travel":
                counts["travelLaunches"] += 1
                self.travel = sequence
            if sequence is not self.travel or not state.has_jumped:
                self.travel = None
            if state.has_flipped and not self.flipped:
                counts["dodges"] += 1
                if dist(state.pos.as_tuple(), ball) > 1000.:
                    counts["awayDodges"] += 1
                if self.travel is not None:
                    counts["travelImpulses"] += 1
                    self.travel = None
        self.jumped, self.flipped = state.has_jumped, state.has_flipped


def _pickup(arena, car, boost_pad, data):
    data[int(car.team)]["largePickups" if boost_pad.is_big else "smallPickups"] += 1


def play(case, team, home=HOME):
    if case.start not in OPEN:
        raise ValueError("Open-play starts required")
    side, n = case.side, 2*case.size
    sim = Simulation(case.seed, case.size, reference=True, stable_pickups=True)
    if not sim.stable_pickups:
        raise RuntimeError("Cannot verify matched boost pickup order")
    reset(sim, case.start)
    sim.brake_slots = tuple(range(side, n, 2))
    rival = NextoTeam(home/"sparring"/"nexto", sim, range(1-side, n, 2))
    players = [CarStats(c.get_state()) for c in sim._cars]
    totals = (Counter(), Counter())
    sim._arena.set_boost_pickup_callback(_pickup, totals)
    commands = [None]*n

    def observe(ball):
        for i, car in enumerate(sim._cars):
            sequence = team.seats[i//2].motor.sequence if i % 2 == side else None
            players[i].observe(car.get_state(), ball, totals[i % 2], sequence)

    def refine(_, frames):
        # Observe the tick that just ran, before the next decision can
        # cancel the sequence. The final tick is sampled after step_neural.
        observe(frames[0].ball)
        team.correct(frames, side, commands)
        return commands

    for tick in range(case.seconds*MOTOR_HZ):
        frames = [sim.neural_frame(i, case.seconds-tick/MOTOR_HZ) for i in range(n)]
        commands[side::2] = team(frames[side::2], tick == 0)
        commands[1-side::2] = rival(frames[1-side::2], tick == 0)
        goal = sim.step_neural(*commands, refine=refine)
        observe(sim.frame(0).ball)
        for i in range(n):
            totals[i % 2]["touches"] += int(sim.frame(i).touched)
        if goal:
            break
    scores = sim.frame(0).scores
    for i, c in enumerate(totals):
        c.update(windows=1, goalsFor=scores[i], goalsAgainst=scores[1-i])
    return totals[side], totals[1-side]


def summary(c, norm):
    keys = ("windows", "goalsFor", "goalsAgainst", "touches", "smallPickups", "largePickups",
            "dodges", "awayDodges")
    if norm:
        keys += ("travelLaunches", "travelImpulses")
    samples = c["ticks"]
    return dict(**{key: c[key] for key in keys}, carSeconds=round(samples/120., 2),
                meanSpeed=round(c["speed"]/samples, 1), meanBoost=round(c["boost"]/samples, 1),
                **{key+"Pct": round(100*c[key]/samples, 2) for key in ("empty", "boosting", "supersonic")})


def evaluate(cases, weights, factory=MatchTeam, *, home=HOME):
    groups = {}
    for case in cases:
        rows = play(case, factory(home, weights), home)
        for mode in ("all", f"{case.size}v{case.size}"):
            norm, nexto = groups.setdefault(mode, (Counter(), Counter()))
            norm.update(rows[0])
            nexto.update(rows[1])
    return {mode: dict(norm=summary(a, True), nexto=summary(b, False)) for mode, (a, b) in groups.items()}


def benchmark(cases, baseline=False, *, home=HOME):
    cases = tuple(cases)
    generation, weights = load(home)
    for w in weights:
        w.setflags(write=False)
    report = dict(generation=generation)
    if baseline:
        with baseline_team() as original:
            report[BASELINE] = evaluate(cases, weights, original, home=home)
    report["current"] = evaluate(cases, weights, home=home)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="?", const=BASELINE, choices=(BASELINE,))
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--sizes", nargs="+", type=int, choices=(1, 2, 3), default=(1, 2, 3))
    parser.add_argument("--seed", type=int, default=934721)
    parser.add_argument("--seconds", type=int, default=6)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    batch = scenarios(args.rounds, args.sizes, args.seed, args.seconds, "open")
    print(json.dumps(dict(settings=vars(args), **benchmark(batch, args.baseline))))
