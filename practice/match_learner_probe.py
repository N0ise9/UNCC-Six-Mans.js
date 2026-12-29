"""Compare three frozen drivers on identical open-play starts against full Nexto.

Run python -B match_learner_probe.py --sizes 1 2 3 --seconds 6
Each window ends on the first goal or timeout. The 15 Hz input comparison
uses the reference command on the learner's own observations. Car speed,
boost and dodge measurements use RocketSim's resulting 120 Hz motion.
Better, tied and worse compare goal difference on each matched start.
The two colors share a seed, so the windows are not independent samples.
"""
import argparse
from collections import Counter
import json
from time import sleep

from match_attack_probe import Attacks, METRICS, OPEN, scenarios
from match_speed_probe import CarStats, _pickup, summary
from arena import Controls
import match_freedom
from match_controls import lineup
from match_free_play import Adapter, _values
from match_live import load
from match_policy import goal_lane
from match_rollout import MatchTeam, MOTOR_HZ, reset
from match_rotation import Rotation
from neural_sparring import NextoTeam
from policy import HOME
from simulation import Simulation


def drivers(home):
    """Read one publication, ignoring the LAN selection and refusing fallback."""
    for attempt in range(3):
        generation, standard = load(home)
        publication = {}
        version, reference, actor, mode, updates, foundation = lineup(
            home, generation, standard, mode="learner", publication=publication)
        paired = version == generation or publication == dict(generation=generation, driver=version)
        if paired and mode == "learner" and actor is not None:
            return (dict(generation=version, foundationGeneration=foundation, controlUpdates=updates),
                    dict(learner=(reference, actor), protected=(reference, None), standard=(standard, None)))
        if attempt < 2:
            sleep(.1)  # The two immutable exports are published individually.
    raise RuntimeError("A matching learner and protected snapshot is required. Refusing a fallback comparison.")


def _changes(counts, proposal, action):
    counts["decisions"] += 1
    counts["changed"] += int(action != proposal)
    a, b = _values(proposal), _values(action)
    for i, key in enumerate(("throttle", "steer", "pitch", "yaw", "roll")):
        counts[key] += abs(a[i]-b[i])
    for i, key in enumerate(("jumpChanges", "boostChanges", "handbrakeChanges"), 5):
        counts[key] += int(a[i] != b[i])


def play(case, weights, actor=None, *, home=HOME):
    if case.start not in OPEN:
        raise ValueError("Expected an open-play start")
    side, n = case.side, 2*case.size
    sim = Simulation(case.seed, case.size, reference=True, stable_pickups=True)
    if not sim.stable_pickups:
        raise RuntimeError("Cannot verify matched boost pickup order")
    reset(sim, case.start)
    slots = range(side, n, 2)
    sim.brake_slots = tuple(slots)
    absolute = isinstance(actor, match_freedom.Direct)
    reference = None if absolute else MatchTeam(home, weights)
    opponent = NextoTeam(home/"sparring"/"nexto", sim, range(1-side, n, 2))
    direct = [Adapter(actor, None, home=home, foundation=weights) for _ in slots] if actor is not None else []
    rotation = Rotation()
    players = [CarStats(car.get_state()) for car in sim._cars]
    contests = (Attacks(0), Attacks(1))
    pace = (Counter(), Counter())
    sim._arena.set_boost_pickup_callback(_pickup, pace)
    commands = [None]*n

    def observe(ball):
        for i, car in enumerate(sim._cars):
            players[i].observe(car.get_state(), ball, pace[i % 2])

    def refine(_, frames):
        observe(frames[0].ball)
        if reference is not None:
            reference.correct(frames, side, commands)
            for slot, driver in zip(slots, direct):
                commands[slot] = driver.refine(frames[slot], commands[slot])
        return commands

    for tick in range(case.seconds*MOTOR_HZ):
        frames = [sim.neural_frame(i, case.seconds-tick/MOTOR_HZ) for i in range(n)]
        ours = frames[side::2]
        if reference is not None:
            commands[side::2] = reference(ours, tick == 0)
        commands[1-side::2] = opponent(frames[1-side::2], tick == 0)
        keys = [s.key for s in reference.seats] if reference is not None else [None]*case.size
        # The reference may hold a tactic across motor steps. The direct
        # driver sees current assignments on every step, just as in training.
        if direct:
            roles = {}
            if case.size > 1:
                from match_forecast import forecast
                view = forecast(ours[0]) if absolute else ours[0]
                roles, _ = rotation.observe(view, goal_lane(view, 1-side), Counter())
            for i, slot in enumerate(slots):
                f, proposal = frames[slot], None if absolute else commands[slot]
                commands[slot], _ = direct[i].step(f, roles.get(f.me.id), proposal, key=keys[i])
                if proposal is not None:
                    _changes(pace[side], proposal, commands[slot])
        goal = sim.step_neural(*commands, refine=refine)
        # Feed the actual last command to the next observation, including
        # fractional braking pulses and windows shortened by an early goal.
        for slot, driver in zip(slots, direct):
            driver.executed(Controls(*_values(sim._cars[slot].get_controls())))
        after = [sim.frame(i) for i in range(n)]
        observe(after[0].ball)
        contests[side].step(frames, after, keys, tick)
        contests[1-side].step(frames, after, ["play"]*case.size, tick)
        if goal:
            break
    for i, stats in enumerate(contests):
        row = stats.finish(after[0].scores)
        # Attack ticks count motor steps, pace ticks count physical car samples.
        row["motorTicks"] = row.pop("ticks")
        pace[i].update(row)
    return pace[side], pace[1-side]


def _report(counts):
    stats = summary(counts, False)
    stats.update({k: int(counts[k]) for k in (*METRICS, "saves", "ownGoalTouches")})
    stats["attackHalfPct"] = round(100*counts["attackTicks"]/counts["motorTicks"], 2)
    if n := counts["decisions"]:
        stats["vsProposal"] = dict(
            decisions=n, changed=counts["changed"],
            **{k: counts[k] for k in ("jumpChanges", "boostChanges", "handbrakeChanges")},
            meanAbsoluteDelta={k: round(counts[k]/n, 6) for k in ("throttle", "steer", "pitch", "yaw", "roll")})
    return stats


def benchmark(cases, *, home=HOME):
    settings, variants = drivers(home)
    groups = {}
    for case in cases:
        results = {key: play(case, weights, actor, home=home) for key, (weights, actor) in variants.items()}
        for name in ("all", f"{case.size}v{case.size}"):
            totals, paired = groups.setdefault(name, ({}, {}))
            for key, (us, rival) in results.items():
                a, b = totals.setdefault(key, (Counter(), Counter()))
                a.update(us)
                b.update(rival)
                if key != "learner":
                    candidate = results["learner"][0]
                    delta = ((candidate["goalsFor"]-candidate["goalsAgainst"])
                             - (us["goalsFor"]-us["goalsAgainst"]))
                    paired.setdefault(key, Counter()).update(
                        better=int(delta > 0), tied=int(delta == 0), worse=int(delta < 0),
                        goalDifferenceChange=delta, shotChange=candidate["shots"]-us["shots"])
    if not groups:
        raise ValueError("No matched starts")
    for name, (totals, paired) in groups.items():
        settings[name] = dict(learnerVs=paired)
        for key, (us, rival) in totals.items():
            settings[name][key] = dict(norm=_report(us), nexto=_report(rival))
    return settings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--sizes", nargs="+", type=int, choices=(1, 2, 3), default=(1, 2, 3))
    parser.add_argument("--seed", type=int, default=934721)
    parser.add_argument("--starts", nargs="+", choices=OPEN, default=OPEN)
    parser.add_argument("--seconds", type=int, default=6)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    batch = scenarios(args.rounds, args.sizes, args.seed, args.seconds, "open")
    print(json.dumps(dict(settings=vars(args), **benchmark(c for c in batch if c.start in args.starts))))
