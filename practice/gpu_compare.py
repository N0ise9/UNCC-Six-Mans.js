"""Run identical controlled kickoffs in RocketSim and RocketGPU.

These are short trajectory diagnostics. A car can hit a different pad or
miss the ball after a small departure. Report touch timing separately.
"""
from dataclasses import astuple
import json
import math
from statistics import median

import torch

from arena import Controls
from gpu_fields import Fields
from simulation import Simulation, rs


def _copy(cars, seed, ball):
    """Align the observable kickoff state. Wheel solver caches are engine-specific."""
    sim = Simulation(seed, 1)
    sim.reset("kickoff")
    sim.brake_slots = (0, 1)
    # RocketSim otherwise starts at resting height, 0.4 uu above RocketGPU.
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(*ball[:3]), vel=rs.Vec(*ball[3:6]),
                                          ang_vel=rs.Vec(*ball[6:9])))
    for car, row in zip(sim._cars, cars):
        forward = rs.Vec(*row[9:12])
        up = rs.Vec(*row[12:15])
        # Settled cars already have nonzero pitch. Preserve a right-handed
        # basis instead of inferring a shortened horizontal right vector.
        x, y, z = row[9:12]
        u, v, w = row[12:15]
        right = rs.Vec(v*z-w*y, w*x-u*z, u*y-v*x)
        car.set_state(rs.CarState(pos=rs.Vec(*row[:3]), vel=rs.Vec(*row[3:6]),
                                  ang_vel=rs.Vec(*row[6:9]), boost=row[15],
                                  rot_mat=rs.RotMat(forward, right, up),
                                  is_on_ground=bool(row[16]), wheels_with_contact=(bool(row[16]),) * 4))
    sim._observe()
    return sim


def _actions(kind, i):
    if kind == "drive":
        return Controls(1., boost=True)
    if kind == "brake":
        return Controls(1. if i < 8 else -.37)
    if kind == "turn":
        return Controls(1., .25, handbrake=i >= 8)
    if kind == "aerial":
        return Controls(1., pitch=-.4, yaw=.15, roll=.25, jump=3 <= i < 6, boost=True)
    if kind == "flip":
        return Controls(1., pitch=-1. if i == 7 else 0., jump=i in (4, 5, 7), boost=i < 8)
    if kind == "jump":
        return Controls(jump=3 <= i < 6)
    raise ValueError(kind)


def _angle(a, b):
    return math.degrees(math.acos(max(-1., min(1., sum(x*y for x, y in zip(a, b))
                                               / (math.hypot(*a) * math.hypot(*b))))))


def compare(seed=601):
    # Keep the original five maneuvers on their original seeded fields.
    schedule = ("drive", "brake", "turn", "aerial", "flip")*8 + ("jump",)*8
    slots = {key: [i for i, kind in enumerate(schedule) if key == kind] for key in dict.fromkeys(schedule)}
    n = len(schedule)
    with torch.cuda.stream(torch.cuda.Stream()), Fields(n, 1, seed) as f:
        sims = [_copy(row, seed+i, ball) for i, (row, ball) in enumerate(zip(f.cars.tolist(), f.ball.tolist()))]
        result = {key: {} for key in slots}
        cpu_hits, gpu_hits = {}, {}
        for i in range(45):
            actions = [_actions(kind, i) for kind in schedule]
            for k, (sim, action) in enumerate(zip(sims, actions)):
                sim.step_neural(action, Controls(), refine=lambda *_: (action, Controls()))
                if sim.frame(0).touched:
                    cpu_hits.setdefault(k, i)
            f.step(f.cars.new_tensor([(astuple(a), astuple(Controls())) for a in actions]))
            for k, touch in enumerate(f.touched[:, 0].tolist()):
                if touch:
                    gpu_hits.setdefault(k, i)
            if i in (2, 3, 7, 14, 17, 29, 44):
                cars = f.cars[:, 0].tolist()
                for key, indices in slots.items():
                    states = [(cars[k], sims[k]._cars[0].get_state()) for k in indices]
                    errors = [math.dist(row[:3], car.pos.as_tuple()) for row, car in states]
                    result[key][f"{i+1}Decisions"] = dict(
                        medianError=median(errors), maxError=max(errors),
                        maxVelocityError=max(math.dist(row[3:6], car.vel.as_tuple()) for row, car in states),
                        maxForwardDegrees=max(_angle(row[9:12], car.rot_mat.forward.as_tuple()) for row, car in states),
                        maxUpDegrees=max(_angle(row[12:15], car.rot_mat.up.as_tuple()) for row, car in states),
                        groundDisagreements=sum(bool(row[16]) != car.is_on_ground for row, car in states),
                        flipDisagreements=sum(bool(row[17]) != car.has_flip_or_jump() for row, car in states))
        result["driveHits"] = dict(cpu=0, gpu=0, withinOneDecision=0)
        for k in slots["drive"]:
            hits = result["driveHits"]
            hits["cpu"] += k in cpu_hits
            hits["gpu"] += k in gpu_hits
            hits["withinOneDecision"] += abs(cpu_hits.get(k, -10)-gpu_hits.get(k, -20)) <= 1
    result["shots"] = shots()
    return result


def shots():
    """Matched shots with an early and a late burn. Keep misses in the report."""
    # Fixed seed gives two center spawns. Other starts are not shots on goal.
    with torch.cuda.stream(torch.cuda.Stream()), Fields(8, 1, 601) as f:
        centered = [i for i, car in enumerate(f.cars[:, 0].tolist()) if abs(car[0]) < 1.]
        if len(centered) != 2:
            raise RuntimeError("Shot probe requires two center kickoffs")
        sims = [_copy(f.cars[i].tolist(), 601+i, f.ball[i].tolist()) for i in centered]
        inputs = f.cars.new_zeros((8, 2, 8))
        inputs[:, :, 0] = 1.
        inputs[:, 1, 1] = 1.
        results = [dict(boostStart=i, cpuTouch=None, gpuTouch=None, cpuGoal=None, gpuGoal=None)
                   for i in (20, 44)]
        for tick in range(90):
            for index, sim, row in zip(centered, sims, results):
                if tick == row["boostStart"]:
                    inputs[index, 0, 6] = 1.
                if row["cpuGoal"] is None:
                    cmd = Controls(1., boost=tick >= row["boostStart"]), Controls(1., steer=1.)
                    goal = sim.step_neural(*cmd, refine=lambda *_: cmd)
                    if sim.frame(0).touched and row["cpuTouch"] is None:
                        row["cpuTouch"] = tick+1
                    if goal:
                        row["cpuGoal"] = tick+1
                        row["cpuScore"] = sim.frame(0).scores
            f.step(inputs)
            hits, scores = f.touched.tolist(), f.scores.tolist()
            for index, row in zip(centered, results):
                if hits[index][0] and row["gpuTouch"] is None:
                    row["gpuTouch"] = tick+1
                if any(scores[index]) and row["gpuGoal"] is None:
                    row["gpuGoal"] = tick+1
                    row["gpuScore"] = tuple(scores[index])
        # A kickoff must preserve the score but clear contact. A fresh
        # match must additionally zero the scoreboard and restore every pad.
        before = f.scores.clone()
        seeds = torch.arange(8, device=f.device)
        reset = torch.ones(8, dtype=torch.uint8, device=f.device)
        f.reset(reset, seeds)
        preserved = torch.equal(before, f.scores) and not f.touched.any().item()
        f.reset(reset.fill_(2), seeds)
        cleared = not (f.scores.any() | f.pads.any() | f.touched.any()).item()
        return dict(attempts=results, kickoffPreserved=preserved, newMatchCleared=cleared)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(compare(), indent=2))
