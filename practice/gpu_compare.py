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


def _copy(cars, seed):
    sim = Simulation(seed, 1, reference=True)
    sim.reset("kickoff")
    sim.brake_slots = (0, 1)
    for car, row in zip(sim._cars, cars):
        forward = rs.Vec(*row[9:12])
        up = rs.Vec(*row[12:15])
        right = rs.Vec(-row[10], row[9], 0.)
        car.set_state(rs.CarState(pos=rs.Vec(*row[:3]), vel=rs.Vec(*row[3:6]),
                                  ang_vel=rs.Vec(*row[6:9]), boost=row[15],
                                  rot_mat=rs.RotMat(forward, right, up),
                                  is_on_ground=True, wheels_with_contact=(True,) * 4))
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
    raise ValueError(kind)


def compare(seed=601):
    cases = ("drive", "brake", "turn", "aerial", "flip")
    n = len(cases)*8
    with torch.cuda.stream(torch.cuda.Stream()), Fields(n, 1, seed) as f:
        sims = [_copy(row, seed+i) for i, row in enumerate(f.cars.tolist())]
        result = {key: {} for key in cases}
        cpu_hits, gpu_hits = {}, {}
        for i in range(45):
            actions = [_actions(cases[k % len(cases)], i) for k in range(n)]
            for k, (sim, action) in enumerate(zip(sims, actions)):
                sim.step_neural(action, Controls(), refine=lambda *_: (action, Controls()))
                if not sim.frame(0).kickoff:
                    cpu_hits.setdefault(k, i)
            f.step(f.cars.new_tensor([(astuple(a), astuple(Controls())) for a in actions]))
            for k, touch in enumerate(f.touched[:, 0].tolist()):
                if touch:
                    gpu_hits.setdefault(k, i)
            if i in (7, 14, 29, 44):
                cars = f.cars[:, 0].tolist()
                for offset, key in enumerate(cases):
                    errors = [math.dist(cars[k][:3], sims[k].frame(0).me.pos)
                              for k in range(offset, n, len(cases))]
                    result[key][f"{i+1}Decisions"] = dict(medianError=median(errors), maxError=max(errors))
        result["driveHits"] = dict(cpu=0, gpu=0, withinOneDecision=0)
        for k in range(0, n, len(cases)):
            hits = result["driveHits"]
            hits["cpu"] += k in cpu_hits
            hits["gpu"] += k in gpu_hits
            hits["withinOneDecision"] += abs(cpu_hits.get(k, -10)-gpu_hits.get(k, -20)) <= 1
        return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(compare(), indent=2))
