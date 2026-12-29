"""Verify protected kickoff commands at the autonomous driver's decision rate."""
import numpy as np

from arena import Controls
from match_exchange import values
from match_rollout import MOTOR_HZ, MatchTeam
from simulation import Simulation


# Team-relative X, from right to left looking toward the other goal.
SPAWNS = (-2048, -256, 0, 256, 2048)
STEPS = 48


def build(home, reference):
    """Return one zero-padded, absolute eight-control sequence per spawn.

    The actor must reach a stationary ball within three seconds with its
    published float32 controls held for all eight physics ticks. No motor
    corrections, competing touches or commands after contact are included.
    """
    launches = np.zeros((len(SPAWNS), STEPS, 8), dtype=np.float32)
    seen = set()
    idle = Controls()
    # RocketSim selects the spawn. Index by actual geometry, never seed order.
    for seed in range(64):
        sim = Simulation(seed, 1, reference=True, stable_pickups=True)
        sim.reset("kickoff")
        car = sim.frame(0).me
        x = round(car.pos[0]*car.direction)
        if x in seen or x not in SPAWNS:
            continue
        run = launches[SPAWNS.index(x)]
        team = MatchTeam(home, reference)
        for step in range(3*MOTOR_HZ):
            command, = team([sim.neural_frame(0)], step == 0)
            row = run[step]
            row[:] = values(command)
            if (not np.all(np.abs(row[:5]) <= 1.) or
                    not np.all((row[5:] == 0.) | (row[5:] == 1.))):
                raise ValueError(f"Invalid kickoff controls at spawn {x}")
            sim.step_neural(Controls(*map(float, row[:5]), *map(bool, row[5:])), idle)
            end = sim.frame(0)
            if end.touched and end.velocity[1]*car.direction > 0.:
                seen.add(x)
                break
            if not end.kickoff:
                raise ValueError(f"Invalid opening contact at spawn {x}")
        else:
            raise ValueError(f"Protected kickoff missed the ball at spawn {x}")
        if len(seen) == len(SPAWNS):
            return launches
    raise ValueError(f"Missing kickoff spawns: {sorted(set(SPAWNS)-seen)}")
