"""Select defensible, goal-bound threats from legal replay resets."""
from math import atan2

import numpy as np

from arena import Car
from match_guard import _path, intercept


def _defender(row):
    """Choose the first defender able to meet the unchallenged shot in field."""
    team = int(row[11] > 0.)
    mode = int(row[1])
    ball = row[7:16].tolist()
    path = _path(tuple(ball[:3]), tuple(ball[3:6]), tuple(ball[6:]), 1-2*team)
    # A fresh 200 ms action must have time to matter, and the whole shot
    # must be testable inside the planner's two-second simulation.
    if not path or not .35 <= path[-1][0] <= 2.:
        return None
    cars = row[16:].reshape(-1, 21)
    best = None
    for seat in range(team*mode, (team+1)*mode):
        c = cars[seat].tolist()
        x, y, z, w = c[6:10]
        yaw = atan2(2*(x*y+z*w), 1-2*(y*y+z*z))
        car = Car(seat, team, tuple(c[:3]), tuple(c[3:6]), yaw, c[13])
        # match_guard also returns nearest misses. Never label a desperate
        # miss or a meeting at/behind the scoring plane as a reachable block.
        block = intercept(car, path)
        if block and block[1] <= 105. and block[2].time < path[-1][0]-1./30:
            rank = block[2].time, block[1], seat
            if best is None or rank < best:
                best = rank
    return best[-1] if best else None


def threats(frames, legal, *, limit):
    """Read native positions in time order, including brief block windows.

    The reader drops demolished intervals and marks respawn/teleport cuts.
    Require a preceding packet in this segment. No future packet, recorded
    control, or eventual score selects a threat or determines its outcome.
    """
    i = legal[legal > 0]
    dt = frames[i, 0]-frames[i-1, 0]
    linked = ((dt > 0.) & (dt <= .055) & (frames[i, 2] == frames[i-1, 2])
              & (frames[i, 4:7] == frames[i-1, 4:7]).all(1))
    # Broad prefilter only. RocketSim checks spin, bounces and the actual
    # goal mouth before any comparison is added to the batch.
    vy = frames[i, 11]
    near = 5213.-np.sign(vy)*frames[i, 8] <= np.abs(vy)*2.1
    next_time = -np.inf
    selected = []
    for origin in i[linked & near]:
        row = frames[origin]
        if row[0] < next_time:
            continue
        next_time = row[0]+1./15
        seat = _defender(row)
        if seat is not None:
            selected.append((int(origin), seat))
            if len(selected) >= limit:
                break
            # Do not count adjacent packets from the same shot as tests.
            next_time = row[0]+2.
    return selected
