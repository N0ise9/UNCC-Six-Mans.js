"""Causal, team-relative field information for the neural controller."""
from functools import lru_cache
from math import cos, dist, sin

import numpy as np

from neural_intercept import HORIZON, _flight, intercepts
from neural_pressure import read_play


TIMES = (.4, .9, 1.6, 2.6)
PAD_COUNT = 34
WIDTH = 1 + 4 * PAD_COUNT + 7 * len(TIMES) + 6 * 8 + 15


@lru_cache(maxsize=32)
def _pads(pads, d):
    # Canonical order for blue and orange regardless of simulator enumeration.
    # An unobserved slot is all zeros. A small pad has a negative size flag.
    values = []
    for x, y, large, cooldown in sorted(pads, key=lambda p: (d*p[1], d*p[0]))[:PAD_COUNT]:
        values.extend((d*x/4096, d*y/5120, 1. if large else -1., min(1., max(0., cooldown/10))))
    return tuple(values) + (0.,) * (4*PAD_COUNT - len(values))


@lru_cache(maxsize=32)
def _ball(ball, velocity, prediction, d):
    # An unopposed flight is just one possibility. Stop at the goal line.
    rows = []
    index = 0
    for t, (x, y, z), (vx, vy, vz) in _flight(ball, velocity, prediction):
        if t >= TIMES[index] - 1e-6:
            rows.extend((1., d*x/4096, d*y/5200, z/2050, d*vx/6000, d*vy/6000, vz/6000))
            index += 1
            if index == len(TIMES):
                break
    return tuple(rows) + (0.,) * (7*(len(TIMES)-index))


def features(frame):
    """Sample only this observation. No action, training goal or future event."""
    me, d = frame.me, frame.me.direction
    hits = intercepts(frame)
    read = read_play(frame, hits)
    values = [1., *_pads(frame.pads, d), *_ball(frame.ball, frame.velocity, frame.prediction, d)]
    # Align the six intercepts with the ordinary car slots, including missing
    # or demolished cars. A valid car may have no reachable point in 3 s.
    def car(c):
        h = hits.get(c.id)
        if h is None:
            return (0.,)*8
        x, y, z = h.point
        dx, dy = x-c.pos[0], y-c.pos[1]
        gap = max(1., dist(c.pos, h.point))
        closing = (dx*c.vel[0] + dy*c.vel[1] + (z-c.pos[2])*c.vel[2])/gap
        facing = ((dx*cos(c.yaw) + dy*sin(c.yaw))*cos(c.pitch) + (z-c.pos[2])*sin(c.pitch))/gap
        return (1., h.time/HORIZON, h.time < HORIZON, d*x/4096, d*y/5200, z/2050,
                closing/2300, facing)
    values.extend(car(me))
    for team, slots in ((me.team, 2), (1-me.team, 3)):
        others = sorted((c for c in frame.others if c.team == team), key=lambda c: dist(c.pos, me.pos))
        for c in others[:slots]:
            values.extend(car(c))
        values.extend((0.,) * (8 * max(0, slots-len(others))))
    # Predicted pressure, central cover and three possible post-contact paths.
    x, y, _ = read.cover or (0., 0., 0.)
    values.extend((read.time/HORIZON, read.margin/HORIZON, read.danger, read.cover is not None,
                   d*x/4096, d*y/5200))
    for vx, vy, vz in read.paths:
        values.extend((d*vx/6000, d*vy/6000, vz/6000))
    values.extend((0.,) * (9 - 3*len(read.paths)))
    return np.asarray(values, dtype=np.float32)


def contact_targets(events, horizon=30):
    """Label the first observed contact within two seconds for each learner.

    0 means a complete window without a touch. -1 is an ignored boundary or
    censored tail. Never carry a label through a goal, kickoff or new scene.
    """
    events = np.asarray(events, dtype=np.int64)
    targets = np.full_like(events, -1)
    for seat in range(events.shape[1]):
        next_event, distance = -1, 0
        for i in reversed(range(len(events))):
            code = events[i, seat]
            if code:
                next_event, distance = code, 0
            else:
                distance += 1
            targets[i, seat] = 0 if distance >= horizon else next_event
    return targets.ravel()
