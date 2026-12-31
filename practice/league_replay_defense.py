"""Find actionable shots, pre-shot pressure and saves in legal replay resets."""
from bisect import bisect_right
from math import atan2, cos, hypot, sin
from operator import itemgetter

import numpy as np

from arena import Car
from match_guard import _path, _predictor, intercept


def _cars(row, team):
    mode = int(row[1])
    cars = row[16:].reshape(-1, 21)
    for seat in range(team*mode, (team+1)*mode):
        c = cars[seat].tolist()
        x, y, z, w = c[6:10]
        yaw = atan2(2*(x*y+z*w), 1-2*(y*y+z*z))
        yield Car(seat, team, tuple(c[:3]), tuple(c[3:6]), yaw, c[13])


def _meeting(car, path):
    """Find a reachable contact, even when an earlier near miss costs less."""
    # Reject distant teammates before solving turns and contact heights.
    x, y, _ = car.pos
    if not any(hypot(p[0]-x, p[1]-y) <= 2300.*t+105. for t, p, _ in path[1:]):
        return None
    while len(path) > 1:
        cost, miss, hit = intercept(car, path)
        if miss <= 105.:
            return miss, hit
        # The guard includes urgency in its cost and may prefer a near miss
        # over an attainable hit one tick later. Any reachable point would
        # have cost 85*t or less by the end of this path.
        if cost > 85.*path[-1][0]:
            return None
        path = path[bisect_right(path, hit.time, key=itemgetter(0))-1:]


def _block(row, team, path):
    best = None
    for car in _cars(row, team):
        # match_guard also returns nearest misses. Never label a desperate
        # miss or a meeting at/behind the scoring plane as a reachable block.
        block = _meeting(car, path)
        if block and block[1].time < path[-1][0]-1./30:
            rank = block[1].time, block[0], car.id
            if best is None or rank < best:
                best = rank
    return best[-1] if best else None


def _defender(row):
    """Choose the first defender able to meet the unchallenged shot in field."""
    team = int(row[11] > 0.)
    ball = row[7:16].tolist()
    path = _path(tuple(ball[:3]), tuple(ball[3:6]), tuple(ball[6:]), 1-2*team)
    # A fresh 200 ms action must have time to matter, and the whole shot
    # must be testable inside the planner's two-second simulation.
    if path and .35 <= path[-1][0] <= 2.:
        return _block(row, team, path)


def _linked(frames, legal):
    """Exclude disconnected packets, respawns, clock cuts and score changes."""
    i = legal[legal > 0]
    dt = frames[i, 0]-frames[i-1, 0]
    linked = ((dt > 0.) & (dt <= .055) & (frames[i, 2] == frames[i-1, 2])
              & (frames[i, 4:7] == frames[i-1, 4:7]).all(1))
    return i[linked]


def threats(frames, legal, *, limit):
    """Read native positions in time order, including brief block windows.

    The reader drops demolished intervals and marks respawn/teleport cuts.
    Require a preceding packet in this segment. No future packet, recorded
    control, or eventual score selects a threat or determines its outcome.
    """
    return [(i, actor) for i, actor, _ in plays(frames, legal, limit=limit, chances=0, seed=0)]


def _chance(row):
    """Find an imminent, reachable strike and, when possible, a covering rival.

    Do not mine easy 'finishes' on shots that go in untouched. A potential
    lane down the middle only establishes whether the rival can intervene.
    Neither the hypothetical strike nor its target enters the simulator.
    """
    team = int(row[8] < 0.)
    d = 1-2*team
    rs, predictor = _predictor()
    ball = row[7:16].tolist()
    state = rs.BallState(pos=rs.Vec(*ball[:3]), vel=rs.Vec(*ball[3:6]), ang_vel=rs.Vec(*ball[6:]))
    predicted = predictor.get_ball_prediction(state, 1000, 61, 4)
    line = rs.RLConst.SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y+rs.RLConst.BALL_COLLISION_RADIUS_SOCCAR
    if any(abs(sample.pos.y) >= line for sample in predicted):
        return None
    path = tuple((i/30., s.pos.as_tuple(), s.vel.as_tuple()) for i, s in enumerate(predicted[:23]))
    best = None
    for car in _cars(row, team):
        meeting = _meeting(car, path)
        if not meeting:
            continue
        _, hit = meeting
        x, y, z = hit.point
        dx, dy = x-car.pos[0], y-car.pos[1]
        gap = hypot(dx, dy)
        gx, gy = -x, line*d-y
        distance = hypot(gx, gy)
        # Leave a meaningful steering window. Require a facing approach
        # from behind the ball with a scoring angle and time for the shot.
        if (hit.time < .10 or z > 360. or gap < 100. or gy*d < 250. or dy*d < 0.
                or dx*cos(car.yaw)+dy*sin(car.yaw) < .55*gap
                or dx*gx+dy*gy < .50*gap*distance or hit.time+distance/2300. > 2.):
            continue
        if best is None or hit.time < best[0].time:
            best = hit, gx, gy, distance
    if best is None:
        return None
    hit, gx, gy, distance = best
    # Interception may happen on approach, at contact, or in the shooting lane.
    steps = max(2, round(distance/2300.*30.))
    x, y, z = hit.point
    velocity = tuple(v*2300./distance for v in (gx, gy, 120.-z))
    lane = tuple((hit.time+i*distance/(2300.*steps),
                  (x+gx*i/steps, y+gy*i/steps, z+(120.-z)*i/steps), velocity)
                 for i in range(1, steps+1))
    return hit.car.id, _block(row, 1-team, path[:round(hit.time*30)+1]+lane)


def plays(frames, legal, *, limit, chances, seed):
    """Mine at most one seat per play, without observing a future result.

    Select in time order so that a later shot never disqualifies an earlier
    attacking decision. Alternate which side acts on contested chances.
    """
    i = _linked(frames, legal)
    if not len(i):
        return []
    # Broad prefilter only. RocketSim checks spin, bounces and the actual
    # goal mouth before any comparison is added to the batch.
    vy = frames[i, 11]
    near = 5213.-np.sign(vy)*frames[i, 8] <= np.abs(vy)*2.1
    setup = np.zeros_like(near)
    if chances:
        # Only project full trajectories for plausible attacking approaches.
        cars = frames[i, 16:].reshape(len(i), -1, 21)
        y = frames[i, 8]
        forward = y[:, None]*np.where(np.arange(cars.shape[1]) < cars.shape[1]//2, 1., -1.)
        gap = np.linalg.norm(frames[i, None, 7:10]-cars[..., :3], axis=-1)
        setup = ((forward >= 1050.) & (gap < 1900.)).any(1) & (frames[i, 9] < 680.)
    next_time = check = project = -np.inf
    selected = []
    defense = attack = pressure = 0
    # Validation samples every fourth replay. Seed parity would otherwise
    # always assign the same role to a match's only available chance.
    prefer_pressure = np.random.default_rng(seed).integers(2)
    for k in np.flatnonzero(near | setup):
        if defense >= limit and attack+pressure >= chances:
            break
        origin = int(i[k])
        row = frames[origin]
        if row[0] < next_time:
            continue
        if defense < limit and near[k] and row[0] >= check:
            check = row[0]+1./15
            seat = _defender(row)
            if seat is not None:
                selected.append((origin, seat, "replayDefense"))
                defense += 1
                next_time = row[0]+2.
                continue
        if attack+pressure < chances and setup[k] and row[0] >= project:
            project = row[0]+.1
            opportunity = _chance(row)
            if opportunity is None:
                continue
            shooter, cover = opportunity
            if cover is not None and (pressure < attack or (pressure == attack and prefer_pressure)):
                selected.append((origin, cover, "replayPressure"))
                pressure += 1
            else:
                selected.append((origin, shooter, "replayAttack"))
                attack += 1
            next_time = row[0]+2.
    return selected
