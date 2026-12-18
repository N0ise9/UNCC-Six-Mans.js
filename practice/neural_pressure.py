"""Short-horizon pressure estimates shared by replays, RocketSim and LAN.

These are observations and suggested actions, never overrides of neural controls.
Use only the current frame. A car's heading and its momentum can disagree.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import cos, hypot, sin

from neural_intercept import HORIZON, intercepts


@dataclass(frozen=True, slots=True)
class Plan:
    rival: int
    risk: float
    steer: int
    throttle: int
    boost: bool
    gain: float
    safe: bool


def _read(car, ball, velocity, race):
    """Signed closure, nose alignment, feasible intercept time and projected miss."""
    if car.demolished:
        return (0., 0., 0., 0.)
    hit = race[car.id]
    if hit.cues is not None:
        return hit.cues
    x, y, z = ball
    dx, dy, dz = x - car.pos[0], y - car.pos[1], z - car.pos[2]
    vx, vy, vz = car.vel[0] - velocity[0], car.vel[1] - velocity[1], car.vel[2] - velocity[2]
    gap = max(1., hypot(dx, dy, dz))
    dot = dx * vx + dy * vy + dz * vz
    nose = (cos(car.pitch) * (cos(car.yaw) * dx + sin(car.yaw) * dy) + sin(car.pitch) * dz) / gap
    # Separate a fast crossing challenge from a car receding along the same line.
    t = min(1.5, max(0., dot / max(1., vx * vx + vy * vy + vz * vz)))
    bz = max(93., z + t * (velocity[2] - 325 * t))
    cz = car.pos[2] if car.grounded else max(17., car.pos[2] + t * (car.vel[2] - 325 * t))
    miss = hypot(dx - t * vx, dy - t * vy, bz - cz)
    return (max(-1., min(1., dot / (4600 * gap))), nose, hit.time / HORIZON,
            min(1., miss / 2200))


@dataclass(frozen=True, slots=True)
class Read:
    first: int | None
    time: float
    margin: float  # Positive when our team has time to act first.
    paths: tuple
    danger: float
    cover: tuple | None


@lru_cache(maxsize=64)
def _paths(hit):
    """Central hit and two possible glancing contacts, in native coordinates.

    The ball keeps tangential velocity. The contact normal depends on approach
    momentum and nose direction. More time to steer allows a wider choice of hits.
    """
    car, t = hit.car, hit.time
    x, y, z = hit.point
    dx, dy = x - car.pos[0], y - car.pos[1]
    gap = max(1., hypot(dx, dy))
    vx, vy, vz = car.vel
    pace = hypot(vx, vy)
    yaw = car.yaw + car.angular[2] * min(t, .25)
    # A car sliding sideways cannot reverse its momentum just by pointing at goal.
    pivot = min(1., t / .75)
    ax = (vx + 320 * cos(yaw)) * (1 - pivot) + (pace + 320) * pivot * dx / gap
    ay = (vy + 320 * sin(yaw)) * (1 - pivot) + (pace + 320) * pivot * dy / gap
    norm = max(1., hypot(ax, ay))
    ax, ay = ax / norm, ay / norm
    bx, by, bz = hit.velocity
    speed = min(2300., pace + min(950., 900 * t + min(30 * car.boost, 800 * t)))
    spread = min(.58, .22 + .32 * t)
    result = []
    for angle in (0., -spread, spread):
        nx = ax * cos(angle) - ay * sin(angle)
        ny = ax * sin(angle) + ay * cos(angle)
        impulse = min(4300., max(0., 1.35 * (speed * cos(angle) - bx * nx - by * ny)))
        ux, uy = bx + nx * impulse, by + ny * impulse
        lift = min(.48, max(-.33, sin(car.pitch) + (z - car.pos[2] - 78) / 1400))
        uz = .52 * bz + .4 * vz + impulse * lift
        scale = max(1., hypot(ux, uy, uz) / 6000)
        result.append((ux / scale, uy / scale, uz / scale))
    return tuple(result)


def read_play(frame, race=None):
    """Predict the first touch. Consider a rival's shot even in a near tie."""
    if race is None:
        race = intercepts(frame)
    ours = theirs = None
    for hit in race.values():
        if hit.time >= HORIZON:
            continue
        if hit.car.team == frame.me.team:
            if ours is None or hit.time < ours.time:
                ours = hit
        elif theirs is None or hit.time < theirs.time:
            theirs = hit
    margin = (theirs.time if theirs else HORIZON) - (ours.time if ours else HORIZON)
    first = (ours if margin >= 0 else theirs)
    if not first:
        return Read(None, HORIZON, 0., (), 0., None)
    close = abs(margin) <= .14 and ours is not None and theirs is not None
    paths = _paths(first)
    winner = None if close else first.car.id
    if not theirs or margin > .14 or frame.kickoff:
        return Read(winner, first.time, margin, paths, 0., None)
    # Check the shot cone, not just the ball's current path. A close race
    # suggests cover, but is never a reason for the first player to yield.
    danger, cover = 0., None
    d = frame.me.direction
    x, y, z = theirs.point
    depth = 5120 + d * y
    for index, (vx, vy, vz) in enumerate(_paths(theirs)):
        if -d * vy < 450 or depth <= 0:
            continue
        flight = depth / (-d * vy)
        tx = x + flight * vx
        if flight > 3 or abs(tx) > 890 or z + flight * (vz - 325 * flight) > 600:
            continue
        score = (1. if index == 0 else .78) / (1. + .28 * (theirs.time + flight))
        if close:
            score *= .6
        if score > danger:
            danger = score
            # Hold a reachable position between the launch and goal line.
            inset = min(750., depth * .35)
            guard_x = tx + (x - tx) * inset / depth
            cover = (min(1250., max(-1250., guard_x)), d * (inset - 5120), 0.)
    return Read(winner, first.time, margin, paths, danger, cover)


def protection(frame, role):
    """Only retreat on a lost race or as the designated covering player."""
    race = intercepts(frame)
    read = read_play(frame, race)
    if not read.cover or read.time > 1.6 or frame.kickoff:
        return None
    if role == "last":
        return read.cover
    if role != "first" or read.margin >= -.16 or read.first is None:
        return None
    # Shadow a beaten challenge. Do not send both the first player and the
    # covering player to the goal line. Close the angle from the field side.
    x, y, _ = race[read.first].point
    gx, gy, _ = read.cover
    depth = hypot(x - gx, y - gy)
    if depth < 700:
        return None
    has_cover = any(car.team == frame.me.team and not car.demolished for car in frame.others)
    fraction = min(.5 if has_cover else .8, (780 if has_cover else 1550) / depth)
    return x + (gx - x) * fraction, y + (gy - y) * fraction, 0.


def _traffic(frame):
    """Project travel and reaction space for each car over the next 0.9 s."""
    # Midpoint samples plus relative segment sweeps catch fast challenges
    # between samples. The nose matters more as time to react increases.
    traffic = []
    for car in frame.others:
        if car.demolished:
            continue
        x, y, z = car.pos
        vx, vy, vz = car.vel
        if hypot(x - frame.ball[0], y - frame.ball[1]) > 4700:
            continue
        speed = hypot(vx, vy)
        on_floor = car.grounded and z < 60
        yaw_rate = max(-3., min(3., car.angular[2]))
        old_x, old_y = x, y
        for t in (.18, .36, .54, .72, .90):
            height = 17 if on_floor else max(17., z + t * (vz - 325 * t))
            turn = yaw_rate * min(.28, t * .5) if on_floor else 0.
            ct, st = cos(turn), sin(turn)
            # Roll and pitch limit the ground steering authority of a landing car.
            grip = max(0., cos(car.pitch) * cos(car.roll)) if on_floor else 0.
            px = x + t * (ct * vx - st * vy)
            py = y + t * (st * vx + ct * vy)
            nose = car.yaw + 2 * turn
            reach = min(2300 - min(speed, 2300), (820 if car.boost > 5 else 520) * t) * t * grip
            traffic.append((car.id, car.team == frame.me.team, t, old_x, old_y, px, py,
                            height, cos(nose), sin(nose), reach, grip))
            old_x, old_y = px, py
    return traffic


def _risk(traffic, path):
    """Worst simultaneous overlap along the carry, including a second defender."""
    risk = crowd = 0.
    rival = None
    for i, (cid, ally, t, x, y, px, py, height, fx, fy, reach, grip) in enumerate(traffic):
        j = i % 5
        ax, ay = path[j]
        bx, by = path[j + 1]
        dx, dy = ax - x, ay - y
        rx, ry = bx - px, by - py
        ux, uy = dx - rx, dy - ry
        frac = max(0., min(1., (dx * ux + dy * uy) / max(1., ux * ux + uy * uy)))
        gap = hypot(dx - frac * ux, dy - frac * uy, max(0., height - 170))
        if ally:
            crowd = max(crowd, 1. - gap / 420)
            continue
        facing = (fx * rx + fy * ry) / max(1., hypot(rx, ry))
        radius = 335 + 95 * t + reach * max(0., facing) + 115 * t * grip
        threat = (1 - gap / radius) * (1 - .32 * t)
        if threat > risk:
            risk, rival = threat, cid
    return risk, rival, crowd


def plan(frame):
    """Compare maintaining pace, easing off, both cuts and a short acceleration.

    This approximation only applies when controlling a low ball on the floor.
    Reject paths that separate the ball from the car or enter the side wall.
    Re-evaluate on the next observation instead of committing to an open-loop turn.
    """
    me = frame.me
    x, y, z = frame.ball
    vx, vy, vz = frame.velocity
    if (frame.kickoff or me.demolished or not me.grounded or me.pos[2] > 45
            or z > 225 or abs(vz) > 430 or abs(y) > 4520):
        return None
    dx, dy = x - me.pos[0], y - me.pos[1]
    if hypot(dx, dy) > 245 or hypot(vx - me.vel[0], vy - me.vel[1]) > 490:
        return None
    fx, fy = cos(me.yaw), sin(me.yaw)
    speed = me.vel[0] * fx + me.vel[1] * fy
    if (speed < 180 or dx * fx + dy * fy < -40 or abs(fx * dy - fy * dx) > 135
            or abs(me.vel[0] * fy - me.vel[1] * fx) > 400):
        return None
    traffic = _traffic(frame)
    times = (.18, .36, .54, .72, .90)
    straight = [(x, y)] + [(x + vx * t, y + vy * t) for t in times]
    risk, rival, _ = _risk(traffic, straight)
    if rival is None or risk < .20:
        return None
    best = risk
    answer = Plan(rival, risk, 0, 1, False, 0., False)
    # Brief steering pulse, then straighten. At high speed limit curvature
    # and avoid boosting the ball away. Cuts begin with its existing momentum.
    high = z > 145
    for steer, throttle, boost in ((-1, 1, False), (1, 1, False), (0, 0, False), (0, 1, True)):
        if boost and (me.boost < 10 or speed > 1500 or high):
            continue
        path = [(x, y)]
        for t in times:
            turn = steer * min(.84, 940 / max(1., speed)) * min(1., t / .63)
            travel = speed * t + (240 if boost else -155 if not throttle else 0.) * t * t
            cx = me.pos[0] + travel * cos(me.yaw + turn)
            cy = me.pos[1] + travel * sin(me.yaw + turn)
            # Contact response lags the wheels. A ball already slipping away
            # cannot instantly be steered back onto a safe path.
            follow = min(1., t / (.54 if high else .38))
            bx = (x + vx * t) * (1 - follow) + (cx + dx) * follow
            by = (y + vy * t) * (1 - follow) + (cy + dy) * follow
            if (hypot(bx - cx, by - cy) > 245 or abs(bx) > 3890 or abs(by) > 4890
                    or abs(bx) + abs(by) > 7800 or (by - y) * me.direction < -130):
                break
            path.append((bx, by))
        if len(path) != 6:
            continue
        danger, _, crowd = _risk(traffic, path)
        cost = max(danger, crowd) + (.06 if boost else .025 if steer else 0.)
        if cost < best:
            best = cost
            answer = Plan(rival, risk, steer, throttle, boost, risk - cost, cost < .46)
    return answer


def awareness(frame, mates, rivals):
    """Per-car cues in observe order, carry choices and a team-relative play read."""
    race = intercepts(frame)
    data = []
    x, y, z = frame.me.pos
    def distance(car):
        return (car.pos[0] - x)**2 + (car.pos[1] - y)**2 + (car.pos[2] - z)**2
    for cars, count in ((mates, 2), (rivals, 3)):
        for car in sorted(cars, key=distance)[:count]:
            data.extend(_read(car, frame.ball, frame.velocity, race))
        data.extend([0.] * (4 * max(0, count - len(cars))))
    action = plan(frame)
    if action:
        data.extend((action.risk, action.gain if action.safe else 0., action.steer,
                     1. if action.boost else action.throttle - 1.))
    else:
        data.extend((0., 0., 0., 0.))
    read = read_play(frame, race)
    own = race.get(frame.me.id)
    vx, vy, _ = read.paths[0] if read.paths else (0., 0., 0.)
    gx, gy, _ = read.cover or frame.me.pos
    d = frame.me.direction
    data.extend((own.time / HORIZON if own else 1., read.time / HORIZON,
                 min(1., max(-1., read.margin)), d * vx / 6000, d * vy / 6000,
                 read.danger, d * (gx - x) / 10400, d * (gy - y) / 10400))
    return data
