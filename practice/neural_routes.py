"""Short boost pickups along the current intercept or rotation, from visible state."""
from dataclasses import dataclass
from math import atan2, cos, hypot, sin, sqrt

from neural_intercept import HORIZON, intercepts
from neural_pressure import read_play


@dataclass(frozen=True, slots=True)
class Route:
    pad: tuple
    steer: float
    boost: bool
    throttle: float = 1.


@dataclass(frozen=True, slots=True)
class _Pickup:
    pad: tuple
    gap: float
    turn: float
    eta: float
    extra: float
    cost: float


def _arrival(gap, closing, fuel):
    """Approximate time to the pickup radius, including throttle from rest."""
    speed = max(0., closing)
    top = min(2300., max(1410., speed) + 30 * fuel)
    accel = 900 + (990 if fuel else 0)
    peak = min(top, sqrt(speed * speed + 2 * accel * gap))
    return (peak - speed) / accel + max(0., gap - (peak*peak - speed*speed)/(2*accel)) / peak


def _blocked(frame, px, py, radius, eta):
    """Yield both an earlier pickup and a crossing car, even if it clears by arrival."""
    me = frame.me
    x, y, _ = me.pos
    for car in frame.others:
        if car.demolished:
            continue
        ox, oy, z = car.pos
        vx, vy, vz = car.vel
        ux, uy = (px-x)/eta - vx, (py-y)/eta - vy
        t = max(0., min(eta, ((ox-x)*ux + (oy-y)*uy) / max(1., ux*ux + uy*uy)))
        if z + t*(vz - 325*t) < 220 and hypot(ox-x-ux*t, oy-y-uy*t) < 235:
            return True
        dx, dy = px-ox, py-oy
        gap = hypot(dx, dy)
        margin = .16 if car.team == me.team else .09
        if gap > radius + 2300*(eta + margin) or z + eta*(vz - 325*eta) > 180:
            continue
        if gap <= radius:
            return True
        closing = (dx*vx + dy*vy) / gap
        if closing > 0:
            t = min(eta + margin, closing * gap / max(1., vx*vx + vy*vy))
            if hypot(dx - t*vx, dy - t*vy) < radius + 70:
                return True
        if (dx*cos(car.yaw) + dy*sin(car.yaw) > .75*gap and closing >= 0
                and _arrival(gap-radius, closing, car.boost) < eta + margin):
            return True
    return False


def _choices(frame, end, pads=None):
    """Rank each size by extra travel, time exposed and the cost of changing course."""
    best = [None, None]
    me = frame.me
    x, y, z = me.pos
    if not frame.pads or end is None or me.demolished or not me.grounded or z > 50:
        return best
    dx, dy = end[0]-x, end[1]-y
    direct = hypot(dx, dy)
    fx, fy = cos(me.yaw), sin(me.yaw)
    vx, vy, _ = me.vel
    speed = hypot(vx, vy)
    if direct < 550 or vx*fx + vy*fy < -.1*speed:
        return best
    keys = [None, None]
    for pad in frame.pads if pads is None else pads:
        if pad is None:
            continue
        px, py, big, cooldown = pad
        u, v = px-x, py-y
        gap = hypot(u, v)
        radius = 190 if big else 125
        if (gap <= radius or gap > (3100 if big else 2100) or gap + 160 > direct
                or u*dx + v*dy < .15*gap*direct):
            continue
        ahead, across = u*fx + v*fy, v*fx - u*fy
        closing = (u*vx + v*vy)/gap
        # A pad inside the tightest turning circle is unreachable at this speed.
        if (ahead < .28*gap or closing < .20*speed
                or abs(across) > radius + (gap*gap-radius*radius)/(260 + .76*speed)):
            continue
        remaining = hypot(dx-u, dy-v)
        bend = (u*(dx-u) + v*(dy-v)) / (gap * remaining)
        # Steering can return to the original task at the pickup radius.
        extra = max(0., gap + remaining - direct - radius*(1-bend))
        if extra > (1350 if big else 425) or bend < -.2:
            continue
        turn = atan2(across, ahead)
        eta = _arrival(gap-radius, closing, me.boost if big else 0.)
        if cooldown > eta or _blocked(frame, px, py, radius, eta):
            continue
        cost = extra + 120*eta + 100*abs(turn) + .1*speed*(1-bend)
        key = round(cost, 6), cooldown, -me.direction*px, -me.direction*py
        if keys[big] is None or key < keys[big]:
            keys[big] = key
            best[big] = _Pickup(pad, gap, turn, eta, extra, cost)
    return best


def route_pads(frame, end):
    """Return the original small and large pad observations, including cooldown."""
    return tuple(option.pad if option else None for option in _choices(frame, end))


def _threat(frame):
    """Preserve saves both with a game forecast and on frames without one."""
    d = frame.me.direction
    bx, by, _ = frame.ball
    vx, vy, _ = frame.velocity
    if (d*(by + .6*vy) < -3050 and abs(bx + .6*vx) < 1950
            or any(t < 3 and -d*p[1] >= 5120 for t, p in frame.prediction)):
        return True
    if d*vy >= -350:
        return False
    t = (5120 + by*d) / (-d*vy)
    return t < 4 and abs(bx + t*vx) < 950


def plan(frame, role, end, *, guarding=False, pads=None):
    """Reconsider each tick. Optional pads are route_pads for this frame and end."""
    me, d = frame.me, frame.me.direction
    if (guarding or frame.kickoff or frame.touched or me.boost >= 50
            or role not in ("first", "second", "last")):
        return None
    bx, by, _ = frame.ball
    vx, vy, _ = frame.velocity
    if hypot(bx-me.pos[0], by-me.pos[1]) < 1050 or _threat(frame):
        return None
    options = _choices(frame, end, pads)
    if not any(options):
        return None
    race = intercepts(frame)
    hit = race[me.id]
    read = read_play(frame, race)
    if hit.time < .9 or (read.danger and read.time < 1.8):
        return None
    first = role == "first"
    rival = min((r.time for r in race.values() if r.car.team != me.team), default=HORIZON)
    if first and rival < HORIZON and hit.time - .40 < rival < hit.time + .20:
        return None
    pressed = read.margin < -.15 or d*vy < -650 or (by*d < -1950 and read.margin < .30)
    # A second player rotating back can reach a wider pad while the deepest
    # teammate is still central and goal-side. Never send the last car wide.
    covered = role == "second" and any(c.team == me.team and not c.demolished
        and c.grounded and abs(c.pos[0]) < 1750 and c.pos[1]*d < min(me.pos[1]*d - 500, by*d)
        for c in frame.others)
    setup = 1.05 if first and hit.point[2] > 310 else .45
    best, gain = None, 0.
    for option in options:
        if option is None:
            continue
        px, py, big, _ = option.pad
        eta = option.eta
        if (eta + setup > hit.time or hypot(px-bx-eta*vx, py-by-eta*vy) < 825
                or (not first and (by + eta*vy - py)*d < 370 and (py-me.pos[1])*d > -250)):
            continue
        # Value fuel in equivalent extra travel. Keep the first car on its
        # challenge and the last car nearer the direct line back to cover.
        budget = (960 - 14*me.boost) if big else (505 - 15*me.boost)
        if covered and (py-me.pos[1])*d < -250:
            if big:
                budget = 1600 - 28*me.boost
        elif first or pressed:
            if option.extra > (185 if first else 255):
                continue
            budget = min(budget, 440 if first else 530)
        elif role == "last":
            budget *= .8
        if budget - option.cost > gain:
            best, gain = option, budget - option.cost
    if not best:
        return None
    steer = max(-1., min(1., 5*(best.turn - .095*me.angular[2])))
    burn = (best.pad[2] and me.boost >= 5 and best.gap > 500 and abs(best.turn) < .18
            and hypot(*me.vel[:2]) < 1750)
    return Route(best.pad, steer, burn)
