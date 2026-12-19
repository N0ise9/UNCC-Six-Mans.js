"""Team decisions for ground attacks. Only the training teacher sees these plans."""
from dataclasses import dataclass
from math import dist, hypot

from arena import Car
from controller import _ground
from neural_coordination import clear_lane


WALL = 4000.  # approximate ball centre at side-wall contact
REBOUND = .65  # loss of normal speed in the planning estimate


@dataclass(frozen=True, slots=True)
class Route:
    receiver: int
    kind: str
    aim: tuple
    end: tuple
    seconds: float
    score: float


def covering(car, ball):
    """A central third car that can still turn back if possession changes."""
    depth = (ball[1] - car.pos[1]) * car.direction
    return (car.grounded and not car.demolished and 850 < depth < 3900
            and abs(car.pos[0] - .25 * ball[0]) < 1500
            and depth - .5 * car.vel[1] * car.direction > 500)


def _useful(start, end, d):
    x, y = start
    dx, dy = end[0] - x, (end[1] - y) * d
    if abs(end[0]) > 3620 or abs(end[1]) > 4480:
        return False
    if dy > 160 or (dy >= 0 and y * d >= -200 and abs(dx) >= 700):
        return True
    # Only recycle across the field in attack. Never coach a pass across
    # our box or one that could roll straight into our net if missed.
    return (y * d > 450 and end[1] * d >= -180 and abs(dx) >= 700 and dy >= -1450
            and (dy >= 0 or abs(x + dx * (5120 + y * d) / -dy) > 1350))


def _route(frame, car, point, bank, delay):
    start = x, y = (frame.ball[0] + delay * frame.velocity[0],
                    frame.ball[1] + delay * frame.velocity[1])
    d = frame.me.direction
    if abs(x) > 3650 or abs(y) > 4550:
        return None
    side = WALL if x > 0 else -WALL
    if bank and (abs(x) < 1850 or abs(y) > 3350):
        return None
    # Recompute lead from flight time. Long projections are damped as
    # the receiver can turn or brake. A run target is already a future point.
    t = .65
    for _ in range(3 if point is None else 1):
        lead = min(1.25, t + delay)
        end = point or (car.pos[0] + lead * car.vel[0], car.pos[1] + lead * car.vel[1])
        dx, dy = end[0] - x, end[1] - y
        if bank:
            dx = side - x + (side - end[0]) / REBOUND
        length = hypot(dx, dy)
        t = length / min(2450., 1460. + .30 * length)
    if length < 650 or not _useful(start, end, d):
        return None
    advance = d * dy
    if bank:
        if advance < 600 or abs(dx) < 1 or (x * end[0] <= 0) or t > 2.2:
            return None
        fraction = (side - x) / dx
        aim = side, y + fraction * dy
        if (not .1 < fraction < .86 or abs(aim[1]) > 3850
                or dist(start, aim) + dist(aim, end) > 4200
                or not clear_lane(frame, aim, t * fraction, start=start, delay=delay)
                or not clear_lane(frame, end, t * (1 - fraction), start=aim, delay=delay+t*fraction)):
            return None
        kind = "wall"
    else:
        if length > 3600 or not clear_lane(frame, end, t, start=start, delay=delay):
            return None
        aim = end
        kind = "back" if advance < -250 else "long" if length > 1950 else "short"
    # Do not aim into another teammate, even if no opponent can cut it out.
    if any(c.team == car.team and c.id != car.id and not c.demolished
           and dist(c.pos[:2], end) < 600 for c in frame.others):
        return None
    net = (0., 5120. * d)
    gain = dist(start, net) - dist(end, net)
    score = gain - 310 * t - (450 if bank else 0)
    return Route(car.id, kind, aim, end, t, score)


def options(frame, *, delay=0.):
    """Rank feasible teammates, preserving a covering car in threes."""
    me = frame.me
    if (frame.kickoff or me.demolished or not me.grounded or frame.ball[2] > 245
            or frame.ball[1] * me.direction < -1400 or abs(frame.ball[0]) > 3650):
        return []
    team = [c for c in frame.others if c.team == me.team]
    routes = []
    for car in team:
        if (car.demolished or not car.grounded or car.pos[2] > 60
                or dist(car.pos, frame.ball) < 535):
            continue
        if len(team) > 1 and not any(c != car and covering(c, frame.ball) for c in team):
            continue
        for bank in (False, True):
            route = _route(frame, car, None, bank, delay)
            if route:
                routes.append(route)
    return sorted(routes, key=lambda r: r.score, reverse=True)


def outlet_run(frame, role):
    """Move into progressively better passing lanes without pulling the third car up."""
    me, d = frame.me, frame.me.direction
    x, y, z = frame.ball
    if (role not in ("second", "last") or frame.kickoff or me.demolished
            or not me.grounded or me.pos[2] > 50 or z > 195 or not -200 < d*y < 3300
            or frame.velocity[1] * d < -180 or dist(me.pos, frame.ball) < 620):
        return None
    team = [c for c in frame.others if c.team == me.team]
    carrier = min((c for c in team if not c.demolished), key=lambda c: dist(c.pos, frame.ball), default=None)
    if (not carrier or not carrier.grounded or dist(carrier.pos, frame.ball) > 340
            or dist(carrier.vel, frame.velocity) > 700
            or any(r.team != me.team and not r.demolished and dist(r.pos, frame.ball) < 1050
                   for r in frame.others)):
        return None
    if len(team) > 1 and (role == "last" or not any(
            c != carrier and covering(c, frame.ball) for c in team)):
        return None
    # In doubles keep the deeper player behind the ball. If already level
    # or ahead, offer an angle on that wing rather than cutting across it.
    wing = 1 if me.pos[0] > x else -1
    depth = d * (me.pos[1] - y)
    choices = (-850, -350) if len(team) == 1 and depth < 0 else (650, 1350, 2100, -550)
    best = None
    for width in (1050, 1900, 2650):
        for advance in choices:
            p = x + wing * width, y + d * advance
            gap = dist(me.pos[:2], p)
            if gap > 1900 or abs(p[0]) > 3350:
                continue
            route = _route(frame, me, p, False, .25) or _route(frame, me, p, True, .25)
            if not route or gap > 1450 * (route.seconds + .25):
                continue
            score = .35 * route.score - gap
            if best is None or score > best[0]:
                best = score, p
    if best is None:
        return None
    command = _ground(me, (*best[1], 17.), "support", 1450)
    return dict(throttle=command.throttle, steer=command.steer, boost=False)


@dataclass(slots=True)
class Release:
    """A possible recipient inferred from the actual launch, independent of the teacher."""
    tick: int
    car: Car
    start: tuple
    velocity: tuple
    bank: bool
    bounced: bool = False

    def observe(self, before, after):
        vx = self.velocity[0]
        if (before.velocity[0] * vx > 0 and after.velocity[0] * vx < 0
                and max(before.ball[0] * vx, after.ball[0] * vx) > 3750 * abs(vx)):
            self.bounced = True

    def reception(self, frame, prior, tick):
        car = frame.me
        t = (tick - self.tick) / 15
        if (car.id != self.car.id or not .2 <= t <= 2.4 or self.bank != self.bounced
                or dist(self.car.pos, car.pos) <= 90 or dist(self.car.vel, prior.me.vel) <= 110
                or not _useful(self.start, frame.ball[:2], car.direction)):
            return None
        dx, dy = frame.ball[0] - self.start[0], frame.ball[1] - self.start[1]
        vx, vy = self.velocity
        if self.bank:
            wall = WALL if vx > 0 else -WALL
            dx = wall - self.start[0] + (wall - frame.ball[0]) / REBOUND
        length = hypot(dx, dy)
        if length < 600 or dx * vx + dy * vy < .88 * length * hypot(vx, vy):
            return None
        if self.bank:
            return "wall"
        if dy * car.direction < -250:
            return "back"
        return "long" if length > 1950 else "short"


def launch(tick, frame, frames):
    """Find the closest plausible meeting with a teammate before or after one bank."""
    vx, vy = frame.velocity[:2]
    if hypot(vx, vy) <= 650 or frame.ball[2] > 310 or len(frames) < 2:
        return None
    start = x, y = frame.ball[:2]
    wall = WALL if vx > 0 else -WALL
    bounce = (wall - x) / vx if abs(vx) > 100 else 3.
    legs = [(x, y, vx, vy, 0., min(2.4, bounce))]
    if .05 < bounce < 2.2 and abs(y + bounce * vy) < 3850:
        legs.append((wall, y + bounce * vy, -REBOUND * vx, vy, bounce, 2.4 - bounce))
    best = None
    for other in frames:
        c = other.me
        if (c.id == frame.me.id or c.demolished or dist(c.pos, frame.ball) < 500):
            continue
        for bx, by, ux, uy, delay, span in legs:
            dx = c.pos[0] + c.vel[0] * delay - bx
            dy = c.pos[1] + c.vel[1] * delay - by
            rx, ry = ux - c.vel[0], uy - c.vel[1]
            time = min(span, (dx * rx + dy * ry) / max(1., rx * rx + ry * ry))
            t = delay + time
            if time <= 0 or t < .2 or t * hypot(vx, vy) < 550:
                continue
            end = bx + time * ux, by + time * uy
            if not _useful(start, end, c.direction):
                continue
            gap = hypot(dx - time * rx, dy - time * ry)
            if gap > min(1200, 340 + 630 * t):
                continue
            cost = gap + 250 * t
            if best is None or cost < best[0]:
                best = cost, Release(tick, c, start, (vx, vy), bool(delay))
    return best[1] if best else None
