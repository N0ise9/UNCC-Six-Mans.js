"""Ground passing lanes and rotation targets for the learning team only."""
from dataclasses import replace
from math import dist, hypot

from controller import _ground


def owns_ball(frame):
    """A grounded carry takes priority over another car racing to the same ball."""
    car = frame.me
    return (car.grounded and not car.demolished and not frame.kickoff
            and frame.ball[2] < 245 and dist(car.pos[:2], frame.ball[:2]) < 225
            and (frame.touched or hypot(*frame.velocity[:2]) > 150)
            and (frame.ball[1] - car.pos[1]) * car.direction > -65
            and dist(car.vel, frame.velocity) < 470)


def clear_lane(frame, end, seconds, *, start=None, delay=0.):
    """Closest simultaneous approach to a ground pass, including crossing rivals."""
    x, y = frame.ball[:2] if start is None else start
    for car in frame.others:
        if car.team == frame.me.team or car.demolished:
            continue
        dx = car.pos[0] + delay * car.vel[0] - x
        dy = car.pos[1] + delay * car.vel[1] - y
        vx = car.vel[0] * seconds - (end[0] - x)
        vy = car.vel[1] * seconds - (end[1] - y)
        t = max(0., min(1., -(dx * vx + dy * vy) / max(1., vx * vx + vy * vy)))
        # Leave more margin at the far end where the defender can turn.
        dt = delay + t * seconds
        if hypot(dx + t * vx, dy + t * vy) < 260 + 360 * dt:
            if car.pos[2] + dt * (car.vel[2] - 325 * dt) < 350:
                return False
    return True


def outlet(frame):
    """Is there a teammate moving into the path of this pass at release?"""
    vx, vy, vz = frame.velocity
    x, y, z = frame.ball
    if hypot(vx, vy) < 700 or z > 265 or z + .6 * (vz - 195) > 320:
        return False
    end = x + .6 * vx, y + .6 * vy
    if abs(end[0]) >= 4000 or abs(end[1]) >= 5000:
        return False
    for car in frame.others:
        if car.team != frame.me.team or car.demolished or car.pos[2] > 250:
            continue
        pos = car.pos[0] + .6 * car.vel[0], car.pos[1] + .6 * car.vel[1]
        if dist(pos, end) < 650 and dist(car.pos, frame.ball) > 550:
            marked = any(r.team != car.team and not r.demolished
                         and hypot(r.pos[0] + .6 * r.vel[0] - pos[0],
                                   r.pos[1] + .6 * r.vel[1] - pos[1]) < 500
                         for r in frame.others)
            if not marked:
                return clear_lane(frame, end, .6)
    return False


def support_lane(frame, role):
    """Separate the receiving lane and central cover. Collapse to two roles after a demo."""
    me, d = frame.me, frame.me.direction
    x, y, z = frame.ball
    bx = max(-3800., min(3800., x + .32 * frame.velocity[0]))
    by = (y + .32 * frame.velocity[1]) * d
    side = 1 if bx > 0 or (bx == 0 and d == 1) else -1
    if role == "last":
        if by < -2250:
            return -side * 650, -4650 * d, 0.
        allies = sum(c.team == me.team and not c.demolished for c in frame.others)
        if allies >= 2:
            depth = 2800.
            if d * y > 0 and z < 245:
                # Stay close enough to collect a short clearance during
                # an uncontested attack. Drop if a challenger is arriving.
                close = any(c.team != me.team and not c.demolished and
                            hypot(c.pos[0] + .55*c.vel[0] - bx,
                                  c.pos[1] + .55*c.vel[1] - by*d) < 1300
                            for c in frame.others)
                if close or frame.velocity[1] * d < -150:
                    depth = 3250.
                elif any(c.team == me.team and not c.demolished and c.grounded
                         and dist(c.pos, frame.ball) < 300 for c in frame.others):
                    depth = 2350.
            return .24 * bx, d * max(-4550, min(1550, by - depth)), 0.
        # In doubles the last player also has to be a viable outlet.
        return .38 * bx - side * 650, d * max(-4420, min(2350, by - 1870)), 0.

    # Make a short diagonal outlet available. Prefer a clear lane over
    # a short drive, and stay out of the back post defender's path.
    if by < -2900:
        return side * 1450, -4090 * d, 0.
    depth = d * max(-3900, min(3550, by - 1090))
    choices = [(.38 * bx + wing * 1290, depth, 0.) for wing in (-side, side)]

    def cost(p):
        blocked = abs(p[0] - bx) < 650 or not clear_lane(frame, p, .85)
        crowded = any(c.team == me.team and not c.demolished and dist(c.pos, p) < 700
                      for c in frame.others)
        return crowded, blocked, dist(me.pos, p) + .3 * abs(p[0])

    return min(choices, key=cost)


def rotate_to(frame, lane):
    """Route wide around the teammate in possession on the way back."""
    me, d = frame.me, frame.me.direction
    x, y, z = frame.ball
    cx, cy, _ = me.pos
    if z < 280 and (cy - y) * d > 0 and (y - lane[1]) * d > 0:
        crossing = cx + (lane[0] - cx) * (y - cy) / (lane[1] - cy)
        if abs(crossing - x) < 520:
            side = 1 if cx > x or (cx == x and d == 1) else -1
            if abs(x + side * 820) > 3700:
                side *= -1
            lane = x + side * 820, y - 220 * d, 0.
    command = _ground(me, lane, "support", 1850)
    if command.boost and me.boost < 25 and frame.velocity[1] * d > -800:
        return replace(command, boost=False)
    return command
