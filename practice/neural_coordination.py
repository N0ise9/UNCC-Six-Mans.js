"""Ground passing lanes and rotation targets for the learning team only."""
from contextvars import ContextVar
from dataclasses import replace
from math import cos, dist, hypot, sin

from controller import _ground


def owns_ball(frame, car=None):
    """A grounded carry takes priority over another car racing to the same ball."""
    if car is None:
        car = frame.me
    return (car.grounded and not car.demolished and not frame.kickoff
            and frame.ball[2] < 245 and dist(car.pos[:2], frame.ball[:2]) < 225
            and ((frame.touched and car.id == frame.me.id) or hypot(*frame.velocity[:2]) > 150)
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


def _rotation_target(frame, lane):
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
            return x + side * 820, y - 220 * d, 0.
    return lane


LEGACY_PAD_TIES = ContextVar("legacy_pad_ties", default=False)


def nearest_pads(frame):
    """Return the same small and large pad for the driver and its teachers."""
    x, y, _ = frame.me.pos
    if LEGACY_PAD_TIES.get():
        # Resume an older qualification with its original observation order.
        return [min((p for p in frame.pads if p[2] == big),
                    key=lambda p: (p[0]-x)**2 + (p[1]-y)**2, default=None) for big in (False, True)]
    d = frame.me.direction
    pads = [None, None]
    best = [None, None]
    for pad in frame.pads:
        px, py, big, cooldown = pad
        # A zero cooldown means available. Resolve exact distance ties by
        # readiness, then left and upfield, independent of world list order.
        dx, dy = px - x, py - y
        key = (dx*dx + dy*dy, cooldown, -d*px, -d*py)
        if best[big] is None or key < best[big]:
            pads[big], best[big] = pad, key
    return pads


def recovery_pad(frame, lane):
    """A small steering correction on the way back, never a separate boost run."""
    me, d = frame.me, frame.me.direction
    x, y, z = me.pos
    dx, dy = lane[0] - x, lane[1] - y
    if (me.boost >= 24 or not frame.pads or frame.kickoff or me.demolished
            or not me.grounded or z > 45 or dy * d > -360 or me.vel[1] * d >= 0
            or frame.ball[1] * d < -2000 or frame.velocity[1] * d < -700
            or dist(me.pos[:2], frame.ball[:2]) < 950 or _rotation_target(frame, lane) != lane):
        return None
    length = hypot(dx, dy)
    speed = hypot(*me.vel[:2])
    if length < 650 or speed < 260 or me.vel[0]*dx + me.vel[1]*dy < .8 * speed * length:
        return None
    # The observation only exposes the nearest small pad, including its cooldown.
    pad = nearest_pads(frame)[0]
    if not pad or pad[3] > 0:
        return None
    px, py = pad[:2]
    u, v = px - x, py - y
    gap = hypot(u, v)
    if (not 0 < gap <= 1000 or v*d >= 0 or gap > length - 120
            or u*dx + v*dy < .86 * gap * length or abs(u*dy - v*dx) > 230 * length
            or gap + hypot(dx-u, dy-v) > length + 85
            or u*cos(me.yaw) + v*sin(me.yaw) < .88 * gap):
        return None
    eta = gap / max(800., speed)
    if hypot(px-frame.ball[0]-eta*frame.velocity[0], py-frame.ball[1]-eta*frame.velocity[1]) < 830:
        return None
    for car in frame.others:
        if not car.demolished and hypot(px-car.pos[0]-eta*car.vel[0], py-car.pos[1]-eta*car.vel[1]) < 420:
            return None
    # Preserve the original lane's speed target. Braking for the pad would
    # delay cover and teach parking on a pickup.
    return (px, py), _ground(me, (px, py, 0.), "control", 1850).steer


def recovered_pad(before, after, pad, lane):
    """Require the selected pad to go down, a real refill and progress toward cover."""
    me = after.me
    return (me.grounded and me.pos[2] <= 45 and not me.demolished and not after.kickoff
            and 8 <= me.boost - before.me.boost <= 13
            and dist(me.pos[:2], pad) < 210
            and dist(me.pos, lane) + 12 < dist(before.me.pos, lane)
            and any(not big and cooldown > 0 and (x, y) == pad for x, y, big, cooldown in after.pads))


def rotate_to(frame, lane):
    me, d = frame.me, frame.me.direction
    command = _ground(me, _rotation_target(frame, lane), "support", 1850)
    if command.boost and me.boost < 25 and frame.velocity[1] * d > -800:
        return replace(command, boost=False)
    return command
