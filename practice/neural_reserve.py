"""Sparse boost-release labels on nonurgent support rotations in training."""
from math import cos, hypot, sin

from neural_coordination import _rotation_target, support_lane
from neural_intercept import intercepts
from neural_passing import outlet_run
from neural_pressure import read_play


def _traffic(frame):
    """Preserve boost when a bump is imminent or a pickup is directly ahead."""
    car = frame.me
    x, y = car.pos[:2]
    vx, vy = car.vel[:2]
    for other in frame.others:
        if other.demolished or other.pos[2] > 250:
            continue
        dx, dy = other.pos[0] - x, other.pos[1] - y
        ux, uy = vx - other.vel[0], vy - other.vel[1]
        t = min(.55, max(0., (dx*ux + dy*uy) / max(1., ux*ux + uy*uy)))
        if hypot(dx - ux*t, dy - uy*t) < 370:
            return True
    speed2 = max(1., vx*vx + vy*vy)
    for px, py, big, cooldown in frame.pads:
        dx, dy = px - x, py - y
        t = (dx*vx + dy*vy) / speed2
        if (cooldown <= t <= .4 and t >= 0
                and hypot(dx - vx*t, dy - vy*t) < (210 if big else 155)):
            return True
    return False


def conserve(frame, role, action):
    """Teach a release only when the sampled burn adds little to a safe rotation."""
    car = frame.me
    if (role not in ("second", "last") or not action.boost or action.jump or action.handbrake
            or frame.kickoff or frame.touched or car.demolished or car.boost <= 0
            or (car.grounded and car.pos[2] > 35)):
        return False
    d = car.direction
    bx, by = frame.ball[:2]
    vy = frame.velocity[1] * d
    x, y = car.pos[:2]
    # Preserve runs during a counter, an emerging pass, or a loose ball near goal.
    if (not -1750 < by*d < 3450 or vy < -350 or vy > 1400 or by*d + 1.25*vy > 4100
            or (y - by)*d > 450 or hypot(x - bx, y - by) < 1200):
        return False
    race = intercepts(frame)
    hit = race[car.id]
    if (hit.time < 1.25 or not any(other.car.team == car.team and other.car.id != car.id
                                   and other.time + .30 < hit.time for other in race.values())):
        return False
    read = read_play(frame, race)
    if (read.danger or read.cover or read.margin < -.14
            or outlet_run(frame, role) is not None or _traffic(frame)):
        return False
    fx, fy = cos(car.yaw), sin(car.yaw)
    forward = fx * car.vel[0] + fy * car.vel[1]
    if not car.grounded:
        # A downward burn can be an intentional early landing. Only consider
        # climbing away from the play, away from cover and far from a wall.
        z = car.pos[2]
        pitch, up = cos(car.pitch), sin(car.pitch)
        if (up < .55 or car.vel[2] < -80 or car.boost > 24 or hit.time < 2.
                or abs(x) > 3300 or abs(y) > 4400):
            return False
        tx, ty, _ = support_lane(frame, role)

        def away(target):
            dx, dy, dz = target[0]-x, target[1]-y, target[2]-z
            return pitch * (dx*fx + dy*fy) + up*dz < -.15 * hypot(dx, dy, dz)

        return away(frame.ball) and away(hit.point) and away((tx, ty, 0.))
    if forward >= 2260:
        return True
    if car.boost > 42:
        return False
    target = _rotation_target(frame, support_lane(frame, role))
    dx, dy = target[0] - x, target[1] - y
    gap = hypot(dx, dy)
    # Preserve a short aerial's worth of boost. Still accelerate to a distant
    # lane when aligned and below cruising speed.
    return gap < 1100 or forward >= 1550 or dx*fx + dy*fy < .30 * gap
