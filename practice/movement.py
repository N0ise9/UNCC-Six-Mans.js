"""Use held-out replay motion estimates for tactical arrival comparisons."""
from dataclasses import replace
from math import cos, dist, hypot, isfinite, sin

from arena import Car, Frame


def _estimate(car: Car, frame: Frame, cars: tuple[Car, ...], table: dict) -> Car:
    vx, vy, vz = car.vel
    speed = hypot(vx, vy)
    gap = dist(car.pos, frame.ball)
    if (car.demolished or not car.grounded or car.pos[2] > 180 or abs(vz) > 500
            or gap > 4200 or speed > 2300 or not isfinite(car.yaw) or not isfinite(car.pitch)
            or abs(cos(car.pitch)) < 0.7):
        return car

    # Same MotionSample v1 axes/bins as walkthroughForecast.read. The live
    # ball velocity supplies the short lead, without a future path or touch.
    fx, fy = cos(car.yaw), sin(car.yaw)
    ux, uy = (fx, fy) if speed < 180 else (vx / speed, vy / speed)
    bx = frame.ball[0] - car.pos[0] + 0.3 * frame.velocity[0]
    by = frame.ball[1] - car.pos[1] + 0.3 * frame.velocity[1]
    mirror = -1 if ux * by < uy * bx else 1
    rx, ry = -mirror * uy, mirror * ux
    alignment = (ux * bx + uy * by) / max(1, hypot(bx, by))
    facing = ux * fx + uy * fy
    heading = 1 if facing > 0.9 else 2 if facing < -0.65 else 3 if rx * fx + ry * fy > 0 else 4
    pace = 0 if speed < 600 else 1 if speed < 1250 else 2 if speed < 1800 else 3
    direction = 0 if alignment > 0.5 else 1 if alignment < -0.5 else 2
    family = ((pace * 3 + direction) * 5 + heading) * 2 + 1
    covered = pressure = False
    for other in cars:
        if other is car or other.demolished:
            continue
        if other.team == car.team:
            covered |= dist(other.pos, frame.ball) + 300 < gap
        else:
            pressure |= dist(other.pos, frame.ball) < 1350
    key = family * 16 + 8 * covered + 4 * pressure + 2 * (gap < 1250) + (car.boost < 15)
    delta = table.get(str(key))
    if (not isinstance(delta, (list, tuple)) or len(delta) != 2
            or any(type(v) is not int or abs(v) > 400 for v in delta) or hypot(*delta) > 400):
        return car
    forward, side = delta
    dx = vx + forward * ux + side * rx
    dy = vy + forward * uy + side * ry
    x, y = car.pos[0] + dx, car.pos[1] + dy
    if (hypot(dx, dy, vz) > 2300 or abs(x) > 4010 or abs(y) > 5040 or abs(x) + abs(y) > 8080):
        return car
    return replace(car, vel=(dx, dy, vz))


def forecast(frame: Frame, table: dict) -> Frame:
    """Return a decision-only copy. Never feed corrected velocities back into observations."""
    if not table or not isinstance(table, dict) or frame.kickoff or frame.me.demolished:
        return frame
    cars = (frame.me, *frame.others)
    if len(cars) not in (2, 4, 6, 8) or sum(c.team == frame.me.team for c in cars) * 2 != len(cars):
        return frame
    others = tuple(_estimate(c, frame, cars, table) for c in frame.others)
    return frame if others == frame.others else replace(frame, others=others)
