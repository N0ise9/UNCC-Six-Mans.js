"""Short, observation-only Soccar intercept estimates shared by all seats."""
from dataclasses import dataclass, field
from functools import lru_cache
from math import atan2, copysign, cos, exp, hypot, sin, sqrt
from operator import attrgetter

from arena import Car, Frame, Vec
from neural_native import native_hits

HORIZON = 3.
RADIUS = 145.  # approximate car nose to ball center


@dataclass(frozen=True, slots=True)
class Intercept:
    time: float  # HORIZON means no reachable point before the forecast ends
    point: Vec
    velocity: Vec
    car: Car
    cues: tuple[float, float, float, float] | None = field(default=None, compare=False, repr=False)


def _flight(ball, velocity, prediction):
    """Prefer the game's forecast. Continue a short forecast from its last slice."""
    t = 0.
    yield t, ball, velocity
    for end, target in prediction:
        if end <= t:
            continue
        # The game supplies positions at 50 ms intervals. Interpolate any
        # larger gaps and use the incoming segment for pre-contact velocity.
        dt = end - t
        x, y, z = ball
        vx, vy, vz = velocity = (target[0] - x) / dt, (target[1] - y) / dt, (target[2] - z) / dt
        while t + .08 < min(end, HORIZON):
            x, y, z = x + .08 * vx, y + .08 * vy, z + .08 * vz
            t += .08
            yield t, (x, y, z), velocity
        if end >= HORIZON:
            dt = HORIZON - t
            yield HORIZON, (x + dt * vx, y + dt * vy, z + dt * vz), velocity
            return
        t, ball = end, target
        yield t, ball, velocity
        if abs(ball[1]) >= 5213:
            return

    x, y, z = ball
    vx, vy, vz = velocity
    # Resolve quicker crossings more finely. This is a coarse prediction,
    # not another physics rollout for each car.
    step = .04 if hypot(vx, vy, vz) > 2400 else .08
    while t < HORIZON:
        dt = min(.04 if t < .25 else step, HORIZON - t)
        t += dt
        x += dt * vx
        y += dt * vy
        z += dt * (vz - 325 * dt)
        vz -= 650 * dt
        drag = 1 - .03 * dt
        vx, vy = vx * drag, vy * drag
        if z < 93:
            if vz < -110:
                z, vz = 93 + .6 * (93 - z), -.6 * vz
            else:
                z, vz = 93., 0.
        elif z > 1955:
            z, vz = 1955 - .6 * (z - 1955), -.6 * abs(vz)
        if abs(x) > 4003:
            x, vx = copysign(4003 - .6 * (abs(x) - 4003), x), -copysign(.6 * abs(vx), x)
        if abs(y) > 5027 and (abs(x) > 800 or z > 550):
            y, vy = copysign(5027 - .6 * (abs(y) - 5027), y), -copysign(.6 * abs(vy), y)
        # The four diagonal corner walls meet the straight side and back walls.
        excess = abs(x) + abs(y) - 7932
        if excess > 0:
            sx, sy = copysign(1., x), copysign(1., y)
            normal = .8 * max(0., vx * sx + vy * sy)
            x, y = x - .8 * excess * sx, y - .8 * excess * sy
            vx, vy = vx - normal * sx, vy - normal * sy
        yield t, (x, y, z), (vx, vy, vz)
        if abs(y) >= 5213:
            return


def _drive(speed, seconds, fuel):
    """Distance at full throttle, spending available boost at the start."""
    if seconds <= 0:
        return 0.
    # Throttle tapers off by ~1410 uu/s. Integrate a boosted segment
    # to the speed cap and let the remaining throttle acceleration decay.
    accel = 990 + .65 * max(0., 1400 - speed)
    burn = min(seconds, fuel, (2300 - speed) / accel)
    coast = seconds - burn
    distance = speed * seconds + accel * burn * (seconds - .5 * burn)
    if coast > 0:
        distance += max(0., 1410 - speed - accel * burn) * (coast + exp(-coast) - 1)
    return distance


def _car(car, path):
    x, y, z = car.pos
    vx, vy, vz = car.vel
    fx, fy = cos(car.yaw), sin(car.yaw)
    speed = hypot(vx, vy)
    fuel = max(0., car.boost) * .03
    half_accel = .5 * (max(0., 1600 - speed) + (1000 if fuel else 0.))
    flying = not car.grounded or z > 65
    land = 0.
    if flying:
        # Momentum persists while off the ground. An upside-down landing
        # also costs recovery time before the car can steer again.
        land = (vz + sqrt(vz * vz + 1300 * max(0., z - 17))) / 650
        recover = land + .12 * (1 - cos(car.pitch) * cos(car.roll))
        ax, ay, az = fx * cos(car.pitch), fy * cos(car.pitch), sin(car.pitch)
    for t, point, velocity in path:
        bx, by, bz = point
        dx, dy, dz = bx - x, by - y, bz - z
        if dx * dx + dy * dy + dz * dz > (2300 * t + RADIUS) ** 2:
            continue
        if flying:
            if t <= land:
                rx, ry, rz = dx - vx * t, dy - vy * t, dz - (vz - 325 * t) * t
                gap = hypot(rx, ry, rz)
                if gap > RADIUS:
                    facing = (rx * ax + ry * ay + rz * az) / gap
                    run = max(0., t - .24 * (1 - facing))
                    burn = min(fuel, run)
                    if gap > RADIUS + 1058 * burn * (run - .5 * burn):
                        continue
                return Intercept(t, point, velocity, car)
            dx, dy = dx - vx * land, dy - vy * land
            run = t - recover
            if run < 0:
                continue
        else:
            run = t
        gap = hypot(dx, dy)
        if gap > RADIUS + run * (speed + half_accel * run):
            continue
        # A moving car cannot wait at its original position. In particular
        # a retreating defender may be hundreds of units away by the time
        # the ball crosses that position, even if they brake immediately.
        if speed > 300 and run < 1.35:
            if hypot(dx - vx * run, dy - vy * run) > RADIUS + 1750 * run * run:
                continue
        # A held jump, then a second jump, then a powered climb. Reserve
        # vertical thrust before estimating the horizontal approach.
        available = fuel
        if bz > 150:
            # After the unpowered apex a driver can delay the jump, but
            # a longer powered climb still has to overcome gravity.
            u = min(run, 1.34 + fuel * 1058 / 650)
            hold = min(.2, u)
            height = (292 - 325 * u) * u + 1458 * hold * (u - .5 * hold) + 292 * max(0., u - .23)
            extra = bz - 150 - height
            if extra > 0:
                climb = max(0., u - .18)
                burn = min(fuel, climb)
                if extra > 1058 * burn * (climb - .5 * burn):
                    continue
                available -= climb - sqrt(max(0., climb * climb - 2 * extra / 1058))
        if gap > RADIUS:
            closing = (dx * vx + dy * vy) / gap
            turn = abs(atan2(dx * fy - dy * fx, dx * fx + dy * fy)) * (.19 + speed / 9500)
            # A car moving away travels farther while braking. A sliding
            # car already on a collision course can still make a touch.
            braking = max(0., -closing) / 3500
            effective = run - max(turn, braking)
            distance = _drive(max(0., min(2300., closing)), effective, available)
            if gap + 1750 * braking * braking > RADIUS + distance:
                if closing <= 0 or hypot(dx - vx * run, dy - vy * run) > RADIUS:
                    continue
        return Intercept(t, point, velocity, car)
    return Intercept(HORIZON, path[-1][1], path[-1][2], car)


@lru_cache(maxsize=16)
def _race(cars, ball, velocity, prediction):
    # Training fields and recorded frames share a forecast across all cars.
    # Preserve supplied game slices, including nonuniform time intervals.
    if not prediction:
        hits = native_hits(cars, ball, velocity)
        if hits is not None:
            return tuple(Intercept(row[0], row[1:4], row[4:7], car, row[7:])
                         for car, row in zip(cars, hits, strict=True))
    path = tuple(_flight(ball, velocity, prediction))
    return tuple(_car(car, path) for car in cars)


def intercepts(frame: Frame) -> dict[int, Intercept]:
    """First physically plausible touches, assuming nobody else changes the ball."""
    cars = tuple(sorted((c for c in (frame.me, *frame.others) if not c.demolished),
                        key=attrgetter("id")))
    # Different learners observe the same field from different seats.
    # Share the immutable result, never the caller's mutable dictionary.
    return {hit.car.id: hit for hit in _race(cars, frame.ball, frame.velocity, frame.prediction)}
