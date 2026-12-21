"""Offline proposals for challenging a moving ball above the floor."""
from dataclasses import dataclass
from math import atan2, cos, hypot, remainder, sin, tau

from arena import Controls, Frame, Vec


def _axis(error):
    return float((error > .075) - (error < -.075))


@dataclass(frozen=True, slots=True)
class Flight:
    eta: float
    target: Vec
    launch: int
    pitch_ticks: int

    def action(self, frame: Frame, tick: int) -> Controls:
        """Discrete controls at 15 Hz, starting with tick zero on the planning frame."""
        car = frame.me
        x, y = self.target[0] - car.pos[0], self.target[1] - car.pos[1]
        age = tick - self.launch
        boost = car.boost > 0 and hypot(*car.vel) < 2280
        if age < 0:
            turn = remainder(atan2(y, x) - car.yaw, tau) - .08 * car.angular[2]
            return Controls(throttle=1., steer=_axis(turn), boost=boost)
        if age == 4:
            # Release for a tick after the held jump. Center every axis
            # on the second press to avoid a directional dodge.
            return Controls(throttle=1., boost=boost, jump=True)
        # Steer the thrust toward the displacement still needed after
        # accounting for momentum. Dampen yaw before the nose swings past.
        left = max(0., self.eta - tick / 15)
        x -= left * car.vel[0]
        y -= left * car.vel[1]
        turn = remainder(atan2(y, x) - car.yaw, tau) - .24 * car.angular[2]
        return Controls(throttle=1., boost=boost, jump=age < 3,
                        pitch=float(age < self.pitch_ticks), yaw=_axis(turn))


def _climbs(age):
    """Expected displacement and speed in addition to takeoff momentum.

    A 15 Hz pitch pulse takes time to turn the car. Estimate the tilt at
    the second jump as 35% of its settled angle, then project the impulse
    and sustained boost onto the horizontal and vertical axes. Only the
    actual simulated contact can qualify a demonstration.
    """
    flight = age / 15
    u = flight - 4/15
    for pitch, tilt in ((0, 0.), (2, .4), (3, .78), (4, 1.16)):
        kick = 292 * sin(.35 * tilt)
        lift = 292 * cos(.35 * tilt)
        thrust = 450 * (1 - cos(tilt))
        climb = 470 * sin(tilt)
        run = (20 + 565 * flight) * flight - (kick + thrust * u) * u
        height = 17 + (566 - 325 * flight) * flight - 29 + (lift + climb * u) * u
        horizontal = 20 + 1130 * flight - kick - 2 * thrust * u
        vertical = 566 - 650 * flight + lift + 2 * climb * u
        yield pitch, run, height, horizontal, vertical


# The impulse profiles are common to every proposed flight. Cache them
# once because a training car may reconsider takeoff every 1/15 second.
_CLIMBS = {age: tuple(_climbs(age)) for age in range(7, 33)}


def capped(gap, height, horizontal, vertical):
    """Account for the shared speed cap in a long boosted climb."""
    end_speed = hypot(horizontal, vertical)
    if end_speed > 2300:
        excess = (end_speed - 2300)**2 / (2 * 1050 * end_speed)
        gap += excess * horizontal
        height -= excess * vertical
    return gap, height


def plan(frame: Frame, *, min_height=0) -> Flight | None:
    """Estimate a boosted takeoff and intercept. Teammates and traffic are external."""
    car = frame.me
    if (not car.grounded or car.demolished or car.pos[2] > 35 or frame.kickoff
            or frame.ball[2] < 240):
        return None
    speed = car.vel[0] * cos(car.yaw) + car.vel[1] * sin(car.yaw)
    if speed < 0 or car.boost * .03 < 7/15:
        return None
    bx, by, bz = frame.ball
    vx, vy, vz = frame.velocity
    best, cost = None, float("inf")
    # Even after leaving the floor we can correct a small heading error
    # with yaw. At high speeds the velocity vector lags the nose in a turn.
    turn_allowance = .07 if speed > 1250 else .14
    turn_per_tick = .071 if speed > 1250 else .10
    starts, ground = [], 0.
    for launch in range(14):
        starts.append((ground, speed, turn_allowance + turn_per_tick * launch))
        next_speed = min(2300, speed + (990 + max(0., 1550 - 1.05 * speed)) / 15)
        ground += (speed + next_speed) / 30
        speed = next_speed

    # Only the high-flight instructor looks beyond the ordinary race horizon.
    # Keep enough time in a 41-tick trial to check the next eight decisions.
    for tick in range(7, 33 if min_height else 27):
        t = tick / 15
        if t > car.boost * .03 or t >= cost:
            break
        travel = t * (1 - .015 * t)
        x, y = bx + vx * travel, by + vy * travel
        z = bz + vz * travel - 325 * t * t
        if z < 93 or z > 1900 or abs(x) > 3900 or abs(y) > 4900:
            break
        dx, dy = x - car.pos[0], y - car.pos[1]
        distance = hypot(dx, dy)
        if distance > 2300 * t + 220 or z < max(325, min_height):
            continue
        turn = abs(remainder(atan2(dy, dx) - car.yaw, tau))
        for launch, (ground, speed, allowed) in enumerate(starts):
            age = tick - launch
            if age < 7:
                break
            if turn > allowed:
                continue
            remaining = distance - ground - speed * age / 15
            for pitch, run, height, acceleration, vertical in _CLIMBS[age]:
                gap = remaining - run
                if gap > 220 or height < 255:
                    continue
                gap, height = capped(gap, height, speed + acceleration, vertical)
                if height < 255:
                    continue
                error = hypot(gap - 120, z - height - 50)
                score = t + error / 550
                if error < 95 and score < cost:
                    best, cost = Flight(t, (x, y, z), launch, pitch), score
    return best
