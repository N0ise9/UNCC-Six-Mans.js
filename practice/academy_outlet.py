"""Forecast a grounded interception and its outgoing clearance in isolation."""
from dataclasses import dataclass
from math import atan2, degrees, sqrt

import numpy as np

from academy_finishing import _inputs, _reset
from arena import Controls


HOLD = 32


def approach(frame):
    """Estimate the crossing relative to the defender, on either team."""
    car, d = frame.me, frame.me.direction
    gap = d*(frame.ball[1]-car.pos[1])-140.
    closing = d*(car.vel[1]-frame.velocity[1])
    t = 2.*gap / (closing+sqrt(closing**2 + 3600.*gap))
    lead = frame.ball[0]+t*frame.velocity[0]
    side = 1 if car.pos[0] > lead else -1
    run = t*(d*car.vel[1]+900.*t)
    return side, t, lead, abs(car.pos[0]-lead)/run


@dataclass(frozen=True, slots=True)
class Cut:
    steer: float
    switch: int
    exit: float

    def command(self, tick):
        return Controls(throttle=1., steer=self.steer if tick < self.switch else self.exit, boost=True)


def _forecast(frame, side, line):
    """Use the side immediately before contact. A cross can pass midfield X en route."""
    arena, car = _reset(frame)
    d = frame.me.direction
    car.set_controls(_inputs(line.command(0)))
    b = arena.ball.get_state()
    for tick in range(HOLD):
        if tick == line.switch:
            car.set_controls(_inputs(line.command(tick)))
        wing = 1 if b.pos.x > 0 else -1
        arena.step(8)
        c, b = car.get_state(), arena.ball.get_state()
        if c.ball_hit_info.is_valid:
            forward = b.vel.y*d
            angle = degrees(atan2(side*b.vel.x, forward)) - side*wing*45.
            active = abs(line.steer) > .25 or (tick > line.switch and abs(line.exit) > .25)
            valid = active and abs(c.pos.x-frame.me.pos[0]) > 130. and forward > 350.
            if abs(angle) < 150.:
                return angle, valid
            break
        if d*(b.pos.y-c.pos.y) < -180.:
            break
    # Distinguish running past the inside shoulder from falling short.
    return (180. if side*(c.pos.x-b.pos.x) < 0 else -180.), False


def aim(frame, side, profiles):
    """Refine the analog approach. Change turn timing across contact discontinuities."""
    best, choice = float("inf"), None
    sign = side*frame.me.direction
    for switch, exit_turn, estimate in profiles:
        lo, hi = -.25, 1.
        turn = max(0., min(.98, estimate))
        prev = None
        for _ in range(12):
            # The controller stores (steer + 1) in float32. A one-bit
            # difference can put a grazing collision on a different tick.
            line = Cut(float(np.float32(1.+sign*turn))-1., switch, float(np.float32(1.+sign*exit_turn))-1.)
            error, valid = _forecast(frame, side, line)
            if valid and abs(error) < best:
                best, choice = abs(error), line
                if best < .55:
                    return choice
            if error > 0:
                hi = turn
            else:
                lo = turn
            # Interpolate only between hits on the same local slope.
            guess = (lo+hi)*.5
            if abs(error) < 60.:
                if prev and abs(turn-prev[0]) > 1.e-5:
                    slope = (error-prev[1])/(turn-prev[0])
                    if 50. < slope < 3500. and lo < turn-error/slope < hi:
                        guess = turn-error/slope
                prev = turn, error
            turn = guess
        if best < 1.45:
            break
    return choice


def demonstrate(frame, variant):
    side, _, _, fraction = approach(frame)
    # Keep a steady arc where possible. Cut back toward the flank for a
    # square impact, or let the wheels straighten to meet the shot later.
    turns = [(HOLD, 0.), (7, -1.), (8, -1.), (6, 0.), (5, -.65), (9, -1.),
             (10, 0.), (4, -.5), (6, -1.), (8, 0.), (7, 0.), (10, -1.)]
    first = variant % len(turns)
    return aim(frame, side, ((n, u, fraction) for n, u in turns[first:]+turns[:first]))
