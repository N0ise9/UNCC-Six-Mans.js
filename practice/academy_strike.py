"""Predict a rolling-ball strike from the driver's observations in a private arena."""
from dataclasses import dataclass
from functools import cache
from math import atan2, hypot, pi, remainder, tau

import RocketSim as rs

from simulation import _init_field


def approach(frame):
    """Express both teams in a coordinate system attacking positive Y."""
    car = frame.me
    d = car.direction
    return (d*car.pos[0], d*car.pos[1], d*car.vel[0], d*car.vel[1],
            remainder(car.yaw + (pi if d < 0 else 0.), tau), car.angular[2], car.boost,
            d*frame.ball[0], d*frame.ball[1], d*frame.velocity[0], d*frame.velocity[1])


def bearing(data, cut, arc):
    x, y, u, v, yaw, rate, _, bx, by, vx, vy = data
    dx, dy = bx-x, by-y
    distance = max(1., hypot(dx, dy))
    speed = hypot(u, v)
    # Lead the rolling ball through acceleration, allowing room for the nose.
    closing = max(220., speed - (dx*vx + dy*vy)/distance)
    run = max(0., distance-155.)
    eta = 2*run / (closing + (closing*closing + 2200.*run)**.5)
    px, py = dx+vx*eta, dy+vy*eta
    # Turn in from behind the intended contact point, then unwind into the hit.
    offset = cut * (1. + arc*min(1., (distance-180.)/430.))
    angle = atan2(py, px) - atan2(offset, max(150., hypot(px, py))) - yaw
    return remainder(angle, tau), rate, speed


@dataclass(frozen=True, slots=True)
class Line:
    cut: float
    arc: float
    speed: float
    gain: float
    damping: float

    def drive(self, data):
        angle, rate, speed = bearing(data, self.cut, self.arc)
        steer = self.gain*angle + self.damping*rate
        return max(-1., min(1., steer)), abs(angle) < .46 and speed < self.speed


@cache
def _fields():
    _init_field()
    return rs.Arena(rs.GameMode.SOCCAR), rs.Arena(rs.GameMode.SOCCAR)


def _strike(initial, line):
    """Preview only our car and the rolling ball. No live cars, seed or trial state."""
    arena, _ = _fields()
    # Resetting a pose alone can carry tire impulses into the next candidate.
    for old in arena.get_cars():
        arena.remove_car(old)
    car = arena.add_car(rs.Team.BLUE)
    arena.reset_kickoff(0)
    x, y, u, v, yaw, _, boost, bx, by, vx, vy = initial
    car.set_state(rs.CarState(pos=rs.Vec(x, y, 17.), vel=rs.Vec(u, v, 0.),
                              rot_mat=rs.Angle(yaw=yaw).as_rot_mat(), boost=boost,
                              is_on_ground=True, wheels_with_contact=(True,)*4))
    arena.ball.set_state(rs.BallState(pos=rs.Vec(bx, by, rs.RLConst.BALL_REST_Z),
                                      vel=rs.Vec(vx, vy, 0.)))
    inputs = rs.CarControls()
    inputs.throttle = 1.
    data = initial
    for _ in range(29):
        inputs.steer, inputs.boost = line.drive(data)
        car.set_controls(inputs)
        arena.step(8)
        c, b = car.get_state(), arena.ball.get_state()
        bx, by, _ = b.pos.as_tuple()
        vx, vy, _ = b.vel.as_tuple()
        if c.ball_hit_info.is_valid:
            error = remainder(atan2(vy, vx) - atan2(5120.-by, -bx), tau)
            return error, b
        data = (c.pos.x, c.pos.y, c.vel.x, c.vel.y, c.rot_mat.as_angle().yaw,
                c.ang_vel.z, c.boost, bx, by, vx, vy)
    return None


def _reaches_net(ball):
    """Reject weak shots and high launches even if horizontal aim is good."""
    _, arena = _fields()
    arena.reset_kickoff(0)
    arena.ball.set_state(ball)
    for _ in range(90):
        arena.step(8)
        b = arena.ball.get_state()
        if b.vel.y <= 0:
            return False
        if b.pos.y > 5160 and abs(b.pos.x) < 750 and b.pos.z < 515:
            return True
    return False


def _center(initial, cut, arc, speed, gains):
    # Use the signed outgoing direction to correct the next contact point.
    # Keep a bracket because a corner hit can change the response sharply.
    low, high = -222., 222.
    best = previous = None
    for _ in range(12):
        line = Line(cut, arc, speed, *gains)
        hit = _strike(initial, line)
        if hit is None:
            if cut > 0:
                high = cut
            else:
                low = cut
            cut = .5*(cut + (best[1].cut if best else 0.))
            continue
        error, ball = hit
        if best is None or abs(error) < best[0]:
            best = abs(error), line, ball
        if abs(error) < .0055:
            break
        if error > 0:
            high = cut
        else:
            low = cut
        response = .0063
        if previous and abs(cut-previous[0]) > .01:
            slope = (error-previous[1])/(cut-previous[0])
            response = max(.0021, min(.0114, slope))
        previous = cut, error
        cut -= error/response
        if not low < cut < high:
            cut = .5*(low+high)
    return best


def plan(initial, gains, estimate, *, variant=0):
    """Choose a line once. Steering then follows the observed ball every decision."""
    options = ((1.15, 1760.), (5.8, 1750.), (.22, 1850.), (2.7, 1520.))
    best = None
    for arc, speed in options[variant:] + options[:variant]:
        result = _center(initial, estimate if arc < 2. else .3*estimate, arc, speed, gains)
        if result is None:
            continue
        error, line, ball = result
        reaches = error < .16 and _reaches_net(ball)
        if reaches and error < .021:
            return line
        cost = error + (0. if reaches else .35)
        if best is None or cost < best[0]:
            best = cost, line
    return best[1] if best else Line(0., 1.15, 1760., *gains)
