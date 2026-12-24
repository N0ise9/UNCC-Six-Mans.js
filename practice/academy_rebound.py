"""Aim a side-wall return using the observed pass and independent physics."""
from dataclasses import dataclass, replace
from math import atan2, degrees, remainder, tau

from academy_finishing import _error, _inputs, _reset
from arena import Controls


def approach(d, side, cut, car, speed, yaw, ball, velocity):
    """Bearing to the predicted intercept, offset to strike through goal center."""
    dx, dy = ball[0]-car[0], ball[1]-car[1]
    eta = max(0., d*dy-75.) / max(400., d*(speed-velocity[1])+200.)
    angle = atan2(dy + velocity[1]*eta, dx + velocity[0]*eta + side*cut)
    return eta, remainder(angle-yaw, tau)


@dataclass(frozen=True, slots=True)
class Return:
    side: int
    cut: float
    launch: float
    gain: float
    damping: float
    turn: float
    pedal: float

    def command(self, d, pos, speed, yaw, rate, ball, velocity):
        if self.side * velocity[0] > 0:
            return Controls(steer=-self.side*d*self.turn)
        eta, angle = approach(d, self.side, self.cut, pos, speed, yaw, ball, velocity)
        steer = max(-1., min(1., self.gain*angle + self.damping*rate))
        return Controls(self.pedal, steer, jump=eta < self.launch)

    def __call__(self, frame):
        m = frame.me
        return self.command(m.direction, m.pos, m.vel[1], m.yaw, m.angular[2], frame.ball, frame.velocity)


def _forecast(frame, line):
    """Try the driver's controls on a separate field. No trial state or grade."""
    arena, car = _reset(frame)
    d = frame.me.direction
    c, b = car.get_state(), arena.ball.get_state()
    for _ in range(35):
        cmd = line.command(d, c.pos.as_tuple(), c.vel.y, c.rot_mat.as_angle().yaw,
                           c.ang_vel.z, b.pos.as_tuple(), b.vel.as_tuple())
        car.set_controls(_inputs(cmd))
        arena.step(8)
        c, b = car.get_state(), arena.ball.get_state()
        if c.ball_hit_info.is_valid:
            return line.side*d*degrees(_error(b, d)), d*b.vel.y
        if d*(b.pos.y-c.pos.y) < -100:
            break
    return 180., 0.


def aim(frame, initial, launches):
    """Search either side of the initial line, then try another takeoff time."""
    best, choice = float("inf"), None
    for launch in launches:
        lo, hi = -115., 505.
        cut = max(-45., min(415., initial.cut))
        previous = None
        for _ in range(10):
            line = replace(initial, cut=cut, launch=launch)
            angle, forward = _forecast(frame, line)
            if forward > 410. and abs(angle) < best:
                best, choice = abs(angle), line
                if best < .45:
                    return choice
            if angle > 0:
                hi = cut
            else:
                lo = cut
            if hi-lo < .03:
                break
            # Interpolate only across nearby impacts. A missed contact
            # or a change of jump tick can break the local slope.
            slope = .47
            if previous and abs(angle) < 75. and abs(cut-previous[0]) > .05:
                slope = max(.15, min(1.3, (angle-previous[1])/(cut-previous[0])))
            previous = (cut, angle) if abs(angle) < 75. else None
            cut -= angle/slope
            if abs(angle) > 75. or not lo+.01 < cut < hi-.01:
                cut = (lo+hi)*.5
        if best < 1.35:
            break
    # On a high bounce off the curved lower wall, the usual run-up can
    # put the car underneath the ball before it is low enough to strike.
    if best > 1.55 and initial.pedal > .5:
        slower = aim(frame, replace(initial, pedal=.1*initial.pedal), launches)
        if slower and abs(_forecast(frame, slower)[0]) < best:
            return slower
    return choice


def demonstrate(frame, variant):
    """Offer distinct run-ups. The learner must fit its own from verified plays."""
    side = 1 if frame.ball[0] > 0 else -1
    gain = (7., 10., 5.)[variant % 3]
    cut = 104. + .78*max(0., abs(frame.velocity[0])-1620.)
    line = Return(side, cut, .22, gain, -.07*gain, 1., 1.)
    timings = (.22, .325, .155, .415, .11, .265, .46, .56, .67, .76)
    return [aim(frame, line, timings) or line] * 35
