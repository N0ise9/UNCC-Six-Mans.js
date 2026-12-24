"""Predict a contested touch or a wide clear on a separate physics field."""
from dataclasses import dataclass
from math import atan2, degrees, dist, hypot

import numpy as np
import RocketSim as rs

from academy_finishing import _reset, _inputs
from arena import Controls


PRESSURE = ("corner_clear", "challenge", "fake_challenge", "fake")
HORIZON = 28


def opponent(frame):
    return min((c for c in frame.others if c.team != frame.me.team and not c.demolished),
               key=lambda c: dist(c.pos, frame.ball), default=None)


def direction(frame):
    return frame.me.direction * (1 if frame.me.pos[0] > frame.ball[0] else -1)


@dataclass(frozen=True, slots=True)
class Timing:
    switch: int
    exit: float
    burn: int
    jump: int


@dataclass(frozen=True, slots=True)
class Move:
    first: float
    steer: float
    timing: Timing
    brake: int = HORIZON
    approach: float = 1.
    counter_style: str = "level"

    def command(self, tick):
        timing = self.timing
        steer = self.first if tick == 0 else self.steer if tick < timing.switch else timing.exit
        release = self.brake+3 if timing.jump == HORIZON else timing.jump
        throttle = self.approach if tick < self.brake else -1. if tick < release else 1.
        return Controls(throttle, steer,
                        jump=timing.jump <= tick < timing.jump+3, boost=tick >= timing.burn)


class Counter:
    """Hold the challenge line until a heavy touch is visible."""

    def __init__(self):
        self.release = None
        self.braking = False

    def command(self, move, tick, pace, incoming, gap):
        steer = move.command(tick).steer
        # Sell the challenge to within one braking distance of a safe
        # holding position. A deeper start needs a longer approach.
        self.braking |= gap < 1000.+pace*pace/7000.
        if not self.braking:
            return Controls(1., steer)
        if self.release is None:
            if incoming <= 600.:
                return Controls(-1. if pace > 120. else 0., steer)
            self.release = tick
        elapsed = tick-self.release
        jump = elapsed in (0, 2) if move.counter_style == "double" else elapsed < 3
        lift = move.counter_style == "lift" and elapsed < 4
        return Controls(1., steer, pitch=1. if lift else 0., jump=jump, boost=True)


def _forecast(name, frame, move, boosted):
    arena, car = _reset(frame)
    d = frame.me.direction
    side = d*direction(frame)
    contest = name == "challenge"
    fake = name == "fake_challenge"
    counter = Counter() if fake else None
    feint = name == "fake"
    if contest or fake or feint:
        rival = opponent(frame)
        # A deeper keeper has room to launch sooner. Estimate the jump
        # point from the spacing visible before the defender starts moving.
        block = 380.+max(0., min(60., ((rival.pos[1]-frame.ball[1])*d-810.)*3/7))
        foe = arena.add_car(rival.team)
        foe.set_state(rs.CarState(pos=rs.Vec(*rival.pos), vel=rs.Vec(*rival.vel),
                                  rot_mat=rs.Angle(yaw=rival.yaw).as_rot_mat(), boost=rival.boost,
                                  is_on_ground=True, wheels_with_contact=(True,)*4))
        foe.set_controls(rs.CarControls(throttle=.17 if fake else 0. if feint else 1., boost=boosted))
    cue = own = other = None
    backed_off = False
    me, b = car.get_state(), arena.ball.get_state()
    timing = move.timing
    changes = (0, 1, timing.switch, timing.jump, timing.jump+3, timing.burn, move.brake, move.brake+3)
    for t in range(17 if contest else HORIZON):
        if feint:
            depth = (b.pos.y-me.pos.y)*d
            if cue is None and 190 < depth < block and abs(me.pos.x-b.pos.x) < 130 and me.vel.y*d > 780:
                cue = t
                pace = me.vel.y*d
                foe.set_controls(rs.CarControls(throttle=1., jump=True))
            if cue is not None and t == cue+3:
                foe.set_controls(rs.CarControls(throttle=1.))
            if t == move.brake and cue is None:
                return 180. if depth > block else -180., False
        if (fake and cue is None and 620 < (b.pos.y-me.pos.y)*d < 1240
                and abs(me.pos.x-b.pos.x) < 240 and me.vel.y*d > 800):
            # The attacker commits in response to the approach. A scheduled
            # jump can still be too early or late to return the heavy touch.
            cue = t
            foe.set_controls(rs.CarControls(throttle=1., boost=True))
        if fake:
            car.set_controls(_inputs(counter.command(move, t, me.vel.y*d, -b.vel.y*d, (b.pos.y-me.pos.y)*d)))
        elif t in changes:
            car.set_controls(_inputs(move.command(t)))
        previous, ball = me, b
        arena.step(8)
        me, b = car.get_state(), arena.ball.get_state()
        if own is None and me.ball_hit_info.is_valid:
            own = t
        if contest or fake or feint:
            them = foe.get_state()
            if other is None and them.ball_hit_info.is_valid:
                other = t
            if cue is not None and other is None and me.vel.y*d < 120.:
                backed_off = True
            if feint and cue is not None and t >= move.brake and me.vel.y*d < pace-260.:
                backed_off = True
        if own is not None and (not contest or other is not None):
            forward = d*b.vel.y
            if contest:
                valid = (abs(own-other) <= 2 and forward > 300.
                         and dist(me.pos.as_tuple(), them.pos.as_tuple()) < 480.
                         and dist(me.pos.as_tuple(), b.pos.as_tuple()) < 390.)
            elif fake:
                valid = backed_off and other is not None and own-other >= 2 and forward > 400.
            elif feint:
                toward = degrees(atan2(side*(-b.pos.x), 5120.-d*b.pos.y))
                error = degrees(atan2(side*b.vel.x, forward))-toward
                if them.pos.z <= 160. or not backed_off or other is not None or forward < 475.:
                    return error, False
                # Coast underneath the defender. Favor one clean touch with
                # enough margin to stay above 450 uu/s throughout the escape.
                # Re-catching a slow tap makes the exit line unpredictable.
                car.set_controls(rs.CarControls())
                hit = me.ball_hit_info.tick_count_when_hit
                for _ in range(16):
                    arena.step(8)
                    me, b, them = car.get_state(), arena.ball.get_state(), foe.get_state()
                    if me.ball_hit_info.tick_count_when_hit != hit:
                        break
                    if them.ball_hit_info.is_valid:
                        break
                    if d*(b.pos.y-them.pos.y) > 160. and d*b.vel.y > 450.:
                        return error, dist(me.pos.as_tuple(), b.pos.as_tuple()) < 850.
                return error, False
            else:
                fx, fy, _ = previous.rot_mat.forward.as_tuple()
                dx = ball.pos.x - previous.pos.x
                dy = ball.pos.y - previous.pos.y
                valid = forward > 850. and fx*dx+fy*dy > .45*hypot(dx, dy)
            return degrees(atan2(side*b.vel.x, forward)), valid
        if d*(b.pos.y-me.pos.y) < -120:
            break
    return (180. if side*(me.pos.x-b.pos.x) < 0 else -180.), False


def _timings(name, profiles):
    """Check neighbouring controller ticks across discrete jump and brake transitions."""
    yield from profiles
    seen = {(timing, brake) for timing, brake, *_ in profiles}
    for timing, brake, estimate, initial in profiles:
        if name == "fake":
            alternates = ((timing, brake+delta) for delta in (-1, 1))
        elif name == "fake_challenge":
            # Earlier courses learned a single turn duration. Search
            # either side of it when a moving pass shifts the contact.
            alternates = ((Timing(timing.switch+delta, exit_turn, HORIZON, HORIZON), HORIZON)
                          for delta, exit_turn in ((1, timing.exit), (0, -.3), (-1, timing.exit),
                                                   (2, timing.exit), (0, -.15))
                          if 3 <= timing.switch+delta <= 8)
        elif name == "challenge":
            alternates = ((Timing(timing.switch, timing.exit, timing.burn, timing.jump+delta), brake)
                          for delta in (-1, 1, -2, 2))
        else:
            return
        for new, start in alternates:
            if (new, start) not in seen:
                seen.add((new, start))
                yield new, start, estimate, initial


def aim(name, frame, profiles, boosted=False, tolerance=.65):
    """Search either wing on a 50/50. Keep a clear or heavy return straight."""
    sign = direction(frame)
    choice, best = None, float("inf")
    # On wide fakes full throttle can leave too little braking distance.
    # Try nearby approach speeds if the learned brake timings put contact
    # between two decisions. The keeper still has to commit to the shot.
    paces = (1., .75, .875, .625) if name == "fake" else (1.,)
    styles = ("level", "lift", "double") if name == "fake_challenge" else ("level",)
    sweeps = ((profile, pace, style) for pace in paces for style in styles
              for profile in _timings(name, profiles))
    for (timing, brake, estimate, initial), pace, style in sweeps:
        # After selling the fake and braking, power the return under the
        # keeper before the second defender arrives. Release on contact.
        burn = brake+3 if name == "fake" else timing.burn
        physical = Timing(timing.switch, timing.exit*sign, burn, timing.jump)
        for target in ((-60., 60.) if name == "challenge" else (0.,)):
            lo, hi = (-.5 if name == "fake" else 0.), 1.
            turn = max(.005, min(.995, estimate))
            for _ in range(12):
                steer = float(np.float32(1.+sign*turn))-1.
                move = Move(initial*sign if initial is not None else steer, steer, physical, brake,
                            approach=pace, counter_style=style)
                angle, valid = _forecast(name, frame, move, boosted)
                if valid and abs(angle-target) < best:
                    best, choice = abs(angle-target), move
                    if best < tolerance:
                        return choice
                if angle > target:
                    hi = turn
                else:
                    lo = turn
                turn = .5*(lo+hi)
            if best < 1.5:
                return choice
    return choice


class Approach:
    """In a contest, observe the rival's first acceleration before choosing the cut."""

    def __init__(self, name, frame, profiles, tolerance=.65):
        self.name, self.start, self.profiles = name, frame, profiles
        self.tolerance = tolerance
        self.cut = None
        self.counter = Counter() if name == "fake_challenge" else None
        self.finished = False

    def drive(self, frame, tick):
        if tick >= HORIZON or frame.me.demolished:
            return None
        self.finished |= frame.touched
        if self.finished:
            if self.name == "fake":
                return Controls()
            return Controls(1.) if self.name == "corner_clear" else None
        if self.name == "challenge":
            if tick == 0:
                return Controls(1., direction(self.start)*self.profiles[0][3])
            if tick == 1:
                rival = opponent(frame)
                if rival is None:
                    return None
                # A small pad can add 12 boost during the same frame the
                # rival spends 2.2. At this approach speed full throttle
                # gains ~42 uu/s per decision, boost gains ~107 uu/s.
                previous = opponent(self.start)
                closing_gain = (previous.vel[1]-rival.vel[1])*self.start.me.direction
                boosted = closing_gain > 75. or rival.boost < previous.boost-.5
                self.cut = aim(self.name, self.start, self.profiles, boosted, self.tolerance)
        elif tick == 0:
            self.cut = aim(self.name, self.start, self.profiles, tolerance=self.tolerance)
        if self.cut and self.counter:
            d = frame.me.direction
            return self.counter.command(self.cut, tick, frame.me.vel[1]*d, -frame.velocity[1]*d,
                                        (frame.ball[1]-frame.me.pos[1])*d)
        return self.cut.command(tick) if self.cut else None


def demonstrate(name, frame, variant):
    """Try different release, countersteer and boost timings in practice."""
    if name == "corner_clear":
        timings = [(8, -1., 0, HORIZON), (6, 0., 6, HORIZON), (8, 0., 5, HORIZON),
                   (9, -1., 0, HORIZON), (9, 0., 2, HORIZON), (7, -1., 3, HORIZON),
                   (10, -1., 3, HORIZON), (7, 0., 3, HORIZON), (8, -.5, 5, HORIZON)]
    elif name == "challenge":
        timings = [(6, 0., HORIZON, 7), (6, 0., 8, 7), (6, -1., HORIZON, 8), (8, 0., 2, 8),
                   (6, 0., 3, 7), (7, -.5, 3, 8), (6, 0., 5, 9), (8, -1., 1, 8),
                   (7, 0., 1, 9), (8, 0., 7, 10)]
    elif name == "fake_challenge":
        timings = [(5, 0., HORIZON, HORIZON), (5, -.3, HORIZON, HORIZON), (6, 0., HORIZON, HORIZON)]
    else:
        timings = [(4, 0., HORIZON, HORIZON), (5, -.25, HORIZON, HORIZON),
                   (3, 0., HORIZON, HORIZON), (6, -.9, HORIZON, HORIZON),
                   (5, -.5, HORIZON, HORIZON), (4, -.6, HORIZON, HORIZON)]
    i = variant % 3
    brake = HORIZON
    if name == "fake":
        gap = frame.me.direction*(frame.ball[1]-frame.me.pos[1])
        brake = round((gap-340.)*15/(abs(frame.me.vel[1])+115.))
    profiles = [(Timing(*timing), brake+offset,
                 .5, .8 if name == "challenge" else None)
                for offset in ((0, -1, 1, -2, 2) if name == "fake" else (0,))
                for timing in timings[i:]+timings[:i]]
    driver = Approach(name, frame, profiles, (1.2, .4, .15)[i])
    return [lambda f, tick=tick: driver.drive(f, tick) or Controls(1.) for tick in range(HORIZON)]
