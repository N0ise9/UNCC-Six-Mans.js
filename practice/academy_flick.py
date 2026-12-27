"""Plan the catch and flick together, aiming from the observed ball drift."""
from math import degrees, dist, hypot, pi, remainder, tau

import numpy as np

from academy_finishing import _error, _inputs, _reset
from arena import Controls
from neural_ground import FLICKS, _flick


class FlickPath(list):
    """Keep the pedal target paired with the applied inputs during practice."""
    def __init__(self, balance):
        self.balance = balance
        super().__init__()


def _preview(frame, skill, steer, balance, burn, side, hold, dodge=None):
    """Project one proposal. The actual drill still checks every player and touch."""
    arena, car = _reset(frame)
    d = frame.me.direction
    ninety = skill == "flick_90"
    if dodge is None:
        dodge = {"flick": 4, "delayed_flick": 7, "flick_45": 7, "flick_90": 10}[skill]
    turn = 0 if skill in ("flick", "delayed_flick") else side
    angle = pi/2 if ninety else pi/4
    # Quantize analog labels the same way the Academy stores demonstrations.
    steer = float(np.float32(1. + min(1., max(-1., steer)))) - 1.
    catch = lift = None
    path = FlickPath(balance)
    c, b = car.get_state(), arena.ball.get_state()
    for tick in range(28):
        if catch is not None and tick == catch+hold:
            heading = c.rot_mat.as_angle().yaw
            lift = tick
        if lift is None:
            # Steer into the fall, then match the moving ball. Keep driving
            # after the first catch, even when it lands squarely on the hood.
            gap = d*(b.pos.y-c.pos.y+.25*(b.vel.y-c.vel.y))
            throttle = 1. if gap > balance or (catch is None and b.pos.z-c.pos.z < 142.) else 0.
            if tick == 0 or tick == catch:
                throttle = max(.25, throttle)
            cmd = Controls(throttle=throttle, steer=steer if tick < 2 else 0.)
        else:
            age = tick-lift
            yaw = 0.
            if age == dodge:
                yaw = -turn
                rotation = abs(remainder(c.rot_mat.as_angle().yaw-heading, tau))
            elif turn and age < dodge:
                left = (dodge-age)/15
                projected = remainder(c.rot_mat.as_angle().yaw-heading, tau)+left*c.ang_vel.z
                if angle-turn*projected > .25*left:
                    yaw = turn
            cmd = Controls(throttle=int(age == 2), jump=age < 3 or age == dodge, boost=age < burn,
                           pitch=(1 if ninety else -1) if age == dodge else 0, yaw=yaw)
        path.append(cmd)
        car.set_controls(_inputs(cmd))
        previous = b.vel.as_tuple()
        last = c.ball_hit_info.tick_count_when_hit if c.ball_hit_info.is_valid else -10
        arena.step(8)
        c, b = car.get_state(), arena.ball.get_state()
        hit = c.ball_hit_info
        touched = (hit.is_valid and hit.tick_count_when_hit >= arena.tick_count-8
                   and hit.tick_count_when_hit > last+2)
        if lift is None:
            if catch is None and touched:
                catch = tick+1
            if catch is not None and (hypot(b.pos.x-c.pos.x, b.pos.y-c.pos.y) >= 98.
                                      or dist(b.vel.as_tuple()[:2], c.vel.as_tuple()[:2]) >= 320.):
                return None
        elif age >= dodge:
            if (touched and c.has_flipped and b.vel.z > 240. and d*b.vel.y > 1150.
                    and dist(b.vel.as_tuple(), previous) > 400.):
                return degrees(rotation-angle if turn else _error(b, d)), path
            if age >= dodge+3:
                return None


def lead(frame):
    drift = frame.ball[0]-frame.me.pos[0]+frame.velocity[0]*.7
    return -frame.me.direction*drift/107.


def aim(skill, frame, profiles):
    """Test supplied release profiles from the observed pose and ball drift."""
    best = None
    center = lead(frame)
    for correction, balance, burn, side, hold, dodge in profiles:
        steer = center + correction
        for _ in range(4):
            result = _preview(frame, skill, steer, balance, burn, side, hold, dodge)
            if result is None:
                break
            if best is None or abs(result[0]) < abs(best[0]):
                best = result
                if abs(result[0]) < 1.6:
                    return best[1]
            if skill in ("flick_45", "flick_90"):
                break
            # A small analog steering edit changes the launch by about two
            # degrees per hundredth. Re-simulate instead of assuming a hit.
            steer += result[0]/210.
    return best[1] if best is not None else None


def _proposals(skill, frame, variant):
    # At carry speeds a steering pulse over two decisions shifts the launch
    # by roughly 107 units per full input. Vary the catch depth and how long
    # to settle on the hood, especially for the delayed release.
    angled = skill in ("flick_45", "flick_90")
    tucked = frame.me.direction*(frame.ball[1]-frame.me.pos[1]) < 48.
    for i in range(20):
        j = i+variant*20
        correction = (.38 if angled else .29)*((j*.618034+.5)%1-.5)
        balance = (54, 46, 59, 65 if angled else 72)[j%4]
        burn = 2 if j%3 == 1 else 3
        side = 1 if j%2 else -1
        # A ball tucked behind the nose can need an extra settling decision
        # before turning under it. Keep the shorter release available too.
        hold = 4 if (angled and tucked and j%2 == 0) or (not angled and j%5 in (1, 3)) else 3
        yield correction, balance, burn, side, hold, None


def demonstrate(skill, frame, variant):
    """Choose a line from the drift, then correct against the projected exit."""
    return aim(skill, frame, _proposals(skill, frame, variant)) or _flick(skill, variant)
