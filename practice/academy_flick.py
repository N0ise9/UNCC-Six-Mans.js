"""Plan the catch and flick together, aiming from the observed ball drift."""
from math import degrees, dist, hypot, pi, remainder, tau

import numpy as np

from academy_finishing import _error, _inputs, _reset
from arena import Controls
from neural_ground import FLICKS, FLICK_LAUNCH, _flick
from simulation import brake_ticks, release_brake


class FlickPath(list):
    """Keep the pedal target paired with the applied inputs during practice."""
    def __init__(self, balance):
        self.balance = balance
        super().__init__()


def _advance(arena, car, state, cmd):
    """Use the same brake pulses and contact boundaries as the full field."""
    inputs = _inputs(cmd)
    car.set_controls(inputs)
    hit = state.ball_hit_info
    last = hit.tick_count_when_hit if hit.is_valid else -10
    if cmd.throttle < 0.:
        # Only the first decision can brake. There is no carried fraction.
        forward = sum(a*b for a, b in zip(state.vel.as_tuple(), state.rot_mat.forward.as_tuple()))
        ticks, _ = brake_ticks(cmd.throttle, forward)
        if ticks:
            arena.step(ticks)
        if ticks < 8:
            release_brake(car, inputs)
            arena.step(8-ticks)
    elif last >= arena.tick_count-2:
        # A sustained strike can span decisions. Update the previous
        # contact every two physics ticks, as Simulation._observe does.
        touched = False
        for _ in range(4):
            arena.step(2)
            state = car.get_state()
            hit = state.ball_hit_info
            if hit.is_valid:
                tick = hit.tick_count_when_hit
                touched |= tick >= arena.tick_count-2 and tick > last+2
                last = tick
        return state, touched
    else:
        arena.step(8)
    state = car.get_state()
    hit = state.ball_hit_info
    return state, hit.is_valid and hit.tick_count_when_hit >= arena.tick_count-8 and hit.tick_count_when_hit > last+2


def _preview(frame, skill, steer, balance, burn, side, hold, dodge=None, *, entry=None, windup=0.):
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
            # The carry has to advance under active control before jumping.
            if hold < 3 or d*(b.pos.y-caught_y) <= 75.:
                return None
            heading = c.rot_mat.as_angle().yaw
            lift = tick
        if lift is None:
            # Steer into the fall, then match the moving ball. Keep driving
            # after the first catch, even when it lands squarely on the hood.
            gap = d*(b.pos.y-c.pos.y+.25*(b.vel.y-c.vel.y))
            throttle = 1. if gap > balance or (catch is None and b.pos.z-c.pos.z < 142.) else 0.
            if tick == 0 and entry is not None:
                throttle = entry
            elif tick == 0 or tick == catch:
                throttle = max(.25, throttle)
            # A short steering pulse on the last grounded decision carries
            # yaw velocity into the jump. The whole 90 degrees must still
            # be turned in the air, measured from the takeoff heading.
            final = catch is not None and tick+1 == catch+hold
            cmd = Controls(throttle=throttle, steer=steer if tick < 2 else windup*turn if final else 0.)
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
            cmd = Controls(throttle=int(age == 2), jump=age < min(3, dodge-1) or age == dodge, boost=age < burn,
                           pitch=(1 if ninety else -1) if age == dodge else 0, yaw=yaw)
        path.append(cmd)
        previous = b.vel.as_tuple()
        c, touched = _advance(arena, car, c, cmd)
        b = arena.ball.get_state()
        if lift is None:
            if catch is None and touched:
                catch, caught_y = tick+1, b.pos.y
            if catch is not None and (not c.is_on_ground or not 122. <= b.pos.z < 215.
                                      or d*c.vel.y <= 260. or hypot(b.pos.x-c.pos.x, b.pos.y-c.pos.y) >= 98.
                                      or dist(b.vel.as_tuple()[:2], c.vel.as_tuple()[:2]) >= 320.):
                return None
        elif age >= dodge:
            # Require a clean first post-dodge strike in the preview.
            # Do not plan around an accidental later bounce.
            if touched and c.has_flipped:
                impact = b.vel.z, d*b.vel.y, dist(b.vel.as_tuple(), previous)
                if all(value > limit for value, limit in zip(impact, FLICK_LAUNCH)):
                    return degrees(rotation-angle if turn else _error(b, d)), path
                return None
            if age >= dodge+3:
                return None


def lead(frame):
    drift = frame.ball[0]-frame.me.pos[0]+frame.velocity[0]*.7
    return -frame.me.direction*drift/107.


def _challenged(frame, horizon=1.05):
    """Estimate whether an approaching car can contest the normal release."""
    for car in frame.others:
        if car.team == frame.me.team or car.demolished:
            continue
        x, y = (car.pos[i]-frame.ball[i] for i in (0, 1))
        gap = max(1., hypot(x, y))
        closing = (x*(frame.me.vel[0]-car.vel[0]) + y*(frame.me.vel[1]-car.vel[1]))/gap
        # Estimate the closing distance through the launch, allowing
        # acceleration toward the ball and room for the hitboxes.
        if closing > 0. and gap < horizon*closing + 700.*horizon**2 + 180.:
            return True
    return False


def _quick_turns(profile):
    # The standard ten-decision rotation often loses to a jumping defender.
    # Keep the controlled carry, start yawing as we leave it and test a
    # nine-decision rotation. The simulator must still find a clean strike.
    correction, balance, burn, side, _, _ = profile
    quick = correction, balance, burn, side, 3, 9
    for pedal in (None, -.375, .125):
        for windup in (1., .5):
            yield quick, pedal, windup


def _approaches(skill, frame, profiles):
    """Try a different closing speed before repeating the same steering search."""
    d = frame.me.direction
    gap = d*(frame.ball[1]-frame.me.pos[1])
    closing = d*(frame.me.vel[1]-frame.velocity[1])
    # A short feed on a fast approach drops near the rear of the hood.
    # Ease off for one input before steering under it. Keep the other
    # profiles available if the original speed is a better fit.
    short = gap < .48*closing
    rushed = skill == "flick" and _challenged(frame)
    delayed = skill == "delayed_flick" and _challenged(frame, 19/15)
    turning = skill == "flick_90" and _challenged(frame, 23/15)
    tried = set()
    for i, supplied in enumerate(profiles):
        profile = tuple(supplied[:6])
        correction, balance, burn, side, hold, dodge = profile
        if len(supplied) == 8 and abs(supplied[6]) <= 1.:
            yield profile, supplied[6], supplied[7]
        if turning and i < 24:
            # Nearly identical approaches often dominate the nearest
            # examples. Test distinct catch offsets and both turn directions.
            signature = round(correction, 3), balance, burn, side
            if signature not in tried:
                tried.add(signature)
                yield from _quick_turns(profile)
                if len(tried) <= 2:
                    yield from _quick_turns((correction, balance+5, burn, side, hold, dodge))
        if rushed and i < 8:
            # Shorten the first jump, leave a release frame and use
            # the earliest dodge after the full controlled carry.
            quick = correction, balance, burn, side, 3, 3
            yield quick, None, 0.
            yield quick, .125, 0.
        if delayed and i < 5:
            # Preserve a genuine delayed flick even when challenged.
            # Trade approach speed for room and wait the full six ticks.
            protected = correction, balance, burn, side, 3, 6
            yield protected, -1., 0.
            yield protected, -.375, 0.
        if short and i < 10:
            yield profile, .125, 0.
        yield profile, None, 0.
        if not short and i < 10:
            yield profile, .125, 0.
        if i < 6:
            yield profile, -.375, 0.
            yield profile, -1., 0.
            if skill == "delayed_flick":
                # Both delays meet the 0.4 s minimum. A higher catch
                # can lose contact before the seventh decision.
                alternate = correction, balance, burn, side, hold, 7 if dodge == 6 else 6
                yield alternate, None, 0.
                yield alternate, -.125, 0.
                yield alternate, -.625, 0.
        elif i < 18:
            yield profile, -.125, 0.


def aim(skill, frame, profiles):
    """Test supplied release profiles from the observed pose and ball drift."""
    best = None
    center = lead(frame)
    angled = skill in ("flick_45", "flick_90")
    # A learned seven-tick delay can be accurate in isolation but lose
    # the ball to a challenge. Compare actual impact times after the full
    # required wait, just as for the longer airborne turns.
    delayed = skill == "delayed_flick"
    ninety = skill == "flick_90"
    # Keep the extra search bounded. Each row gives the contest horizon
    # in decisions, the preview budget once accurate and an early exit.
    if ninety:
        horizon, budget, safe_ticks = 23, 74, 21
    elif delayed:
        horizon, budget, safe_ticks = 19, 36, 18
    else:
        horizon, budget, safe_ticks = 20, 12, 0
    contest = (angled or delayed) and _challenged(frame, horizon/15)
    early = None
    for i, (profile, entry, windup) in enumerate(_approaches(skill, frame, profiles)):
        if early is not None and (i >= budget or len(early[1]) <= safe_ticks):
            return early[1]
        correction, balance, burn, side, hold, dodge = profile
        steer = center + correction
        for _ in range(4):
            result = _preview(frame, skill, steer, balance, burn, side, hold, dodge, entry=entry,
                              windup=windup)
            if result is None:
                break
            if best is None or abs(result[0]) < abs(best[0]):
                best = result
            if abs(result[0]) < (1.95 if ninety and contest else 1.6):
                if not contest:
                    return result[1]
                if early is None or (len(result[1]), abs(result[0])) < (len(early[1]), abs(early[0])):
                    early = result
                if delayed:
                    break
            if angled:
                break
            # A small analog steering edit changes the launch by about two
            # degrees per hundredth. Re-simulate instead of assuming a hit.
            steer += result[0]/210.
    if early is not None:
        return early[1]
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
