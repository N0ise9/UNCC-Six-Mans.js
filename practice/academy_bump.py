"""Forecast a powered carry, then break away into a jumping goalkeeper."""
from math import atan2, degrees, dist, hypot, remainder, tau

import numpy as np

from academy_finishing import _inputs, _reset
from arena import Controls
from neural_bump import challenge, covered
from neural_trials import _car


def _axis(value):
    return float(np.float32(1.+max(-1., min(1., value))))-1.


def _line(frame, keeper, steer, launch, boost, lift, brake, dive):
    arena, car = _reset(frame)
    d = frame.me.direction
    rival = arena.add_car(keeper.team)
    rival.set_state(_car(*keeper.pos, keeper.yaw, 0., keeper.boost))
    score = arena.blue_score if d > 0 else arena.orange_score
    jump = None
    path = []
    last = first = last_touch = None
    count = 0
    separated = False
    state, ball = car.get_state(), arena.ball.get_state()
    for i in range(42):
        pitch = (lift if launch <= i < launch+2 else brake if i == launch+2
                 else -1. if dive <= i < dive+4 else 1. if dive+4 <= i < dive+7 else 0.)
        cmd = Controls(1., steer if not i else 0., pitch=pitch, jump=launch <= i < launch+3,
                       boost=i >= boost)
        path.append(cmd)
        defender = rival.get_state()
        if jump is None and 0 < (defender.pos.y-ball.pos.y)*d < .40*ball.vel.y*d:
            jump = i
        elapsed = i-jump if jump is not None else -1
        rival.set_controls(_inputs(challenge(elapsed)))
        car.set_controls(_inputs(cmd))
        before, old = state, ball
        arena.step(8)
        state, ball, goal = car.get_state(), arena.ball.get_state(), rival.get_state()
        if goal.ball_hit_info.is_valid or (state.is_on_ground and i > launch):
            break
        hit = state.ball_hit_info
        touched = hit.is_valid and hit.tick_count_when_hit != last
        gap = dist(state.pos.as_tuple(), ball.pos.as_tuple())
        if touched:
            last, last_touch = hit.tick_count_when_hit, i
            if not count or separated:
                if state.pos.z < 135 or ball.pos.z-state.pos.z < 35:
                    break
                if not count:
                    first = i
                elif i-first < 5:
                    break
                count += 1
            separated = False
        else:
            separated |= gap > 185
        if count == 1 and gap > 445 or not count and i > 15:
            break
        if not goal.is_demoed and goal.vel.y*d < 250 and d*(defender.pos.y-state.pos.y) > 65:
            continue
        dx, dy = defender.pos.x-before.pos.x, defender.pos.y-before.pos.y
        vx, vy = before.vel.x, before.vel.y
        error = degrees(atan2(dx*vy-dy*vx, dx*vx+dy*vy))
        if (count < 2 or elapsed < 0 or not separated or i-last_touch < 3
                or old.pos.z-before.pos.z <= 80 or abs(error) > 1.65 or before.pos.z <= 55
                or d*(defender.pos.y-old.pos.y) <= 0 or (not goal.is_demoed and goal.vel.y*d < 300)):
            return error, None
        if not covered(keeper.team, defender, old, elapsed):
            return error, None
        car.set_controls(_inputs(Controls()))
        rival.set_controls(_inputs(Controls()))
        for _ in range(24):
            arena.step(8)
            hit = car.get_state().ball_hit_info
            if rival.get_state().ball_hit_info.is_valid or hit.tick_count_when_hit != last:
                break
            if (arena.blue_score if d > 0 else arena.orange_score) > score:
                return error, path
        return error, None
    return None, None


def aim(frame, keeper, profiles):
    """Refine the turn against the projected pre-collision approach angle."""
    slip = remainder(atan2(frame.me.vel[1], frame.me.vel[0])-frame.me.yaw, tau)
    for launch, boost, lift, brake, dive in profiles:
        turn = 9.*slip
        prev = None
        for _ in range(5):
            turn = _axis(turn)
            error, path = _line(frame, keeper, turn, launch, boost, lift, brake, dive)
            if path:
                # Car contact resolution can depend on native body order.
                # Rebuild the pair and reject a line that only stays clear
                # in one ordering, even if the first run scored.
                _, repeat = _line(frame, keeper, turn, launch, boost, lift, brake, dive)
                if repeat:
                    return path
            if error is None or abs(error) < .08:
                break
            slope = -100.
            if prev and abs(turn-prev[0]) > .00001:
                value = (error-prev[1])/(turn-prev[0])
                if abs(value) > 15.:
                    slope = value
            prev = turn, error
            turn -= max(-.12, min(.12, error/slope))
    return []


def intercept(frame, variant):
    keeper = next(c for c in frame.others if c.team != frame.me.team)
    # Estimate when to start boosting from the closing speed of the lob.
    pace = hypot(*frame.me.vel[:2])-hypot(*frame.velocity[:2])
    delay = 8 if pace > 325 else 9
    timing = 15 if delay == 8 else 19 if pace < 250 else 16
    options = (0., .02, -.02, .04, -.04, .06, .09, .125, -.12, -.18)
    trims = options[variant:]+options[:variant]
    profiles = ((2, begin, 1., _axis(trim), timing+offset)
                for begin in (delay, delay+1, delay-1)
                for trim in trims for offset in (0, -1, 1, -2, 2, -3, 3))
    return aim(frame, keeper, profiles) + [Controls()]*26
