"""Aim crossing aerials in a separate arena using only the observed launch."""
from dataclasses import replace
from itertools import product
from math import cos, degrees, hypot, pi, sin

import numpy as np

from academy_board import _pilot
from academy_finishing import _error, _inputs, _reset
from arena import Controls


FLIGHTS = ("fast_aerial", "reverse_aerial", "air_roll_shot", "wall_shot")


class Flight(list):
    """Keep the intended line or launch timing with the attempted controls."""
    def __init__(self, yaw, tilt, bank):
        super().__init__()
        self.aim = (yaw, tilt, bank)


def _scored(arena, car, d):
    arena.remove_car(car)
    base = arena.blue_score if d > 0 else arena.orange_score
    arena.step(360)
    return (arena.blue_score if d > 0 else arena.orange_score) > base


def _wall_preview(frame, trim, jump, hold, lift):
    """Jump off the wall, turn in, then adjust pitch to the crossing ball."""
    arena, car = _reset(frame)
    d = frame.me.direction
    side = 1 if frame.me.pos[0] > 0 else -1
    trim = float(np.float32(1.+trim))-1.
    path = Flight(trim, jump, hold)
    turned = False
    for i in range(18):
        before = car.get_state()
        pitch = 1. if jump <= i <= jump+1 else trim if jump+2 <= i <= jump+4 else 0.
        # Banked against the wall, yaw changes the vertical contact point.
        cmd = Controls(1., boost=True, jump=jump <= i < jump+hold, pitch=pitch,
                       yaw=-side*d*lift if jump <= i < jump+4 else 0.)
        path.append(cmd)
        car.set_controls(_inputs(cmd))
        arena.step(8)
        end, ball = car.get_state(), arena.ball.get_state()
        if end.ball_hit_info.is_valid:
            error = side*d*degrees(_error(ball, d))
            valid = (turned and not end.is_on_ground and side*before.rot_mat.forward.x < -.07
                     and abs(end.pos.x) > 3550 and ball.vel.y*d > 500)
            return error, valid and abs(error) < 8. and _scored(arena, car, d), path
        if not end.is_on_ground and pitch > .5:
            turned |= side*(before.rot_mat.forward.x-end.rot_mat.forward.x) > .02
        if d*(end.pos.y-ball.pos.y) > 140:
            break
    return (180. if side*(end.pos.x-ball.pos.x) > 0 else -180.), False, path


def _wall(frame, turn, launch, hold):
    """Vary release and launch independently where a pitch change cannot reach."""
    jumps = sorted(range(5), key=lambda i: abs(i-launch))
    # A longer jump gives the car more inward speed on a deep crossing.
    # One-frame releases on these passes often turn an accurate strike
    # into a low, slow bounce within reach of a covering defender.
    gap = abs(frame.ball[1]-frame.me.pos[1])
    holds = (2, 1) if hold >= 1.5 or gap > 920. else (1, 2)
    best = float("inf")
    # Start with a square strike. Test smaller vertical adjustments
    # before the extreme ones that change the bounce point dramatically.
    for lift, tick in product((0., -.3, .3, -.5, .5, .75, -.75), jumps):
        for length in holds:
            lo, hi = -.95, 1.
            trim = max(-.8, min(.8, turn))
            for i in range(10):
                error, valid, path = _wall_preview(frame, trim, tick, length, lift)
                cost = abs(error) + (0. if valid else 100.)
                if cost < best:
                    best, choice = cost, path
                    if best < .7:
                        return choice
                if error > 0:
                    lo = trim
                else:
                    hi = trim
                if abs(error) > 7 and i > 1:
                    break
                trim = (lo+hi)*.5
            if best < 1.45:
                return choice
    return choice


def _preview(frame, skill, turn, tilt, bank):
    arena, car = _reset(frame)
    m, d = frame.me, frame.me.direction
    fast, inverted = skill == "fast_aerial", skill == "reverse_aerial"
    if not m.grounded:
        state = car.get_state()
        state.has_jumped = state.has_double_jumped = True
        state.is_on_ground = False
        state.wheels_with_contact = (False,)*4
        car.set_state(state)
    path = Flight(turn, tilt, bank)
    rotation = upside_down = 0.
    ball = arena.ball.get_state()
    for i in range(25):
        before = car.get_state()
        if fast:
            # Release jump for one decision. Center the stick for the
            # second jump to avoid turning it into a directional dodge.
            cmd = Controls(1., boost=True, jump=i < 3 or i == 4,
                           pitch=1. if i < 4 else tilt if 5 <= i < 8 else 0.,
                           yaw=turn if i < 4 else 0.)
        else:
            heading = d*pi/2 + (turn if inverted or i < 6 else 0.)
            cmd = _pilot(before.rot_mat, before.ang_vel.as_tuple(), heading, tilt if i < 10 else 0., True)
            if inverted:
                roll = (1 if m.roll > 0 else -1) if i < 6 else 0
            else:
                roll = bank if i < 3 else -bank if i == 3 else 0
            cmd = replace(cmd, roll=roll)
        # Match the real controller's float32 encoding before previewing.
        cmd = replace(cmd, pitch=float(np.float32(1.+cmd.pitch))-1., yaw=float(np.float32(1.+cmd.yaw))-1.)
        path.append(cmd)
        car.set_controls(_inputs(cmd))
        arena.step(8)
        end = car.get_state()
        prior, ball = ball, arena.ball.get_state()
        if end.rot_mat.up.z < -.65 and cmd.boost:
            upside_down += 1/15
        if end.ball_hit_info.is_valid:
            angle = degrees(_error(ball, d))
            forward = ball.vel.y*d
            if fast:
                rising = end.pos.z > 545 and end.rot_mat.as_angle().pitch > .3 and end.vel.z > 170
                return angle, rising and forward > 450, path
            spin = hypot(*before.ang_vel.as_tuple())
            if inverted:
                aligned = upside_down > .18 and end.rot_mat.up.z < -.65 and abs(rotation) > 1. and spin < 4.8
            else:
                a = before.rot_mat.as_angle()
                lateral = ((prior.pos.y-before.pos.y)*cos(a.yaw)
                           - (prior.pos.x-before.pos.x)*sin(a.yaw))
                aligned = (abs(rotation) > .55 and lateral*sin(a.roll) > 0 and d*sin(a.yaw) > .994
                           and .55 < abs(a.roll) < 2.55 and spin < 2.5)
            if not aligned or forward <= 500 or abs(angle) > 8.:
                return angle, False, path
            # Only propose an inverted or banked finish if the forecast
            # reaches the net. The real shot still faces all the defenders.
            return angle, _scored(arena, car, d), path
        if cmd.roll:
            rotation += sum(a*b for a, b in zip(end.rot_mat.forward.as_tuple(), end.ang_vel.as_tuple()))/15
        if d*(end.pos.y-ball.pos.y) > 100:
            break
    return (180. if d*(end.pos.x-ball.pos.x) > 0 else -180.), False, path


def aim(frame, skill, turn, tilt, bank):
    """Try nearby flight paths and refine lateral control at a fixed bank."""
    if skill == "wall_shot":
        return _wall(frame, turn, tilt, bank)
    tilt = max(-.4, min(.55, tilt))
    bank = 1 if bank > 0 else -1
    banks = (bank, -bank) if skill == "air_roll_shot" else (bank,)
    trims = (0., .14, -.17) if skill == "fast_aerial" else (0., .1, -.1, .2, -.2, .3, -.3)
    best = float("inf")
    for trim in trims:
        for side in banks:
            lo, hi = -.92, .92
            u = max(-.8, min(.8, turn))
            previous = None
            for _ in range(10):
                error, valid, path = _preview(frame, skill, u, tilt+trim, side)
                cost = abs(error) + (0. if valid else 100.)
                if cost < best:
                    best, choice = cost, path
                    if best < .7:
                        return choice
                if error > 0:
                    lo = u
                else:
                    hi = u
                if hi-lo < .0001:
                    break
                candidate = (lo+hi)*.5
                if abs(error) < 70.:
                    gain = 140.
                    if previous and abs(previous[1]-u) > .0001:
                        gain = max(30., min(440., (error-previous[0])/(previous[1]-u)))
                    if lo < u+error/gain < hi:
                        candidate = u+error/gain
                    previous = error, u
                u = candidate
            if best < 1.45:
                return choice
    return choice


def demonstrate(skill, frame, variant):
    """Propose a first line or vary the pitch on an instructor retry."""
    if skill == "wall_shot":
        return _wall(frame, 0., (2., 1., 3.)[variant % 3], 1.)
    tilt = 0. if skill == "fast_aerial" else (frame.ball[2]-frame.me.pos[2]+16.)/415.
    return aim(frame, skill, 0., tilt+(0., .065, -.065)[variant % 3], -1.)
