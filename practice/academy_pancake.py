"""Align the axle midpoint with a moving wall pin, using native reset timing."""
from dataclasses import replace
from math import cos, dist, hypot, pi

import numpy as np

from academy_finishing import _inputs, _reset
from academy_metrics import _wheel_angle
from academy_resets import _axis
from academy_trick_aim import TrickAim, _plans
from arena import Controls, Frame
from neural_air import controlled_exit, wheel_aim
from simulation import _observe


class Pin(list):
    def __init__(self, trim, lead):
        self.pin = trim, lead

        def drive(frame):
            # Once all four wheels grip, rolling harder can reverse
            # the bank. Brake out of the pin to unload the suspension.
            # A fast rebound needs the brake and counter-roll together.
            if frame.flip_available and hypot(*frame.me.angular) < 3.6:
                return Controls(throttle=-1.)
            x, y, z = frame.ball
            target = replace(frame, ball=(x, y+frame.me.direction*lead, z))
            cmd = wheel_aim(target, wall=True, trim=trim)
            brake = frame.flip_available and abs(frame.velocity[0]) > 420.
            return Controls(throttle=-1. if brake else 0., pitch=_axis(cmd.pitch),
                            yaw=_axis(cmd.yaw), roll=_axis(cmd.roll))

        super().__init__([drive]*18)


def _preview(frame, line):
    """Preview contact at 120 Hz and the airborne exit at controller cadence."""
    arena, car = _reset(frame)
    state = car.get_state()
    state.is_on_ground = False
    state.wheels_with_contact = (False,)*4
    state.has_jumped = state.has_double_jumped = True
    car.set_state(state)
    ball = arena.ball.get_state()
    turn, error = 0., 180.
    aligned = pinned = False
    touch, last = -5, -10
    for i, drive in enumerate(line):
        old = _observe(car, state)
        cmd = drive(Frame(i/15, old, (), ball.pos.as_tuple(), ball.vel.as_tuple(),
                          flip_available=state.has_flip_or_jump()))
        car.set_controls(_inputs(cmd))
        if abs(state.pos.x-ball.pos.x) < 180:
            for tick in range(8):
                arena.step(1)
                current = car.get_state()
                hit = current.ball_hit_info
                # Persistent wheel contact is one touch. Use the same
                # two-tick separation as the observed simulation.
                if tick % 2 and hit.is_valid:
                    at = hit.tick_count_when_hit
                    if at >= arena.tick_count-2 and at > last+2:
                        touch = i
                    last = at
                if not state.has_flip_or_jump() and current.has_flip_or_jump():
                    error = _wheel_angle(_observe(car, state), ball.pos.as_tuple())
                state, ball = current, arena.ball.get_state()
        else:
            arena.step(8)
            state, ball = car.get_state(), arena.ball.get_state()
        me = _observe(car, state)
        wheels = sum(state.wheels_with_contact)
        gap = dist(me.pos, ball.pos.as_tuple())
        if touch < 0 and not wheels:
            if abs(cmd.roll) > .5:
                turn += max(0., abs(cos(old.roll))-abs(cos(me.roll)))
            aligned |= (turn > .3 and abs(state.pos.x-ball.pos.x) < 210
                        and state.rot_mat.up.x*state.pos.x < -.85*abs(state.pos.x)
                        and hypot(*me.angular) < 4)
        wall = abs(state.pos.x) < 3970 and abs(ball.pos.x) > 3950 and 350 < state.pos.z < 1690
        pinned |= aligned and wall and wheels >= 2 and gap < 150
        if (pinned and i-touch <= 2 and gap < 220 and wall
                and state.got_flip_reset() and not state.is_on_ground
                and abs(ball.vel.x) < 420 and controlled_exit(me, cmd)):
            return error
        if i-touch > 2 and touch >= 0 and gap > 200:
            break
    return 180.


def aim(key, frame, profiles):
    best, tried = float("inf"), set()
    x, y, z = frame.me.pos
    nearby = tuple(replace(frame, me=replace(frame.me, pos=(x+delta, y, z))) for delta in (-.15, .15))

    def try_line(trim, lead):
        nonlocal best, choice
        if (trim, lead) in tried:
            return
        tried.add((trim, lead))
        line = Pin(trim, lead)
        error = _preview(frame, line)
        if error <= 2. and error < best:
            # A fraction of a unit of runway can move wheel acquisition
            # across a physics tick. Favor pins that still work either
            # side of the predicted contact over one lucky wheel impulse.
            margins = [_preview(other, line) for other in nearby]
            misses = sum(e > 2. for e in margins)
            error = max(error, *margins) if not misses else 2.*misses + error
        elif error > 2.:
            # Keep the best nominally valid line when no contact has
            # margin on both sides. A failed pin cannot displace it.
            error += 6.
        if error < best:
            best, choice = error, line

    choice = None
    for params in profiles:
        try_line(*params)
        if best < 1.55:
            return choice
    # Continue the search around the nearest successful banks. A reset
    # can disappear completely between adjacent suspension contacts.
    pivot, base = choice.pin
    grid = [(trim, lead) for trim in (-.05, -.1, 0., .05, .12, .2)
            for lead in (-4., 0., 4., 8., -8.)]
    for trim, lead in sorted(grid, key=lambda pair: abs(pair[0]-pivot)+abs(pair[1]-base)/110.):
        try_line(trim, lead)
        if best < 1.55:
            return choice
    for step in (.04, .02, .01):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            trim, lead = choice.pin
            try_line(trim+dx*step, lead+dy*step*110.)
            if best < 1.25:
                return choice
    return choice


def demonstrate(frame, variant):
    trims = (.10, 0., -.10)
    order = trims[variant % 3:] + trims[:variant % 3]
    return aim("pancake", frame, [(trim, 0.) for trim in order])


class PancakeAim(TrickAim):
    keys = ("pancake",)
    label = "pin"

    @staticmethod
    def features(frame):
        car = frame.me
        side = 1 if car.pos[0] > 0 else -1
        return (abs(frame.ball[0]-car.pos[0])/100., abs(car.roll), side*(car.yaw-pi/2))


def _profiles(key, frame, bank):
    order = np.argsort(np.sum((bank[:, :3]-PancakeAim.features(frame))**2, axis=1))
    return list(dict.fromkeys(tuple(bank[i, 3:5]) for i in order))[:6]


def plan_pancake(actor, states):
    model = getattr(getattr(actor, "actor", actor), "pancake_aim", None)
    return _plans(model, states, aim, _profiles)
