"""Practice wheel resets, including a second reset after an airborne stall."""
from math import cos, dist, hypot, pi, remainder, sin, tau

import numpy as np
import RocketSim as rs

from academy_finishing import _inputs, _reset
from academy_metrics import _wheel_angle
from arena import Controls, Frame
from neural_air import _roll_rate, controlled_exit, wheel_aim
from simulation import _observe


def approach(sim, slot, rng, level):
    """Enter the return lane from below with both jumps already spent."""
    d = 1 if slot % 2 == 0 else -1
    car = sim._cars[slot].get_state()
    b = sim._arena.ball.get_state()
    u = rng.uniform
    # Match the pass horizontally while closing from below. A single
    # reset's arbitrary crossing pass rarely stays within range of a stall.
    side = rng.choice((-1, 1))
    pace = u(641-48*level, 675+60*level)
    rise = u(206-10*level, 215+12*level)
    drift = u(-1., 1.) * (12 + 80*level)
    b.vel = rs.Vec(drift, d*pace, rise)
    b.pos = rs.Vec(b.pos.x, b.pos.y, u(925, 1210))
    # Vary entry depth and closing speed together. The impact should
    # follow the roll and counter-roll, with time to control the rebound.
    height = u(292-9*level, 306+9*level)
    car.pos = rs.Vec(b.pos.x-.003*drift, b.pos.y-d*(9.5 + .003*(pace-650)), b.pos.z-height)
    car.vel = rs.Vec(drift, d*pace, rise+450+(height-299.35)/.45)
    lean = u(2.45, 2.48+.04*level)
    car.rot_mat = rs.Angle(yaw=d*pi/2, roll=side*lean).as_rot_mat()
    sim._cars[slot].set_state(car)
    sim._arena.ball.set_state(b)
    sim._observe()


def _axis(value):
    return float(np.float32(1.+max(-1., min(1., value))))-1.


def demonstrate(frame, variant):
    timings = (10, 9, 11, 12)
    times = timings[variant % 3:] + timings[:variant % 3]
    return aim(frame, ((wait, pitch, roll) for pitch in (-.04, .05, -.12, .13, -.21)
                       for wait in times for roll in (-.14, -.08)))


class SinglePlan(list):
    """Apply a wheel approach to the current pass and control the exit spin."""
    def __init__(self, frame, pitch, bank, brake, pedal, approach=0.):
        # A separate late throttle trims relative speed without changing
        # the initial roll. Earlier four-value profiles coast after 0.4 s.
        self.params = pitch, bank, brake, pedal, approach

        def drive(f):
            if f.flip_available:
                # Once stable, release the stick. Continuing to chase a
                # small residual roll can reverse the spin on separation.
                if hypot(*f.me.angular) < 3.6:
                    return Controls()
                # A moving pass can transfer spin on every axis. Counter the
                # wheel impulse in the car's own frame without using the flip.
                m = f.me
                axes = rs.Angle(yaw=m.yaw, pitch=m.pitch, roll=m.roll).as_rot_mat()
                def rate(axis):
                    return sum(a*b for a, b in zip(m.angular, axis.as_tuple()))
                # Near zero roll rate a tiny countersteer can reverse the
                # rotation as the wheels separate. Keep damping pitch and yaw.
                roll = .3*rate(axes.forward)
                return Controls(roll=_axis(roll) if abs(roll) >= .08 else 0., pitch=_axis(.5*rate(axes.right)),
                                yaw=_axis(-.55*rate(axes.up)))
            # On short approaches, counter-roll before full inversion.
            # The wheel impulse must not be what arrests a spinning car.
            cmd = wheel_aim(f, trim=pitch, bank_trim=bank+brake*_roll_rate(f.me))
            return Controls(roll=_axis(cmd.roll), pitch=_axis(cmd.pitch), yaw=_axis(cmd.yaw),
                            throttle=pedal if f.time-frame.time < .4 else approach)
        super().__init__([drive]*22)


def refine(frame, profiles, target):
    """Keep the best actual wheel recovery while varying speed and alignment."""
    best, choice = float("inf"), None
    seen = set()
    ranked = []

    def try_line(params):
        nonlocal best, choice
        path = SinglePlan(frame, *params)
        if path.params in seen:
            return False
        seen.add(path.params)
        cost = _forecast(frame, path, single=True)
        if cost < best:
            best, choice = cost, path
        ranked.append((cost, path.params))
        return best < target

    for params in profiles:
        if try_line(params):
            return choice

    # Rapid crossing passes can spin the car out even on a centered
    # reset. Adjust the air throttle before the wheels reach the ball.
    if best > target:
        for _, params in sorted(ranked)[:8]:
            for pedal in (-1., -.5, .5, 1.):
                if try_line((*params[:4], pedal)):
                    return choice
    if best < 180.:
        for step in (.04, .02, .01, .005):
            for axis in (0, 1):
                for sign in (-1, 1):
                    trial = list(choice.params)
                    trial[axis] += sign*step
                    if try_line(trial):
                        return choice
    return choice


def single(frame, variant):
    """Correct pitch and bank against the projected first wheel contact."""
    def plan(*params):
        return SinglePlan(frame, *params)

    trims = (-.06, 0., -.12)
    pitch, bank, brake, pedal = trims[variant % 3], 0., 0., 0.
    best = _forecast(frame, plan(pitch, bank, brake, pedal), single=True)
    if best > 2. and variant % 3 != 1:
        # Adjust the relative approach speed when changing wheel angles
        # alone can't bring the exit spin under control. Vary the search
        # order on retries and keep one pure angle search in case a
        # marginal speed correction fails on the field.
        options = ((.035, 0.), (0., -1.), (0., .25), (.065, 0.), (0., .5), (0., -.5))
        offset = variant % 3
        for params in ((p, b, k, t) for k, t in options[offset:]+options[:offset]
                       for p in (pitch, -.02) for b in (0., -.04, .04)):
            error = _forecast(frame, plan(*params), single=True)
            if error < best:
                best, (pitch, bank, brake, pedal) = error, params
                if best < 1.5:
                    break
    for step in (.08, .04, .02, .01):
        for dp, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if best < 1.5:
                return plan(pitch, bank, brake, pedal)
            trial = pitch+dp*step, bank+db*step
            error = _forecast(frame, plan(*trial, brake, pedal), single=True)
            if error < best:
                best, (pitch, bank) = error, trial
    if best > 1.5:
        # Retime the speed correction on the original instructor line.
        return refine(frame, [(pitch, bank, brake, pedal)], 1.5)
    return plan(pitch, bank, brake, pedal)


def _forecast(frame, path, *, single=False, returning=False):
    """Rank wheel alignment and exit control on an isolated field."""
    arena, car = _reset(frame)
    state = car.get_state()
    state.is_on_ground = False
    state.wheels_with_contact = (False,)*4
    # A second approach starts after a measured reset, with its dodge
    # still available. The first approach always starts with both spent.
    state.has_jumped = state.has_double_jumped = not returning
    car.set_state(state)
    error = 0.
    hits = int(returning)
    spent = False
    if single:
        settled = False
        initial_up = cos(frame.me.roll)*cos(frame.me.pitch)
        contact = None
    for i, cmd in enumerate(path[:39]):
        b = arena.ball.get_state()
        if callable(cmd):
            cmd = cmd(Frame(i/15, _observe(car, state), (), b.pos.as_tuple(), b.vel.as_tuple(),
                            flip_available=state.has_flip_or_jump()))
        car.set_controls(_inputs(cmd))
        if not state.has_flip_or_jump() and dist(b.pos.as_tuple(), state.pos.as_tuple()) < 170:
            for tick in range(8):
                arena.step(1)
                current = car.get_state()
                if current.has_flip_or_jump():
                    if hits and not spent:
                        return 180.
                    error = max(error, _wheel_angle(_observe(car, state), b.pos.as_tuple()))
                    hits += 1
                    acquired = i
                    if tick < 7:
                        arena.step(7-tick)
                    break
                state, b = current, arena.ball.get_state()
        else:
            arena.step(8)
        state = car.get_state()
        if single:
            # Wheel acquisition and body contact can be a decision apart.
            # Freeze approach quality at the last free-flight sample, just
            # as the lesson does, then allow two decisions for recovery.
            if contact is None and state.ball_hit_info.is_valid:
                contact = i
            if contact is not None and i > contact+2:
                break
            if not hits and contact is None and not any(state.wheels_with_contact):
                gap = dist(state.pos.as_tuple(), arena.ball.get_state().pos.as_tuple())
                up = state.rot_mat.up.z
                settled = (gap < 210 and initial_up-up >= .18 and up < -.7
                           and hypot(*state.ang_vel.as_tuple()) < 3.9)
            if not hits:
                continue
            if not settled:
                return 180.
            if contact is not None and state.got_flip_reset() and not state.is_on_ground:
                # A forecast can differ slightly from the actual wheel
                # impulse. Rank the available margin instead of clamping
                # very different exits to an identical two-degree score.
                speed = hypot(*state.ang_vel.as_tuple())
                cost = error + 8.*max(0., speed-2.65)**2
                if controlled_exit(_observe(car, state), cmd):
                    return cost if error <= 2. else 10. + error
                if i >= acquired+2:
                    # A real reset with excess spin is still a useful
                    # direction to refine. It cannot outrank a clean one.
                    return 10. + min(160., cost)
            if i >= acquired+2:
                break
        if cmd.jump:
            spent = state.has_flipped and not state.has_flip_or_jump()
            if not spent:
                return 180.
        if hits == 2 and not state.is_on_ground:
            if state.got_flip_reset() and hypot(*state.ang_vel.as_tuple()) < 3.6:
                return error
            break
        if not single and i > 9 and not hits:
            break
    return 180.


def _retime(frame, side, wait, pitch, roll):
    """Adapt the stall to the actual wheel impulse and the returning ball."""
    best, choice = 180., (wait, pitch, roll)
    for dt in (0, -1, 1, -2, 2):
        if wait+dt < 1:
            continue
        for dp in (0., .04, -.04, .08, -.08):
            for dr in (0., -.04, .04):
                trial = wait+dt, pitch+dp, roll+dr
                error = _forecast(frame, [_balance(side, *trial)]*39, returning=True)
                if error < best:
                    best, choice = error, trial
                    if best < 1.:
                        return choice
    return choice


class Return(list):
    def __init__(self, side, strength, params):
        self.params = params
        first = None
        balance = _balance(side, *params)

        def follow(frame):
            nonlocal first, balance
            if first is None and frame.flip_available:
                first = frame.time
            # Let the wheels separate and the initial spin settle. A
            # small change in the impulse now moves the second contact
            # several units, even on a perfectly centered first reset.
            if first is not None and frame.flip_available and round((frame.time-first)*15) == 5:
                wait, pitch, roll = params
                updated = _retime(frame, side, wait-5, pitch, roll)
                balance = _balance(side, *updated)
            return balance(frame)

        super().__init__(_launch(side, strength) + [follow]*47)


def aim(frame, profiles):
    side = 1 if frame.me.roll > 0 else -1
    strength = (pi-abs(frame.me.roll))/(pi-2.45)
    best, choice = float("inf"), None
    for params in profiles:
        error = _forecast(frame, plan(side, strength, *params))
        if error < best:
            best, choice = error, params
            if best < 1.25:
                break
    if 1.5 < best < 25.:
        for step in (.06, .025, .01):
            for axis in (1, 2):
                for direction in (-1., 1.):
                    trial = list(choice)
                    trial[axis] += direction*step
                    error = _forecast(frame, plan(side, strength, *trial))
                    if error < best:
                        best, choice = error, tuple(trial)
                        if best < 1.2:
                            return Return(side, strength, choice)
    return Return(side, strength, choice)


def _launch(side, strength):
    return ([Controls(roll=_axis(side*strength))]*3 +
            [Controls(roll=_axis(-side*strength))]*2)


def plan(side, strength, wait, pitch_bias, roll_bias):
    return _launch(side, strength) + [_balance(side, wait, pitch_bias, roll_bias)]*47


def _balance(side, wait, pitch_bias, roll_bias):
    first = None

    def balance(f):
        nonlocal first
        m = f.me
        if first is None:
            if not f.flip_available:
                return Controls()
            first = f.time
        delta = round((f.time-first)*15)
        if delta == wait:
            return Controls(jump=True, roll=side, yaw=-side)
        if delta > wait and f.flip_available:
            return Controls()
        wx, wy, _ = m.angular
        spin = wx*cos(m.yaw)+wy*sin(m.yaw)
        tilt = wx*sin(m.yaw)-wy*cos(m.yaw)
        height = max(110., f.ball[2]-m.pos[2])
        roll = -m.direction*(f.ball[0]-m.pos[0])/height
        pitch = -(m.direction*(f.ball[1]-m.pos[1])-8.75)/height
        bank = remainder(pi+roll-m.roll, tau)+.10*spin+side*roll_bias
        nose = m.pitch-pitch+.24*tilt+pitch_bias
        # Coast through wheel release. Adding torque at the instant
        # of contact can spin the car back out of a successful reset.
        roll_input = 0. if height < 121. else _axis(3.6*bank)
        return Controls(roll=roll_input, pitch=_axis(4.*nose))

    return balance
