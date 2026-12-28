"""Forecast inverted carries and wall-jump releases in a separate one-car arena."""
from math import atan2, degrees, dist, hypot, pi

import numpy as np
import RocketSim as rs

from academy_finishing import _inputs, _reset
from arena import Controls


TRICKS = ("turtle", "lix_jump")


def _axis(value):
    return float(np.float32(1.+min(1., max(-1., value))))-1.


def _lix(frame, params):
    height, entry, turn, lean, dodge, pitch, burn, exit_turn, roll, up = params
    side = frame.me.direction * (1 if frame.me.pos[0] > 0 else -1)
    driving = Controls(throttle=1., steer=_axis(-side*entry), boost=True)
    launch = [Controls(throttle=1., jump=i == 0, pitch=1., roll=_axis(side*lean),
                       yaw=_axis(side*turn)) for i in range(2)]
    launch.extend((Controls(jump=True, pitch=_axis(dodge), yaw=-side),
                   Controls(pitch=_axis(pitch), steer=side)))
    leave = Controls(pitch=_axis(up), steer=_axis(side*exit_turn), roll=_axis(side*roll),
                     yaw=_axis(side*exit_turn), boost=True)
    arena, car = _reset(frame)
    if not arena.tick_count:
        arena.step(1)
        arena, car = _reset(frame)
    path, start = [], None
    flipped = bounced = reset = False
    for i in range(35):
        state = car.get_state()
        if start is None:
            if state.is_on_ground and abs(state.pos.x) > 4050 and state.pos.z > height and state.vel.z > 150:
                start = i
            elif i > 15 or state.pos.z > 515:
                break
        if start is None:
            cmd = driving
        elif i-start < 4:
            cmd = launch[i-start]
        else:
            cmd = leave if i-start >= 4+burn else Controls(pitch=leave.pitch, steer=leave.steer,
                                                            yaw=leave.yaw, roll=leave.roll)
        path.append(cmd)
        car.set_controls(_inputs(cmd))
        arena.step(8)
        if start is None:
            continue
        m = car.get_state()
        x, y, z = m.pos.as_tuple()
        if i == start and (z >= 560 or m.is_on_ground or not m.has_jumped):
            break
        if i == start+2:
            flipped = m.has_flipped and abs(x) > 3860
            if not flipped:
                break
        if flipped and abs(x) > 3990 and any(m.wheels_with_contact):
            bounced = True
        if bounced and abs(x) > 3990 and z < 1750 and not m.has_jumped and m.has_flip_or_jump():
            reset = True
        if z > 1920 or (z >= 1750 and (not reset or any(m.wheels_with_contact))):
            break
        if reset and abs(x) < 3880 and z > 400 and not m.is_on_ground and not m.has_jumped and m.has_flip_or_jump():
            vx, vy, vz = m.vel.as_tuple()
            if abs(vx) > 200 and vx*x < 0:
                return degrees(atan2(vy, hypot(vx, vz))), path
    return None, path


def _turtle(frame, params, *, verify=True):
    switch, pitch, yaw, roll, guide, bank = params[:6]
    side = frame.me.direction * (1 if frame.me.pos[0] > 0 else -1)
    carry = Controls(throttle=1., boost=True, pitch=_axis(-pitch), yaw=_axis(side*yaw), roll=_axis(side*roll))
    follow = Controls(throttle=1., boost=True, yaw=_axis(side*guide), roll=_axis(side*bank))
    # Older learned launches have no final wall adjustment.
    trim = None
    if len(params) == 9 and params[6] > 0:
        trim = Controls(throttle=1., boost=True, yaw=_axis(side*params[7]), roll=_axis(side*params[8]))
    arena, car = _reset(frame)
    # The practice launcher places in whole units. Undo normalisation
    # roundoff before simulating the tiny roof contacts at the ramp.
    vx, vy, _ = map(round, frame.me.vel)
    m = rs.CarState(pos=rs.Vec(*map(round, frame.me.pos)), vel=rs.Vec(vx, vy, 0.),
                    rot_mat=rs.Angle(yaw=atan2(vy, vx), roll=pi).as_rot_mat(), boost=frame.me.boost,
                    is_on_ground=False, wheels_with_contact=(False,)*4,
                    has_jumped=True, has_double_jumped=True)
    car.set_state(m)
    # Academy variation reads and reapplies the native car state to set
    # the starting boost. Match its unit conversion here. A one-float
    # velocity difference at the ramp can lose the second wall touch.
    car.set_state(car.get_state())
    arena.ball.set_state(rs.BallState(pos=rs.Vec(*map(round, frame.ball)),
                                      vel=rs.Vec(*map(round, frame.velocity))))
    path = []
    initial = abs(m.pos.x)
    first = climbing = last = False
    burn = 0.
    contact = -100
    last_hit = -100
    for i in range(23):
        cmd = carry if abs(m.pos.x) < switch else follow
        if trim and i >= params[6]:
            cmd = trim
        fuel = m.boost
        path.append(cmd)
        car.set_controls(_inputs(cmd))
        # The field reports contacts at 60 Hz. A roof scrape can span
        # the end of one decision and the start of the next without
        # producing the distinct wall touch required for a carry.
        touch = False
        interval = 2 if verify and climbing else 8
        for _ in range(8 // interval):
            arena.step(interval)
            m = car.get_state()
            hit = m.ball_hit_info
            if hit.is_valid:
                tick = hit.tick_count_when_hit
                touch |= tick >= arena.tick_count-interval and tick > last_hit+2
                last_hit = tick
        x, y, z = m.pos.as_tuple()
        angles = m.rot_mat.as_angle()
        if abs(x) < 3750 and abs(angles.roll) < 1.95:
            break
        if touch:
            contact = i
        wheels = any(m.wheels_with_contact)
        inverted = abs(angles.roll) > 2.25 or (abs(angles.pitch) > .9 and not wheels)
        if inverted and not wheels and cmd.pitch < -.5:
            burn += max(0., fuel-m.boost)
        if inverted and touch and abs(x) < 3750:
            first = True
        if abs(x) <= 3750:
            continue
        if not first:
            break
        pos = arena.ball.get_state().pos.as_tuple()
        if dist((x,y,z), pos) >= 255.:
            break
        if inverted and not wheels and burn > 5 and abs(x)-initial > 200:
            if m.vel.z > 100:
                last |= climbing and touch and z > 155
                climbing |= cmd.pitch >= 0 and fuel > m.boost
            if last and abs(x) > 3800 and z > 355 and pos[2] > 410 and i-contact <= 5:
                return y-pos[1], path
    return None, path


def _candidates(key, frame, variant, count):
    from random import Random
    rng = Random(5891+variant)
    for i in range(count):
        if key == "lix_jump":
            # Keep boost off during the roll until the nose is facing
            # infield. An early burn pushes the car along the wall.
            yield (245, 0., 1., rng.uniform(.77, 1.), rng.uniform(.54, .68), 1.,
                   rng.randrange(7, 13), rng.uniform(.32, .99),
                   rng.uniform(-.2, .25), rng.uniform(.48, .92))
        else:
            yield (rng.uniform(3680, 3910), rng.uniform(.58, 1.), rng.uniform(-.38, .38),
                   rng.uniform(-.38, .38), rng.uniform(-1., 1.), rng.uniform(-1., 1.), 0, 0., 0.)


class Maneuver(list):
    def __init__(self, inputs, params):
        super().__init__(inputs)
        self.params = tuple(params)


def aim(key, frame, candidates):
    preview = _lix if key == "lix_jump" else _turtle
    best, path, solution = float("inf"), None, None
    carries = []
    approaches = []

    def evaluate(params):
        nonlocal best, path, solution
        if key == "turtle":
            # Check individual contacts only for a potentially useful
            # carry. The coarse pass alone can never select the line.
            error, commands = preview(frame, params, verify=False)
            if error is not None and abs(error) < best:
                error, commands = preview(frame, params)
        else:
            error, commands = preview(frame, params)
        if key == "turtle" and error is not None:
            carries.append((abs(error), len(commands), tuple(params[:6])))
        if path is None:
            path = Maneuver(commands, params)
        if error is not None and abs(error) < best:
            best, path, solution = abs(error), Maneuver(commands, params), params
        return best < 1.4

    for params in candidates:
        if key == "turtle" and len(approaches) < 80:
            approaches.append(params)
        if evaluate(params):
            return path
    if solution is not None:
        axes = (4, 2, 3, 7) if key == "lix_jump" else (4, 5, 3, 2, 1)
        for step in (.3, .1, .04, .015, .005, .002):
            for axis in axes:
                for delta in (step, -step):
                    test = list(solution)
                    test[axis] = min(1., max(-1., test[axis]+delta))
                    if evaluate(test):
                        return path
    if key == "turtle" and best > 1.9:
        # Changing the approach changes the first touch and often loses
        # the carry entirely. Try a small, bounded set of wall corrections
        # after reaching the ramp, retaining the two best approach lines.
        for _, length, launch in sorted(set(carries))[:2]:
            for tick in range(max(7, length-8), length-3):
                for yaw in (-1., 0., 1.):
                    for roll in (-1., 0., 1.):
                        if evaluate((*launch, tick, yaw, roll)) or best <= 1.9:
                            return path
        # A given first touch may suit a different release at the ramp.
        # Recombine the approach, initial alignment and wall controls of
        # nearby lines. Keep the launch and the second hit in one trial.
        for shift in range(1, min(19, len(approaches))):
            for i, launch in enumerate(approaches):
                other = approaches[(i+shift) % len(approaches)]
                if shift % 3 == 1:
                    trial = (*launch[:4], *other[4:])
                elif shift % 3 == 2:
                    trial = (*other[:2], *launch[2:])
                else:
                    trial = (*launch[:2], *other[2:4], *launch[4:6], 0, 0., 0.)
                if evaluate(trial) or best <= 1.9:
                    return path
    return path


def demonstrate(skill, frame, variant):
    return aim(skill, frame, _candidates(skill, frame, variant, 90))
