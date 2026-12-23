"""Instructor-only previews of finishes from the observed launch pose."""
from functools import cache
from math import atan2, cos, dist, hypot, pi, remainder, sin, tau

import RocketSim as rs

from arena import Controls


@cache
def _field():
    from simulation import _init_field
    _init_field()
    return rs.Arena(rs.GameMode.SOCCAR)


def _reset(frame):
    arena = _field()
    for previous in arena.get_cars():
        arena.remove_car(previous)
    arena.reset_kickoff(0)
    m = frame.me
    car = arena.add_car(m.team)
    car.set_state(rs.CarState(pos=rs.Vec(*m.pos), vel=rs.Vec(*m.vel),
                              rot_mat=rs.Angle(yaw=m.yaw).as_rot_mat(), boost=m.boost,
                              is_on_ground=True, wheels_with_contact=(True,) * 4))
    arena.ball.set_state(rs.BallState(pos=rs.Vec(*frame.ball), vel=rs.Vec(*frame.velocity)))
    return arena, car


def _error(ball, d):
    return remainder(atan2(ball.vel.y, ball.vel.x) - atan2(5120*d - ball.pos.y, -ball.pos.x), tau)


def _preview(frame, name, path):
    arena, car = _reset(frame)
    m, d = frame.me, frame.me.direction
    jumped = False
    for cmd in path:
        if cmd.jump and not jumped:
            jumped = True
            if name == "flip_shot":
                heading = atan2(frame.ball[1]+.6*frame.velocity[1]-m.pos[1],
                                frame.ball[0]+.6*frame.velocity[0]-m.pos[0])
                aligned = abs(remainder(heading-car.get_state().rot_mat.as_angle().yaw, tau)) < .157
        car.set_controls(rs.CarControls(throttle=cmd.throttle, steer=cmd.steer, pitch=cmd.pitch,
                                        jump=cmd.jump, boost=cmd.boost))
        arena.step(8)
        c, b = car.get_state(), arena.ball.get_state()
        if c.ball_hit_info.is_valid:
            if name == "power_shot":
                level = (-d*frame.velocity[1]-280.) / 390.
                valid = (abs(c.pos.x - m.pos[0]) > 65 and not c.is_on_ground
                         and hypot(*b.vel.as_tuple()) > 2050 + 530*level)
            elif name == "hook_shot":
                yaw = c.rot_mat.as_angle().yaw
                valid = cos(yaw-m.yaw) < .85 and d*sin(yaw) > .85
            else:
                valid = jumped and aligned and c.has_flipped
            error = _error(b, d)
            if valid and abs(error) < .12 and b.vel.y*d > 500:
                # Continue the hit in physics. Reject a high launch or
                # a second contact before the ball goes in.
                tick = c.ball_hit_info.tick_count_when_hit
                start = arena.blue_score if d > 0 else arena.orange_score
                for _ in range(45):
                    arena.step(8)
                    if car.get_state().ball_hit_info.tick_count_when_hit != tick:
                        break
                    if (arena.blue_score if d > 0 else arena.orange_score) > start:
                        return error, True
                    if d*arena.ball.get_state().vel.y < 0:
                        break
            return error, False
        if d*(b.pos.y - c.pos.y) < -80:
            break
    return (1. if d*(c.pos.x-b.pos.x)>0 else -1.), False


def aim(frame, name, variant, launch=None):
    """Solve the approach steering for an accurate finish, varying takeoff or turn length."""
    m, d = frame.me, frame.me.direction
    angle = remainder(m.yaw-d*pi/2, tau)
    if name == "power_shot":
        options = [launch(frame, (variant+k)%3) for k in range(3)]
    elif name == "hook_shot":
        options = [[Controls(1., steer=-1. if i<n else 0., boost=i>=delay) for i in range(20)]
                   for n, delay in ((8, 0), (10, 0), (7, 3), (12, 6))]
    else:
        options = [[Controls(1., steer=1. if i<jump else 0., boost=i>=delay,
                             jump=i in (jump, jump+2), pitch=-1. if i==jump+2 else 0.)
                    for i in range(16)] for jump, delay in ((3, 0), (4, 0), (5, 2), (4, 4))]
    if name != "power_shot":
        start = variant % len(options)
        options = options[start:]+options[:start]
    best = float("inf")
    for template in options:
        if name == "power_shot":
            steer = template[0].steer
        elif name == "hook_shot":
            steer = -angle / 1.3
        else:
            heading = atan2(frame.ball[1]+.6*frame.velocity[1]-m.pos[1],
                            frame.ball[0]+.6*frame.velocity[0]-m.pos[0])
            steer = remainder(heading-m.yaw, tau)/.5
        lo, hi, last = -1., 1., None
        for _ in range(10):
            path = [Controls(1., steer=steer if c.steer else 0., jump=c.jump, pitch=c.pitch,
                             boost=c.boost) for c in template]
            error, hit = _preview(frame, name, path)
            loss = abs(error) + (0. if hit else 5.)
            if loss < best:
                best, result = loss, path
            if loss < .008:
                return result + [Controls()] * 48
            if abs(error) < .007:
                break
            if error > 0:
                lo = steer
            else:
                hi = steer
            if hi-lo < .0001:
                break
            slope = 1. if name == "power_shot" else 4.
            if last and abs(steer-last[0]) > .0001:
                slope = max(.25, min(15., (last[1]-error)/(steer-last[0])))
            last = steer, error
            steer += error/slope
            if not lo < steer < hi:
                steer = (lo+hi)*.5
        if best < .025:
            break
    return result + [Controls()] * 48


def chip_control(d, pose, ball, velocity, power, cut, follow):
    cx, cy, cvy, yaw, rate = pose
    x, y, z = ball
    vx, vy, vz = velocity
    dx, dy = x-cx, y-cy
    if follow:
        # Match the lateral velocity before the ball drops back to the
        # hood. Keep the last steering correction small at contact.
        eta = (vz + (vz**2 + 1300*max(0., z-155.))**.5)/650.
        turn = atan2(cvy, vx + (dx + cut)/max(.22, eta))
    else:
        eta = max(0., d*dy-155.)/max(450., d*(cvy-vy)+125.)
        offset = 105.*x/max(500., 5120.-d*y)
        turn = atan2(dy+vy*eta, dx+vx*eta+offset)
    steer = remainder(turn-yaw, tau) - .06*rate
    return Controls(throttle=1. if follow else power, steer=max(-1., min(1., 6.*steer)), boost=follow)


def _chip_preview(frame, power, cut):
    arena, car = _reset(frame)
    d = frame.me.direction
    chip = None
    separated = False
    for _ in range(53):
        c, b = car.get_state(), arena.ball.get_state()
        pose = c.pos.x, c.pos.y, c.vel.y, c.rot_mat.as_angle().yaw, c.ang_vel.z
        cmd = chip_control(d, pose, b.pos.as_tuple(), b.vel.as_tuple(), power, cut, chip is not None)
        car.set_controls(rs.CarControls(throttle=cmd.throttle, steer=cmd.steer, boost=cmd.boost))
        arena.step(8)
        end, ball = car.get_state(), arena.ball.get_state()
        hit = end.ball_hit_info
        if not hit.is_valid or hit.tick_count_when_hit < arena.tick_count - 8:
            separated |= dist(end.pos.as_tuple(), ball.pos.as_tuple()) > 185
            continue
        if chip is None:
            if not separated or ball.vel.z < 200 or abs(remainder(c.rot_mat.as_angle().yaw - d*pi/2, tau)) >= .16:
                return None
            chip = ball.pos.y
            separated = False
        elif separated and d*(ball.pos.y-chip) > 165 and d*ball.vel.y > 1150:
            if dist(b.vel.as_tuple(), ball.vel.as_tuple()) < 250:
                return None
            return _error(ball, d)
    return None


def chip_line(frame, variant):
    """Choose a recoverable chip first, then aim the separated second hit."""
    powers = (.86, .72, 1., .56)
    start = variant % len(powers)
    best, result = float("inf"), (.86, 0.)
    d = frame.me.direction
    for power in powers[start:]+powers[:start]:
        lo, hi, cut, last = -65., 65., 0., None
        for _ in range(8):
            error = _chip_preview(frame, power, d*cut)
            if error is None:
                break
            if abs(error) < best:
                best, result = abs(error), (power, d*cut)
            if best < .01:
                return result
            if error < 0:
                lo = cut
            else:
                hi = cut
            slope = .006
            if last and abs(cut-last[0]) > .05:
                slope = max(.001, min(.04, (error-last[1])/(cut-last[0])))
            last = cut, error
            cut -= error/slope
            if not lo < cut < hi:
                cut = .5*(lo+hi)
    return result
