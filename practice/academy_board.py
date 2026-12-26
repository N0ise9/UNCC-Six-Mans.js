"""Preview the return off the backboard before committing to an aerial line."""
from dataclasses import replace
from functools import cache
from math import atan2, cos, hypot, pi, remainder, sin, tau

import numpy as np
import RocketSim as rs

from arena import Controls
from neural_air import Approach
from neural_trials import ground_flight


@cache
def _field():
    from simulation import _init_field
    _init_field()
    return rs.Arena(rs.GameMode.SOCCAR)


def _pilot(rot, rates, heading, tilt, boost):
    nose = cos(heading)*cos(tilt), sin(heading)*cos(tilt), sin(tilt)

    def dot(axis, vec):
        return axis.x*vec[0] + axis.y*vec[1] + axis.z*vec[2]

    yaw = 7.*dot(rot.right, nose) - .72*dot(rot.up, rates)
    pitch = 6.*dot(rot.up, nose) + .62*dot(rot.right, rates)
    return Controls(pitch=max(-1., min(1., pitch)), yaw=max(-1., min(1., yaw)), boost=boost)


def _preview(frame, approach, wall, entry, tilt, delay, dive, *, cut=0.):
    arena = _field()
    for old in arena.get_cars():
        arena.remove_car(old)
    arena.reset_kickoff(0)
    m, d = frame.me, frame.me.direction
    car = arena.add_car(m.team)
    car.set_state(rs.CarState(pos=rs.Vec(*m.pos), vel=rs.Vec(*m.vel),
                              ang_vel=rs.Vec(*m.angular),
                              rot_mat=rs.Angle(yaw=m.yaw, pitch=m.pitch, roll=m.roll).as_rot_mat(),
                              boost=m.boost, is_on_ground=False, wheels_with_contact=(False,)*4,
                              has_jumped=True, has_double_jumped=True))
    arena.ball.set_state(rs.BallState(pos=rs.Vec(*frame.ball), vel=rs.Vec(*frame.velocity),
                                     ang_vel=rs.Vec(*(frame.spin or (0., 0., 0.)))))
    path = []
    turn = Approach(approach)
    board = aimed = False
    for i in range(35):
        c, b = car.get_state(), arena.ball.get_state()
        # Get above the projected bounce first. Straighten out on the
        # approach and tip the nose down just before meeting the return.
        if cut:
            # On wide feeds, build lateral speed immediately, square up for
            # the bounce, then turn back across the returning ball.
            heading = entry if i/15 < wall-.50 else approach + (
                cut if i/15 >= wall else (.10 if cut > 0 else -.10))
        else:
            heading = entry if .20 <= i/15 < wall-.30 else approach
        cmd = _pilot(c.rot_mat, c.ang_vel.as_tuple(), heading, tilt if i/15 < wall+dive else -.72, i >= delay)
        # Match the action tensor's offset float32 representation.
        cmd = replace(cmd, pitch=float(np.float32(1.+cmd.pitch))-1.,
                      yaw=float(np.float32(1.+cmd.yaw))-1.)
        path.append(cmd)
        car.set_controls(rs.CarControls(pitch=cmd.pitch, yaw=cmd.yaw, boost=cmd.boost))
        arena.step(8)
        end, ball = car.get_state(), arena.ball.get_state()
        if not board:
            turn.observe(i == 0, c.rot_mat.as_angle().yaw, end.rot_mat.as_angle().yaw, cmd.yaw)
        if not end.ball_hit_info.is_valid and b.vel.y*d > 250 and ball.vel.y*d < -120:
            board = True
            aimed = turn.aligned
        if end.ball_hit_info.is_valid:
            target = max(-500., min(500., ball.pos.x))
            error = remainder(atan2(ball.vel.y, ball.vel.x) - atan2(d*5120.-ball.pos.y, target-ball.pos.x), tau)
            angle = atan2(ball.vel.z, hypot(ball.vel.y, ball.vel.x))
            desired = atan2(270.-ball.pos.z, max(150., 5120.-d*ball.pos.y))
            if board and aimed and abs(error) < .12 and ball.vel.y*d > 500:
                # Predict the entire ball clearing the frame. At control
                # frequency a glancing bar deflection can look like a goal.
                predicted = replace(frame, ball=ball.pos.as_tuple(), velocity=ball.vel.as_tuple(),
                                    spin=ball.ang_vel.as_tuple())
                flight = ground_flight(predicted)
                if flight.direct and flight.seconds < 2.:
                    return error, angle-desired, path, True
            return error, angle-desired, path, False
        if d*(ball.pos.y-end.pos.y) < 100:
            break
    return d*(end.pos.x-ball.pos.x)/130., (ball.pos.z+100-end.pos.z)/130., path, False


def crossing(frame):
    """Estimate approach heading, rebound time and the entry angles from the visible ball."""
    car, d = frame.me, frame.me.direction
    approach = atan2(car.vel[1], frame.velocity[0] + frame.ball[0]-car.pos[0])
    wall = (5025.-d*frame.ball[1])/abs(frame.velocity[1])
    t = wall+.5
    estimate = t*t*500.
    lead = frame.ball[0]-car.pos[0]+(frame.velocity[0]-car.vel[0])*t
    lift = frame.ball[2]-car.pos[2]+(frame.velocity[2]-car.vel[2])*t+100.+.15*(650*wall-frame.velocity[2])
    return approach, wall, d*pi/2 - d*lead/estimate, lift/estimate


class Flight(list):
    """Label the proposed flight for fitting only after a verified goal."""
    def __init__(self, controls, aim):
        super().__init__(controls)
        self.aim = aim


def read(frame, variant):
    """Vary the powered approach and dive using the predicted impact error."""
    approach, wall, heading, elevation = crossing(frame)
    best = float("inf")
    choices = ((0, .04), (2, -.08), (0, .18), (3, .08))
    start = variant % len(choices)
    for delay, dive in choices[start:]+choices[:start]:
        entry, tilt = heading, elevation
        for _ in range(12):
            x, z, path, score = _preview(frame, approach, wall, entry, tilt, delay, dive)
            cost = abs(x) + (0. if score else 5.+abs(z))
            if cost < best:
                best, result = cost, path
                aim = entry, tilt, delay, dive
            if best < .012:
                break
            entry += max(-.25, min(.25, x*.23))
            if not score:
                tilt += max(-.22, min(.22, z*.14))
        if best < .022:
            break
    if variant:
        entry, tilt, delay, dive = aim

        def pursue(now):
            m = now.me
            rot = rs.Angle(yaw=m.yaw, pitch=m.pitch, roll=m.roll).as_rot_mat()
            heading = entry if .20 <= now.time < wall-.30 else approach
            return _pilot(rot, m.angular, heading, tilt if now.time < wall+dive else -.72,
                          now.time >= delay/15)

        return Flight([pursue]*35, aim)
    return Flight(result + [Controls()]*(35-len(result)), aim)
