"""Preview the return off the backboard before committing to an aerial line."""
from functools import cache
from math import atan2, cos, hypot, pi, remainder, sin, tau

import RocketSim as rs

from arena import Controls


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


def _preview(frame, approach, wall, entry, tilt, delay, dive):
    arena = _field()
    for old in arena.get_cars():
        arena.remove_car(old)
    arena.reset_kickoff(0)
    m, d = frame.me, frame.me.direction
    car = arena.add_car(m.team)
    car.set_state(rs.CarState(pos=rs.Vec(*m.pos), vel=rs.Vec(*m.vel),
                              rot_mat=rs.Angle(yaw=m.yaw, pitch=m.pitch, roll=m.roll).as_rot_mat(),
                              boost=m.boost, is_on_ground=False, wheels_with_contact=(False,)*4,
                              has_jumped=True, has_double_jumped=True))
    arena.ball.set_state(rs.BallState(pos=rs.Vec(*frame.ball), vel=rs.Vec(*frame.velocity)))
    path = []
    board = aimed = False
    for i in range(35):
        c, b = car.get_state(), arena.ball.get_state()
        # Get above the projected bounce first. Straighten out on the
        # approach and tip the nose down just before meeting the return.
        heading = entry if .20 <= i/15 < wall-.30 else approach
        cmd = _pilot(c.rot_mat, c.ang_vel.as_tuple(), heading, tilt if i/15 < wall+dive else -.72, i >= delay)
        path.append(cmd)
        car.set_controls(rs.CarControls(pitch=cmd.pitch, yaw=cmd.yaw, boost=cmd.boost))
        arena.step(8)
        end, ball = car.get_state(), arena.ball.get_state()
        if b.vel.y*d > 250 and ball.vel.y*d < -120:
            board = True
            aimed = abs(remainder(approach-end.rot_mat.as_angle().yaw, tau)) < .16
        if end.ball_hit_info.is_valid:
            target = max(-500., min(500., ball.pos.x))
            error = remainder(atan2(ball.vel.y, ball.vel.x) - atan2(d*5120.-ball.pos.y, target-ball.pos.x), tau)
            angle = atan2(ball.vel.z, hypot(ball.vel.y, ball.vel.x))
            desired = atan2(270.-ball.pos.z, max(150., 5120.-d*ball.pos.y))
            if board and aimed and abs(error) < .12 and ball.vel.y*d > 500:
                arena.remove_car(car)
                score = arena.blue_score if d > 0 else arena.orange_score
                for _ in range(30):
                    arena.step(8)
                    shot = arena.ball.get_state()
                    if d*shot.pos.y > 5020 and (shot.pos.z > 539 or abs(shot.pos.x) > 790):
                        break
                    if (arena.blue_score if d > 0 else arena.orange_score) > score:
                        return error, angle-desired, path, True
                    if d*shot.vel.y < 0:
                        break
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
