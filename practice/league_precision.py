"""Refresh the car and ball halfway through a 15 Hz tactical observation.

History, intercepts, forecasts and optional movement offers advance only at
the main boundary. A second action is conditional on the first command and
the measured physics since that boundary, with no access to future results.
"""
from math import cos, sin


def midpoint(x, frame, command):
    from match_exchange import values
    me = frame.me
    d = me.direction
    px, py, pz = me.pos
    vx, vy, vz = me.vel
    bx, by, bz = frame.ball
    dx, dy, dz = frame.velocity
    y = x.copy()
    y[:21] = (px*d/4100, py*d/5200, pz/2050, vx*d/2300, vy*d/2300, vz/2300,
              cos(me.yaw)*d, sin(me.yaw)*d, me.pitch/1.6, me.roll/3.15,
              me.boost/100, me.grounded, bool(frame.flip_available), x[13], frame.touched,
              (bx-px)*d/8200, (by-py)*d/10400, (bz-pz)/2050,
              dx*d/6000, dy*d/6000, dz/6000)
    y[193] = 1.
    y[194:197] = y[3:6]-x[3:6]
    y[-17:-9] = values(command)
    y[-9] = bool(frame.flip_available)
    return y


def device_midpoint(x, f, controls, direction):
    import torch
    cars = f.cars
    pos, vel = cars[..., :3], cars[..., 3:6]
    forward, up = cars[..., 9:12], cars[..., 12:15]
    norm = forward[..., :2].norm(dim=-1)
    safe = norm.clamp_min(1e-8)
    d = direction
    yaw_x = torch.where(norm < 1e-8, 1., forward[..., 0]/safe)
    yaw_y = torch.where(norm < 1e-8, 0., forward[..., 1]/safe)
    pitch = torch.atan2(forward[..., 2], norm)
    roll = torch.atan2(-torch.linalg.cross(up, forward)[..., 2], up[..., 2])
    delta = f.ball[:, None, :3]-pos
    ball = f.ball[:, None, 3:6].expand_as(pos)
    y = x.clone()
    y[..., :21] = torch.stack((
        pos[..., 0]*d/4100, pos[..., 1]*d/5200, pos[..., 2]/2050,
        vel[..., 0]*d/2300, vel[..., 1]*d/2300, vel[..., 2]/2300,
        yaw_x*d, yaw_y*d, pitch/1.6, roll/3.15, cars[..., 15]/100,
        cars[..., 16], cars[..., 17], x[..., 13], f.touched.bool(),
        delta[..., 0]*d/8200, delta[..., 1]*d/10400, delta[..., 2]/2050,
        ball[..., 0]*d/6000, ball[..., 1]*d/6000, ball[..., 2]/6000), -1)
    y[..., 193] = 1.
    y[..., 194:197] = y[..., 3:6]-x[..., 3:6]
    y[..., -17:-9] = controls
    y[..., -9] = cars[..., 17]
    return y
