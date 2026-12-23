"""Car-relative ground control signals computable from one observed frame."""
from math import cos, hypot, sin, sqrt


def geometry(bounce, dx, dy, z, vx, vy, vz, ux, uy, fx, fy, turn):
    """Return drive and steering observations in team-relative coordinates."""
    offset = dy*fx - dx*fy
    slip = (vy-uy)*fx - (vx-ux)*fy
    pace = max(1., hypot(ux, uy))
    if not bounce:
        return (dy/100, (vy-uy)/200, 1., 0.), (offset/pace, slip/pace, turn), False

    gap = max(1., hypot(dx, dy))
    drift = (vx*dx + vy*dy)/gap
    # Project the next floor contact. A fast incoming ball can be too
    # far away on its first fall. Include the rebound in the intercept.
    impact = sqrt(vz*vz + 1300*max(0., z-93))
    eta = (vz+impact)/650
    if vz < 0 and impact > 410 and gap > 310:
        eta += 1.2*impact/650
    rising = z < 140 and vz > 0 and gap < 335
    # Twice the average closing speed needed to meet the ball just after
    # it bounces. Bound the demand while the projected drop is distant.
    demand = 0. if rising else max(430., min(1310., 2*(gap-142)/(eta+.13)))
    drive = (demand/1000, (drift-pace)/1000, float(not rising), float(rising))
    return drive, (offset/gap, slip/gap, turn), rising or eta < .3


def signals(frame, bounce):
    me = frame.me
    d = me.direction
    x, y, z = frame.ball
    vx, vy, vz = frame.velocity
    yaw = me.yaw
    return geometry(bounce, d*(x-me.pos[0]), d*(y-me.pos[1]), z, d*vx, d*vy, vz,
                    d*me.vel[0], d*me.vel[1], d*cos(yaw), d*sin(yaw), me.angular[2])
