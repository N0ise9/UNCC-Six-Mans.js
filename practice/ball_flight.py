"""Unopposed ball path shared by the GPU simulator and Torch-free LAN observer."""
import numpy as np


def _floor_loss(ball, t, decay, xp):
    """Horizontal displacement and speed lost while a grounded ball slips."""
    # The contact point slides at v + omega cross (0, 0, -radius).
    # A solid sphere's spin removes another 5/2 of the sliding speed per
    # unit of translational friction, until it reaches the 6 rad/s limit.
    radius, friction = 91.25, .35*650.
    vx, vy = ball[:, 3:4], ball[:, 4:5]
    sx, sy = vx-radius*ball[:, 7:8], vy+radius*ball[:, 6:7]
    slip = xp.clip(xp.sqrt(sx*sx+sy*sy), 1e-5, None)
    speed = xp.clip(xp.sqrt(vx*vx+vy*vy), 1e-5, None)
    rolling = (abs(ball[:, 2:3]-93.15) <= 1.5) & (abs(ball[:, 5:6]) <= 15.)
    # Estimate when slip stops, including air drag. Above the roll speed
    # cap, friction continues along the direction of travel.
    ux, uy = sx/slip, sy/slip
    settle = slip/(3.5*friction+.03*(ux*vx+uy*vy))
    capped = (speed-6*radius)/(friction+.015*(speed+6*radius))
    elapsed = xp.minimum(t, settle)*rolling
    end = xp.maximum(elapsed, xp.minimum(t, capped)*rolling)

    def loss(duration):
        # Integrate friction with air drag analytically at all sample times.
        # The same air drag keeps acting once sliding has stopped.
        dv = (friction/.03)*xp.expm1(.03*duration)*decay
        return (friction*duration-dv)/.03, dv

    dist, slow = loss(elapsed)
    total, full = loss(end)
    extra_dist, extra_slow = (total-dist)/speed, (full-slow)/speed
    return (ux*dist+vx*extra_dist, uy*dist+vy*extra_dist,
            ux*slow+vx*extra_slow, uy*slow+vy*extra_slow)


def flight(ball, t, xp):
    """Project one shared path per field with drag and damped rebounds."""
    x, y, z, vx, vy, vz = (ball[:, None, k] for k in range(6))
    travel = -xp.expm1(-.03*t)/.03
    decay = 1. - .03*travel
    x, y = x + vx*travel, y + vy*travel
    vx, vy = vx*decay, vy*decay
    if ball.shape[1] >= 9:
        dx, dy, dvx, dvy = _floor_loss(ball, t, decay, xp)
        x, y, vx, vy = x-dx, y-dy, vx-dvx, vy-dvy
    # Solve impacts per field rather than reflecting below the floor on
    # high-power ceiling shots. Project every requested sample in parallel.
    height, speed, start = xp.clip(z, 93, 1955), vz, 0.
    for _ in range(5):
        elapsed = t - start
        z = xp.where(elapsed >= 0, height+(speed-325*elapsed)*elapsed, z)
        vz = xp.where(elapsed >= 0, speed-650*elapsed, vz)
        energy = speed*speed+1300*(height-1955)
        ceiling = (speed > 0) & (energy > 0)
        hit = xp.where(ceiling, xp.sqrt(xp.clip(energy, 0., None)), -xp.sqrt(xp.clip(energy+1300*(1955-93), 0., None)))
        start = start + (speed-hit)/650
        height = (np.where(ceiling, np.float32(1955.), np.float32(93.)) if xp is np
                  else xp.where(ceiling, 1955., 93.))
        speed = xp.where(abs(hit) > 110, -.6*hit, 0.)
    vz = xp.where((z < 93) | (z > 1955), 0., vz)
    z = xp.clip(z, 93., 1955.)
    for _ in range(2):
        xwall = xp.clip(abs(x)-4003, 0., None)
        x, vx = x - 1.6*xp.sign(x)*xwall, xp.where(xwall > 0, -.6*vx, vx)
    # Decide once at the crossing whether this is a goal or a rebound.
    # A later sample crossing the mouth outside the arena cannot score.
    rebound = (abs(x) > 800) | (z > 550)
    crossing = abs(y) >= 5027
    if xp is np:
        first = crossing.argmax(-1, keepdims=True)
        blocked = np.take_along_axis(rebound, first, -1)
    else:
        first = crossing.int().argmax(-1, keepdim=True)
        blocked = rebound.gather(-1, first)
    ywall = xp.clip(abs(y)-5027, 0., None) * blocked
    y, vy = y - 1.6*xp.sign(y)*ywall, xp.where(ywall > 0, -.6*vy, vy)
    # Keep the crossing sample. Never show a trajectory returning from a goal.
    scored = abs(y) >= 5213
    valid = scored.cumsum(-1) == scored
    return xp.stack((x, y, z, vx, vy, vz), -1), valid, scored & valid
