"""Floor approaches to rising, rolling and falling balls against live opposition."""
from dataclasses import replace
from math import atan2, cos, hypot, pi, remainder, sin, tau

import RocketSim as rs

from arena import Controls
from neural_trials import _car


KINDS = ("wall", "aerial", "low")


def paired_kind(rng):
    """Which rising ball shares the low setup when reset with this seed?"""
    return "wall" if rng.random() < .5 else "aerial"


def reset(sim, size, slot, rng, level, *, kind=None):
    """Place a ball and cars, leaving both the approach and finish to the players."""
    if (type(size) is not int or size not in (1, 2, 3) or len(sim._cars) != size * 2
            or type(slot) is not int or not 0 <= slot < size * 2 or not 0 <= level <= 1
            or (kind is not None and kind not in KINDS)):
        raise ValueError("Invalid floor approach")
    sim._begin(False)
    if kind is None:
        kind = rng.choice(KINDS)
    # Paired low and high starts with the same seed differ only in ball
    # velocity. Position, approach speed and opponents cannot reveal the task.
    pair = paired_kind(rng)
    wing = kind == "wall" or (kind == "low" and pair == "wall")
    d = 1 if slot % 2 == 0 else -1
    side = rng.choice((-1, 1))
    u = rng.uniform
    y = u(-700, 530)
    sign = rng.choice((-1, 1))
    if wing:
        x, z = u(3220, 3500), rs.RLConst.BALL_REST_Z
        rising, low = u(1450, 1600) + 180 * level, u(-330, -140)
        vx = low if kind == "low" else rising
        vy, vz = u(360, 595), 0.
        cx, cy = u(2250, 2600), y - u(850, 1180)
        speed = u(845, 1080)
        # Aim outside both interception lines so even a full-speed drive
        # has to turn toward whichever route the ball actually takes.
        if sign < 0:
            angle = atan2(y + 500 - cy, 4580 - cx) - .32 - .12 * level
        else:
            angle = atan2(y + vy - cy, x + low - cx) + .30 + .12 * level
    else:
        x, z = u(280, 1480), u(190, 228)
        rising, low = u(720, 790) + 95 * level, u(-180, -90)
        vx, vy = u(-180, 180), u(40, 190)
        vz = low if kind == "low" else rising
        cx, cy = x + u(-290, 290), y - u(1050, 1260) - 240 * level
        speed = u(470, 680)
        angle = atan2(y + vy - cy, x + vx - cx) + sign * (.25 + .09 * level)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(side * x, d * y, z), vel=rs.Vec(side * vx, d * vy, vz)))
    yaw = atan2(d * sin(angle), side * cos(angle))
    sim._cars[slot].set_state(_car(side * cx, d * cy, 17, yaw, speed, u(68 - 24 * level, 98)))

    allies = [i for i in range(slot % 2, 2 * size, 2) if i != slot]
    rivals = list(range(1 - slot % 2, 2 * size, 2))
    rng.shuffle(allies)
    rng.shuffle(rivals)

    def place(seat, px, py):
        facing = atan2(d * (y - py), side * (x - px))
        sim._cars[seat].set_state(_car(side * px, d * py, 17, facing, u(235, 640), u(20, 86)))

    # The closest defender can challenge progressively earlier. Keep a
    # second car covering the net while the third recovers on the other wing.
    place(rivals[0], u(850, 1550), y + u(3210, 3500) - 810 * level)
    if size > 1:
        place(rivals[1], u(-640, 0), u(4180, 4520))
        place(allies[0], u(-2640, -2030), y - u(620, 1360))
    if size == 3:
        place(rivals[2], u(-2770, -1900), y + u(2120, 3130))
        place(allies[1], u(-640, 660), u(-3650, -3260))
    sim._observe()


def _axis(value):
    return (value > .075) - (value < -.075)


def _wall(frame):
    """Unfold the side wall and curved seam into one steering plane."""
    car = frame.me
    x, y, z = frame.ball
    vx, vy, vz = frame.velocity
    side = 1 if x > 0 else -1
    cx, cy, cz = car.pos
    if cz < 25:
        progress, bend = abs(cx), 0.
    elif cz < 256:
        bend = atan2(abs(cx) - 3840, 256 - cz)
        progress = 3840 + 239 * bend
    else:
        progress, bend = 3960 + cz, pi / 2
    forward = side * cos(car.yaw) * cos(car.pitch) * cos(bend) + sin(car.pitch) * sin(bend)
    heading = atan2(sin(car.yaw) * cos(car.pitch), forward)
    rate = car.angular[2] * cos(bend) - side * car.angular[0] * sin(bend)
    speed = hypot(*car.vel)
    t = hypot(4550 - progress, y + .5 * vy - cy) / min(2220, speed + 680)
    if z < 200 and side * vx > 220:
        # Predict the time left on the floor and through the curved base.
        # Friction and spin absorb part of the incoming speed. Once the ball
        # climbs the wall, track its measured velocity instead.
        roll = min(t, max(0., 3840 - abs(x)) / (.94 * abs(vx)))
        rise = max(0., t - roll - .15)
        ty = y + vy * (.95 * roll + .5 * (t - roll))
        tz = 185 + rise * (max(.53 * abs(vx), vz) - 325 * rise)
    else:
        ty = y + t * vy
        tz = z + t * (vz - 325 * t)
    target = atan2(ty - cy, 3960 + tz - progress)
    turn = side * remainder(target - heading, tau)
    return Controls(throttle=1., steer=_axis(turn - .11 * rate), boost=abs(turn) < .37 and speed < 2220)


def pilot(kind, frame, tick):
    """Offer discrete inputs for simulation. Never drive a training or live car."""
    if kind == "wall":
        return _wall(frame)
    if kind == "aerial" and tick >= 3:
        from neural_examples import aerial
        return aerial(replace(frame, time=(tick - 3) / 15))
    if kind not in ("aerial", "low"):
        raise ValueError("Invalid floor approach")
    car = frame.me
    x, y, _ = frame.ball
    vx, vy, _ = frame.velocity
    dx, dy = x - car.pos[0], y - car.pos[1]
    t = min(1., hypot(dx, dy) / max(1100., hypot(*car.vel[:2]) + 350))
    angle = atan2(dy + t * vy, dx + t * vx)
    turn = remainder(angle - car.yaw, tau)
    return Controls(throttle=1., steer=_axis(turn - .13 * car.angular[2]),
                    boost=kind == "low" and abs(turn) < .32)
