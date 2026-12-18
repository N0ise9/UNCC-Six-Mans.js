"""Short RocketSim starts for deciding whether to protect or advance the ball."""
from math import atan2, pi

import RocketSim as rs

from neural_trials import _car


def attack(sim, size, slot, rng):
    """Let the opponents take an incoming touch or turn out from a similar setup."""
    sim._begin(False)
    u = rng.uniform
    d, side = (1 if slot % 2 == 0 else -1), rng.choice((-1, 1))
    x, y = side * u(0, 1650), -d * u(950, 2450)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y, rs.RLConst.BALL_REST_Z),
                                           vel=rs.Vec(u(-260, 260), d * u(-160, 320), 0)))
    rival = rng.choice(range(1 - slot % 2, 2 * size, 2))
    allies, others = iter((1, 2)), iter((-side, side))
    for i, car in enumerate(sim._cars):
        if i == rival:
            gap = u(430, 1120)
            cx = x + gap * x / (5120 + d * y)
            cy = y + gap * d
            turn = pi if rng.random() < .2 else u(-.18, .18)
            speed = u(900, 1600)
        elif i == slot:
            cx, cy = u(-950, 950), -d * u(3900, 4600)
            turn, speed = u(-1., 1.), u(80, 650)
        elif i % 2 == slot % 2:
            lane = next(allies)
            cx, cy = (side if lane == 1 else -side) * u(1590, 2530), -d * u(2700, 3390)
            turn, speed = u(-1.1, 1.1), u(500, 1360)
        else:
            cx, cy = next(others) * u(900, 2600), d * u(1100, 3050)
            turn, speed = u(-.7, .7), u(360, 980)
        car.set_state(_car(cx, cy, 17, atan2(y - cy, x - cx) + turn, speed, u(5, 65)))
    sim._observe()


def reset(sim, size, slot, rng):
    if size not in (1, 2, 3) or len(sim._cars) != 2 * size or not 0 <= slot < size * 2:
        raise ValueError("Invalid possession start")
    sim._begin(False)
    d = 1 if slot % 2 == 0 else -1
    side = rng.choice((-1, 1))
    u = rng.uniform
    x, y, speed = u(-1350, 1350), u(-1200, 900), u(680, 1280)
    high = rng.random() < .35
    gap, z = (u(26, 50), 168) if high else (u(152, 185), rs.RLConst.BALL_REST_Z)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y + d * gap, z),
                                           vel=rs.Vec(0, d * (speed - u(10, 80)), 0)))
    rival = rng.choice(range(1 - slot % 2, 2 * size, 2))
    # Include cars turning away from the same positions as a real challenge.
    # Their controls after reset always come from the ordinary opponent policy.
    approach = rng.choice(("cross", "cross", "front", "turn", "chase"))
    t = u(.5, .88)
    rx = x + side * (u(30, 260) if approach in ("front", "chase") else u(540, 1090))
    ry = y + d * (gap + speed * t + (u(350, 900) if approach == "front" else u(-200, 290)))
    if approach == "chase":
        ry = y - d * u(300, 550)
    tx, ty = x - rx, y + d * (gap + speed * t) - ry
    heading = atan2(ty, tx) + (pi if approach == "turn" else 0.) + u(-.1, .1)
    closing = min(2200., (tx * tx + ty * ty)**.5 / t)
    allies, others = iter((-side, side)), iter((-side, side))
    for i, car in enumerate(sim._cars):
        if i == slot:
            state = _car(x, y, 17, d * pi / 2, speed, u(5, 65))
        elif i == rival:
            state = _car(rx, ry, 17, heading, closing, u(0, 60))
        else:
            ally = i % 2 == slot % 2
            lane = next(allies if ally else others)
            cx = lane * u(1600, 2750)
            cy = d * (u(-3800, -2650) if ally else u(3400, 4200))
            state = _car(cx, cy, 17, atan2(y - cy, x - cx), u(500, 1100), u(5, 90))
        car.set_state(state)
    sim._observe()
