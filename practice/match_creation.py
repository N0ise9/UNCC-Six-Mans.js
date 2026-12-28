"""Attacking possessions for training. No reset labels or instructions enter play."""
from functools import lru_cache
from math import asin, atan2, cos, pi, sin

import RocketSim as rs

from neural_intercept import intercepts


STARTS = ("buildup", "draw_out", "wide_entry")


def _opening(rng, side, size, kind):
    # Design in attacking coordinates. Rotate everything including spin and
    # the direction of travel for Orange.
    u = rng.uniform
    d = 1-2*side
    wing = rng.choice((-1, 1))
    if kind == "buildup":
        x, y = wing*u(180, 1700), u(-1500, -180)
        vx, vy = u(-300, 300), u(120, 440)
        depth = u(2360, 3100)
    elif kind == "draw_out":
        x, y = wing*u(120, 1350), u(0, 1420)
        vx, vy = u(-300, 300), u(-110, 230)
        depth = u(1650, 2200)
    else:
        x, y = wing*u(1830, 2770), u(240, 1510)
        vx, vy = -wing*u(110, 390), u(30, 340)
        depth = u(1720, 2270)
    spin = d*u(.35, 1.)/rs.RLConst.BALL_COLLISION_RADIUS_SOCCAR
    ball = rs.BallState(pos=rs.Vec(d*x, d*y, rs.RLConst.BALL_REST_Z),
                        vel=rs.Vec(d*vx, d*vy, u(30, 250) if rng.random() < .25 else 0.),
                        ang_vel=rs.Vec(-vy*spin, vx*spin, 0.))
    cars = [None]*(2*size)

    def place(slot, px, py, yaw, speed, fuel):
        angle = yaw + side*pi
        cars[slot] = rs.CarState(pos=rs.Vec(d*px, d*py, 17.),
                                 vel=rs.Vec(speed*cos(angle), speed*sin(angle), 0.),
                                 rot_mat=rs.Angle(yaw=angle).as_rot_mat(), boost=fuel)

    # The attacker has time to choose the first touch, but must turn for
    # it. Offset from the ball's line in either direction, not always infield.
    gap = u(500, 790)
    heading = pi/2 + u(-.47, .47)
    turn = rng.choice((-1, 1))*u(asin(185/gap), .53)
    place(side, x-gap*cos(heading), y-gap*sin(heading), heading+turn,
          u(380, 870), u(17, 91))

    # The first defender may be closing, shadowing toward the net or moving
    # laterally across the lane. The opponent policy decides whether to commit.
    px, py = x*(1-depth/(5120-y))+u(-570, 570), y+depth
    move = rng.random()
    if move < .55:
        yaw = atan2(y-py, x-px) + rng.choice((-1, 1))*u(.24, .63)
    elif move < .8:
        yaw = atan2(5120-py, -px) + u(-.65, .65)
    else:
        yaw = (pi if px > 0 else 0.) + u(-.42, .42)
    place(1-side, px, py, yaw, u(280, 1020), u(8, 88))

    if size >= 2:
        # A moving outlet on the opposite side, level, trailing or breaking
        # ahead, and a goal-side opponent who can step up behind the press.
        place(side+2, -wing*u(1050, 2170), y+u(-530, 890),
              pi/2-wing*u(.02, .52), u(450, 1190), u(6, 88))
        place(3-side, u(-925, 925), u(4260, 4630),
              -pi/2+u(-1.3, 1.3), u(95, 630), u(12, 87))
    if size == 3:
        # Support behind the attack and another defender who can intercept
        # the outlet. Avoid starting a teammate or a defender on the ball.
        place(side+4, u(-810, 810), y-u(2040, 2690),
              pi/2+u(-.65, .65), u(620, 1320), u(10, 87))
        place(5-side, -wing*u(1660, 2570), y+u(1600, 2400),
              -pi/2+wing*u(.34, 1.22), u(270, 1050), u(8, 86))
    return ball, cars


@lru_cache(maxsize=1)
def _screening_field():
    return rs.Arena(rs.GameMode.SOCCAR)


def _requires_play(ball, cars, side):
    """Reject openings solved by inaction, throttle or boosting in a straight line."""
    field = _screening_field()
    for car in field.get_cars():
        field.remove_car(car)
    field.ball.set_state(ball)
    score = field.blue_score, field.orange_score
    # A slowly rolling ball can score well after the opening. Check the
    # whole normal training window with no cars at all.
    field.step(45*120)
    if score != (field.blue_score, field.orange_score):
        return False
    # Check the carrier alone and both teams driving straight. Use fresh
    # cars for every trial so suspension impulses cannot leak across resets.
    for throttle, boost, everyone in ((0., False, True), (1., False, False),
                                      (1., True, False), (1., False, True), (1., True, True)):
        for car in field.get_cars():
            field.remove_car(car)
        field.reset_kickoff(0)
        field.ball.set_state(ball)
        for i, state in enumerate(cars):
            car = field.add_car(rs.Team.ORANGE if i % 2 else rs.Team.BLUE)
            car.set_state(state)
            if everyone or i == side:
                car.set_controls(rs.CarControls(throttle=throttle, boost=boost))
        field.step(3*120)
        if any(c.get_state().ball_hit_info.is_valid for c in field.get_cars()):
            return False
    return True


def start(sim, side, kind):
    """Reset once for a live possession. Normal team controls own every tick."""
    if side not in (0, 1) or kind not in STARTS:
        raise ValueError("Invalid attacking side or possession start")
    sim._begin(False)
    for _ in range(64):
        ball, cars = _opening(sim._random, side, len(sim._cars)//2, kind)
        sim._arena.ball.set_state(ball)
        for car, state in zip(sim._cars, cars, strict=True):
            car.set_state(state)
        sim._observe()
        # Leave time for a controlled first touch rather than a 50/50.
        # This is a race estimate only. No participant is slowed or frozen.
        f = sim.neural_frame(side)
        hits = intercepts(f)
        eta = hits[f.me.id].time
        if any(hits[c.id].time <= eta + (.35 if c.team != side else 0.) for c in f.others):
            continue
        if _requires_play(ball, cars, side):
            return
    raise RuntimeError("Could not find a playable attacking possession")
