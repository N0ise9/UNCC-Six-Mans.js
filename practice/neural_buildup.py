"""Loose-ball attacks with a moving outlet, cover and live defenders."""
from math import atan2

import RocketSim as rs

from neural_trials import _car


def reset(sim, size, slot, rng, level):
    """Return the starting collector's slot. All decisions belong to the policies."""
    if (type(size) is not int or size not in (1, 2, 3) or len(sim._cars) != 2 * size
            or type(slot) is not int or slot not in (0, 1) or not 0 <= level <= 1):
        raise ValueError("Invalid buildup start")
    sim._begin(False)
    attackers = list(range(slot, 2 * size, 2))
    defenders = list(range(1 - slot, 2 * size, 2))
    rng.shuffle(attackers)
    rng.shuffle(defenders)
    # Plan in the attacking team's coordinates, then rotate the entire field.
    d = 1 if slot == 0 else -1
    u = rng.uniform
    wing = rng.choice((-1, 1))
    drift = rng.choice((-1, 1))
    x = wing * u(260, 1250 + 550 * level)
    y = u(100, 1300) - 1500 * level
    vx, vy = drift * u(75, 150 + 125 * level), u(0, 40)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(d * x, d * y, rs.RLConst.BALL_REST_Z),
                                           vel=rs.Vec(d * vx, d * vy, 0)))

    def place(index, cx, cy, tx, ty, speed, boost):
        yaw = atan2(d * (ty - cy), d * (tx - cx))
        sim._cars[index].set_state(_car(d * cx, d * cy, 17, yaw, speed, boost))

    # Both coasting and a full-speed straight run miss the rolling ball.
    # Steering toward its future position is required even at level zero.
    gap = u(600, 760) + 140 * level
    place(attackers[0], x + u(-330, 330), y - gap, x - drift * u(320, 410), y,
          u(230, 480), u(42 - 37 * level, 85 - 20 * level))
    if size >= 2:
        # A diagonal passing option on the other wing, clear of the ball's
        # path. The receiver still has to read the release and turn into it.
        ox = -wing * u(1450, 2280)
        place(attackers[1], ox, y + u(900, 1320), ox * .4, y + 2250,
              u(220, 610), u(15, 80))
    if size == 3:
        # Cover a lane rather than pointing the last car straight at the ball.
        place(attackers[2], u(-850, 850), y - u(2050, 2750), x - drift * 650, y,
              u(180, 620), u(10, 75))

    # More difficult starts shorten the available time and move the team
    # farther from goal. The closest defender can close down the ball,
    # approach from the side or turn back to shadow the attack.
    look = rng.random()
    if look < .45 - .30 * level:
        # A counterattack. The first defender is recovering from behind,
        # the second can still cover the goal if the attackers hesitate.
        place(defenders[0], wing * u(2800, 3200), y - u(1020, 1550), x, y + 600,
              u(460, 750), u(10, 62))
        if size >= 2:
            place(defenders[1], -wing * u(2200, 2980), u(3390, 3770), 0, 4650,
                  u(120, 490), u(18, 84))
        if size == 3:
            place(defenders[2], -wing * u(2160, 2850), y - u(950, 1550), ox, y + 850,
                  u(180, 640), u(15, 78))
    else:
        px = x + wing * u(-650, 1130)
        py = min(3220, y + u(2300, 2780) - 990 * level)
        place(defenders[0], px, py, x + vx, py + 1100 if look > .83 else y,
              u(210, 400) + 220 * level, u(12, 74))
        if size >= 2:
            place(defenders[1], u(-940, 940), u(4090, 4530), x * .45, y,
                  u(70, 380), u(18, 84))
        if size == 3:
            place(defenders[2], -wing * u(1650, 2450), u(3470, 3790), ox, y + 400,
                  u(130, 530), u(15, 78))
    sim._observe()
    return attackers[0]
