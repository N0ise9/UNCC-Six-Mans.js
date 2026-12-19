"""Loose-ball attacks with a moving outlet, cover and live defenders."""
from math import atan2, hypot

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


TEAM_STARTS = ("short", "long", "back", "wall")


def reset_team(sim, size, slot, rng, level, *, kind=None):
    """Offer a passing lane in a live attack. Only the collector's slot is returned."""
    if (type(size) is not int or size not in (2, 3) or len(sim._cars) != 2 * size
            or type(slot) is not int or slot not in (0, 1) or not 0 <= level <= 1
            or (kind is not None and kind not in TEAM_STARTS)):
        raise ValueError("Invalid team buildup start")
    sim._begin(False)
    attackers = list(range(slot, 2 * size, 2))
    defenders = list(range(1 - slot, 2 * size, 2))
    rng.shuffle(attackers)
    rng.shuffle(defenders)
    if kind is None:
        kind = rng.choice(TEAM_STARTS)
    d = 1 if slot == 0 else -1
    side = d * rng.choice((-1, 1))
    u = rng.uniform

    def place(index, cx, cy, tx, ty, speed, boost):
        yaw = atan2(d * (ty - cy), side * (tx - cx))
        sim._cars[index].set_state(_car(side * cx, d * cy, 17, yaw, speed, boost))

    # Set the receiver's position, not its destination. A carry, shot or
    # alternate lane can be better once the defenders make their decisions.
    if kind == "short":
        x, y = u(560, 1120), u(450, 1250)
        ox, oy = x - u(980, 1310), y + u(530, 840)
    elif kind == "long":
        x, y = u(1200, 1700), u(200, 900)
        ox, oy = x - u(2100, 2620), y + u(1000, 1480)
    elif kind == "back":
        # A diagonal reset in the attacking half, away from our own net.
        x, y = u(1000, 1800), u(1400, 1900)
        ox, oy = x - u(1270, 1650), y - u(520, 890)
    else:
        # A defender can cut through the inside lane. Space outside gives
        # the collector another option via the side wall.
        x, y = u(2850, 3120), u(400, 950)
        ox, oy = u(2310, 2660), y + u(1760, 2110)

    # Approach across a rolling ball. The collector starts off-angle and
    # must steer even on the easiest starts. Mirror the outlet across the
    # wall for a possible bank, keeping the loose ball rolling infield.
    dx = (8000 - ox if kind == "wall" else ox) - x
    dy = oy - y
    length = hypot(dx, dy)
    fx, fy = dx / length, dy / length
    nx, ny = (-fy, fx) if kind == "wall" else (fy, -fx)
    drift = u(75, 140 + 55 * level)
    # Keep the unattended ball out of the path of the closest defender.
    vx, vy = nx * drift, ny * drift
    if kind == "wall":
        vx, vy = -drift, 0.
    elif kind == "back":
        vx, vy = 0., drift
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(side * x, d * y, rs.RLConst.BALL_REST_Z),
                                           vel=rs.Vec(side * vx, d * vy, 0)))
    gap = u(650, 780) + 95 * level
    offset = u(305, 405)
    place(attackers[0], x - fx * gap, y - fy * gap, x - nx * offset, y - ny * offset,
          u(220, 410), u(45 - 30 * level, 88 - 15 * level))
    place(attackers[1], ox, oy, ox * .7, oy + 1100, u(180, 430), u(19, 78))
    if size == 3:
        place(attackers[2], u(-260, 260), y - u(2250, 2900), -640, y,
              u(210, 440), u(15, 70))

    # First defender squeezes from inside. Pressure arrives earlier at
    # higher levels, with separate goal and weak-side cover throughout.
    if kind == "wall":
        px, py = ox - u(370, 510), y + u(1130, 1270) - 140 * level
        place(defenders[0], px, py, ox + 700, y + 150, u(300, 450) + 150 * level, u(15, 76))
    else:
        px = x - (u(620, 920) if kind == "back" else u(140, 410))
        py = min(3420, y + u(2210, 2660) - 920 * level)
        place(defenders[0], px, py, px - 450, y, u(170, 370) + 240 * level, u(15, 76))
    place(defenders[1], u(-820, 820), u(4210, 4510), -490, y, u(110, 390), u(16, 81))
    if size == 3:
        place(defenders[2], u(-2640, -2080), u(3200, 3670), -1180, y,
              u(120, 510), u(20, 76))
    sim._observe()
    return attackers[0]
