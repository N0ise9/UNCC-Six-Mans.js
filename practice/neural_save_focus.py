"""Outcome-checked on-net starts for ordinary, uncued team practice."""
from dataclasses import replace
from math import atan2, cos, pi, sin

import RocketSim as rs

from neural_trials import _car, _on_target, reset_skill
from simulation import Simulation


KINDS = ("low", "cross_post", "high")


def direct_threat(frame):
    """Check the ball-only continuation with RocketSim, including posts/bounces."""
    if frame.velocity[1] * frame.me.direction >= -800:
        return False
    return _on_target(replace(frame, me=replace(frame.me, team=1 - frame.me.team)))


def reset(sim, size, slot, rng, *, kind=None):
    """Place a fresh shot; caller must fall back when no on-net setup is found.

    No objective, forced defense controller, or fabricated contact. Frozen
    physical starts use both team colors. Normal teammates/rivals play on.
    """
    kind = rng.choice(KINDS) if kind is None else kind
    if kind not in KINDS:
        raise ValueError("Unknown save setup")
    u = rng.uniform
    # Keep the existing spread and mobility of the other five seats.
    reset_skill(sim, size, slot, "defense", rng, .65)
    d = 1 - 2 * (slot % 2)
    for _ in range(6):
        side = rng.choice((-1, 1))
        y = -d * u(2010, 2640)
        goal_x = side * u(285, 595)
        x = (-side if kind == "cross_post" else side) * u(270, 1100)
        speed = u(1800, 2240)
        t = (5120 + d * y) / speed
        vx = (goal_x - x) / t
        if kind == "high":
            z = u(285, 440)
            end_z = u(305, 470)
            vz = (end_z - z + 325 * t * t) / t
        else:
            z, vz = rs.RLConst.BALL_REST_Z, 0.
        sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y, z),
                                               vel=rs.Vec(vx, -d * speed, vz)))

        # Set up off the line, but with time to turn and reach the
        # intercept. Aim partly toward a crossing point rather than
        # handing the learner a straight drive through the ball.
        cy = -d * u(3940, 4530)
        expected_x = x + vx * ((d * y - d * cy) / speed)
        cx = expected_x - side * u(470, 790 if kind == "high" else 960)
        desired = atan2(d * u(170, 360), expected_x - cx)
        heading = desired + rng.choice((-1, 1)) * u(.23, .65)
        drive = u(260, 580)
        car = _car(cx, cy, 17, heading, drive, u(36, 85))
        # Some starts already have lateral momentum; this demands a
        # decision whether to carry it into the save or brake/turn.
        if kind == "cross_post":
            car.vel = rs.Vec(cos(heading + .25) * drive, sin(heading + .25) * drive, 0.)
        sim._cars[slot].set_state(car)
        sim._observe()
        if direct_threat(sim.frame(slot)):
            return True
    return False


def _run_panel(sim, size, slot, kind, seed, model, teammates):
    from math import dist
    from random import Random

    from arena import Controls
    from neural_play import ScriptedTeam, threat
    from neural_watch import Driver

    sim.fresh_cars()
    if not reset(sim, size, slot, Random(seed), kind=kind):
        return None
    side = slot % 2
    own = tuple(range(side, 2 * size, 2))
    away = tuple(range(1 - side, 2 * size, 2))
    own_drivers = {i: Driver(model if i == slot else teammates) for i in own
                   if (model if i == slot else teammates) is not None}
    opponent = ScriptedTeam(("aggressive", "defensive", "control")[seed % 3])
    first = ()
    touched = own_goal = conceded = False
    direct_save = False
    for tick in range(60):
        frames = [sim.neural_frame(i, 110. - tick / 15) for i in range(2 * size)]
        actions = [Controls()] * (2 * size)
        for i, driver in own_drivers.items():
            actions[i] = driver.step(frames[i])
        for i, action in zip(away, opponent([frames[i] for i in away], tick == 0), strict=True):
            actions[i] = action
        goal = sim.step_neural(*actions)
        frames = sim._frames
        current = frames[slot]
        contacts = tuple(i for i, f in enumerate(frames) if f.touched)
        if contacts and not first:
            first = contacts
            direct_save = (first == (slot,) and not direct_threat(current)
                           and threat(current, -current.me.direction) <= .08)
        touched |= slot in contacts
        own_goal = current.scores[side] > 0
        conceded = current.scores[1 - side] > 0
        if goal:
            break
    end = sim.frame(slot)
    ball = end.ball
    enemy_distance = min(dist(sim.frame(i).me.pos, ball) for i in away)
    own_distance = min(dist(sim.frame(i).me.pos, ball) for i in own)
    danger = (not own_goal and not conceded and
              (direct_threat(end) or threat(end, -end.me.direction) > .08 or
               (ball[1] * end.me.direction < -2800 and enemy_distance < 410
                and enemy_distance + 180 < own_distance)))
    return dict(starts=1, touched=int(touched), first=int(first == (slot,)),
                direct=int(direct_save), safe=int(direct_save and not conceded and not danger),
                conceded=int(conceded), danger=int(danger))


def panel(weights_by_name, pairs=12, sizes=(1, 2, 3)):
    """Fresh uncued shot comparisons, with the same control teammates and opponents.

    Pass frozen export arrays by name, including "control". A None model
    selects the idle defender. Return counts stratified by shot family.
    These seed families are reserved for evaluation, never used by reset callers.
    """
    from collections import Counter

    if not weights_by_name or not 1 <= pairs <= 64:
        raise ValueError("Use bounded matched save trials")
    teammates = weights_by_name.get("control", next(iter(weights_by_name.values())))
    rows = []
    for size in sizes:
        for j, kind in enumerate(KINDS):
            for name, model in weights_by_name.items():
                counts = Counter(starts=0, touched=0, first=0, direct=0, safe=0, conceded=0, danger=0)
                for i in range(pairs):
                    seed = 9101083 + 100003 * size + 6569 * j + i
                    sim = Simulation(seed, size, reference=True)
                    scored = _run_panel(sim, size, i % (2 * size), kind, seed, model, teammates)
                    if scored is not None:
                        counts.update(scored)
                rows.append(dict(size=size, kind=kind, policy=name, **counts))
    return rows
