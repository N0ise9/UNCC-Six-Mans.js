"""Uncued, paired RocketSim races for learning when to accelerate with a dodge."""
from dataclasses import replace
from math import atan2, dist, hypot
from random import Random

import numpy as np
import RocketSim as rs

from arena import Controls
from controller import _ground
from neural_chain import Chain
from neural_entries import pilot
from neural_features import CHANNELS, History, labels
from neural_intercept import intercepts
from neural_movement import _Move
from neural_trials import _car


KINDS = ("speed_flip", "wave_dash", "chain_dash")


def _reset(sim, size, slot, rng, kind, *, longer=False):
    """Start on the floor with room to land, a moving ball and an active challenger."""
    sim.fresh_cars()
    sim._begin(False)
    d, side = (1 if slot % 2 == 0 else -1), rng.choice((-1, 1))
    u = rng.uniform
    if kind == "speed_flip":
        speed, fuel = u(730, 1230), u(34, 72)
        # The verifier needs seven consecutive stable ground observations
        # before contact. Budget the exit as well as the diagonal dodge.
        reach, turn = (4080, 4750), (-.16, -.10)
    elif kind == "wave_dash":
        speed, fuel = u(1240, 1790), u(0, 5)
        reach, turn = (3290, 3900), (-.06, .06)
    else:
        speed, fuel = u(1070, 1350), u(0, 4)
        reach, turn = (3570, 3920), (-.03, .03)
    if longer:
        # Start deep after a slow rotation. Leave space for the approach
        # to develop while the rest of the field moves into position.
        warm = rng.randint(32, 56)
        speed = u(225, 360)
        run = 1000 + (warm - 18) * 300 / 15
        depth = 4515 if kind == "speed_flip" else 4320
        x, y = u(-1650, 1650), -d * u(depth, 4710)
    else:
        warm = rng.randint(0, 10)
        run = warm * speed / 15
        x, y = u(-1700, 1700), -d * min(4580, u(2500, 3930) + run)
        if kind == "speed_flip":
            # Extend the approach from deeper in the runner's own half.
            # Keep the target and the rival's challenge on the same clock.
            y = -d*min(4710, abs(y)+550)
    gap = u(*reach) + run
    bx, by = x + u(-490, 490), y + d * gap
    vx, vy = u(-130, 130), u(-135, 145)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(bx, by, rs.RLConst.BALL_REST_Z),
                                           vel=rs.Vec(vx, vy, 0)))
    # A diagonal dodge has a lateral impulse. Start on either side of the
    # runner's line so the cancellation can point back into the race.
    t = 2 + warm / 15 if longer else 2
    heading = atan2(by + t * vy - y, bx + t * vx - x)
    angle = side * u(*turn) * (1 - run / gap if longer else 1)
    sim._cars[slot].set_state(_car(x, y, 17, heading + angle, speed, fuel))
    rival = rng.choice(range(1 - slot % 2, 2 * size, 2))
    allies, others = iter((-side, side)), iter((-side, side))
    for i, car in enumerate(sim._cars):
        if i == slot:
            continue
        if i == rival:
            rx = bx + (1 if bx < 0 else -1) * u(1350, 2580)
            ry = min(4210, by * d + u(3000, 3760) + warm * 40) * d
        elif i % 2 == slot % 2:
            rx, ry = next(allies) * u(2120, 2950), -d * u(3580, 4330)
        else:
            # Give the runner a clear lane ahead of both covering cars.
            rx, ry = next(others) * u(350, 1480), d * u(4550, 4790)
        car.set_state(_car(rx, ry, 17, atan2(by - ry, bx - rx), u(250, 750), u(25, 70)))
    sim._observe()
    return rival, side, warm, warm + rng.randint(2, 5), u(8 if longer else 6, 300)


def _drive(frame):
    command = pilot("low", frame, 0)
    return replace(command, boost=command.boost and frame.me.boost > 0 and hypot(*frame.me.vel) < 2250)


def _maneuver(frame, kind, side, phase):
    if kind == "speed_flip":
        # Tap jump, release, diagonal dodge and immediately cancel the pitch.
        # Counter the tire impulse on touchdown, then steer by the actual
        # ball line throughout the sustained landing check. Keep the exact
        # discrete controls that this learner can reproduce.
        if phase >= 20 and frame.me.grounded:
            return _drive(frame)
        return Controls(throttle=1, boost=frame.me.boost > 0 and hypot(*frame.me.vel) < 2250,
                        steer=side if phase in (18, 19) else 0,
                        jump=phase in (0, 2), yaw=side if phase == 2 else 0,
                        pitch=-1 if phase == 2 else int(3 <= phase <= 11))
    # Low jump with an active nose lift before the rear wheels land. Use
    # measured height and descent for the dodge, not a second fixed jump.
    car = frame.me
    dash = (not car.grounded and car.pos[2] < 48 and car.vel[2] < -40 and car.pitch > .08
            and frame.flip_available)
    return Controls(throttle=1, jump=phase == 0 or dash,
                    pitch=-1 if dash else int(11 <= phase <= 12))


def _trial(sim, size, slot, seed, kind, baseline=None):
    # Use one quarter of starts for a deeper history. Pair both runs
    # exactly, including the timing of the lead-in and opponents.
    rival, side, warm, launch, clock = _reset(sim, size, slot, Random(seed), kind, longer=seed % 4 == 3)
    d = sim.frame(slot).me.direction
    path, landed, contact = [], False, None
    for tick in range(warm + 50):
        frame = sim.neural_frame(slot, clock - tick / 15)
        if tick == warm and baseline is None:
            hits = intercepts(frame)
            if any(h.car.team == frame.me.team and h.car.id != frame.me.id
                   and h.time < hits[frame.me.id].time + .12 for h in hits.values()):
                return None
            check = (Chain(slot) if kind == "chain_dash"
                     else _Move(kind, slot, hypot(*frame.me.vel)))
        if tick < warm:
            # Both routes share this lead-in. It supplies real play history
            # and previous button states but is not an imitation target.
            cmd = Controls(throttle=float(tick >= warm - 18 or hypot(*frame.me.vel) < 270))
        elif baseline is not None or landed:
            cmd = _drive(frame)
        elif kind == "chain_dash":
            cmd = check.action(frame, tick - launch)
        else:
            cmd = _maneuver(frame, kind, side, tick - launch)
        actions = [None] * (2 * size)
        for i in range(len(actions)):
            car = sim.frame(i)
            if i == slot:
                actions[i] = cmd
            elif i == rival:
                actions[i] = (_drive(car) if tick >= warm
                              else Controls(throttle=float(hypot(*car.me.vel) < 100)))
            else:
                target = (car.me.pos[0] * .7, -car.me.direction * 3600, 17)
                actions[i] = _ground(car.me, target, "cover", 1600)
        goal = sim.step_neural(*actions)
        after = sim.neural_frame(slot)
        if (after.me.demolished or sim._cars[slot].get_state().car_contact_cooldown_timer > 0
                or any(f.touched for i, f in enumerate(sim._frames) if i != slot)):
            return None
        if baseline is not None:
            # Same clock, same moving ball. The plain boosted approach
            # must still be meaningfully short when the maneuver connects.
            if after.touched or goal:
                return None
            if tick == baseline:
                return after
            continue
        if contact is not None:
            if after.scores[1 - slot % 2]:
                return None
            if goal or tick - contact >= 4:
                return (path, position, warm) if (after.ball[1] - origin) * d > 200 else None
            continue
        path.append((frame, cmd))
        if not landed and tick >= launch:
            # The isolated movement evaluator times the takeoff from the
            # start of the maneuver. Keep the observation clock unmodified.
            before = frame
            if warm and kind != "chain_dash":
                before = replace(frame, time=frame.time - warm / 15)
                after = replace(after, time=after.time - warm / 15)
            _, landed = check.step(sim, before, after, cmd, goal)
            if check.closed and not landed:
                return None
        if after.touched:
            if (not landed or not after.me.grounded or d * after.velocity[1] < 650
                    or dist(frame.velocity, after.velocity) < 450):
                return None
            contact, origin, position = tick, after.ball[1], after.me.pos
        if goal:
            return None
    return None


def try_run(sim, size, slot, rng, kind):
    """Imitate only a verified landing followed by a faster, useful first touch."""
    if (size not in (1, 2, 3) or len(sim._cars) != 2 * size
            or not 0 <= slot < 2 * size or kind not in KINDS):
        raise ValueError("Invalid acceleration race")
    seed = rng.getrandbits(60)
    result = _trial(sim, size, slot, seed, kind)
    if result is None:
        return None
    path, position, warm = result
    plain = _trial(sim, size, slot, seed, kind, baseline=len(path) - 1)
    if (plain is None or dist(plain.me.pos, plain.ball) < 235
            or (position[1] - plain.me.pos[1]) * plain.me.direction < 90):
        return None
    # Reconstruct the same untagged two-frame history as match inference.
    history, last, states, targets = History(), None, [], []
    for frame, cmd in path:
        states.append(history.observe(frame, last))
        targets.append(labels({k: getattr(cmd, k) for k in CHANNELS}))
        last = cmd
    x = np.stack([np.concatenate((state, states[max(0, i - 2)])) for i, state in enumerate(states)])
    return x[warm:], np.asarray(targets[warm:], dtype=np.int64)
