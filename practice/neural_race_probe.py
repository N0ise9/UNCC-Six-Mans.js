"""Read-only, uncued first-touch races in RocketSim.

Boosted counts starts with an early boosted decision (first 1/3 s). Speed
is mean car speed then, or at contact if earlier. Jumped requires takeoff.
First touches must be uncontested in that step. HighFirst requires the car
airborne above 250 and useful measures just the immediate forward impulse.
"""
import argparse
import json
from collections import Counter
from dataclasses import replace
from math import cos, dist, hypot, pi, sin
from pathlib import Path
from random import Random

import RocketSim as rs

import neural_acceleration as accel
from arena import Controls
from controller import _ground
from neural_chain import Chain
from neural_intercept import intercepts
from neural_live import driver_path, load_approved
from neural_movement import _Move
from neural_trials import _car
from neural_watch import Driver, FOLDER
from simulation import Simulation


def _charge(kind, tick):
    """Open-loop opponent. Also used to check that each race is winnable."""
    if kind == "ground":
        return Controls(throttle=1., boost=True)
    return Controls(throttle=1., boost=True, jump=tick < 3 or tick == 4,
                    pitch=1. if tick < 3 else -1. if tick in (3, 5, 6) else 0.)


def _start(sim, size, kind, race, index):
    # Hold Norm, the ball and the clock fixed across races. Only change
    # who else is already moving into the intercept.
    seed = f"race-probe-v1/{size}/{kind}/{index}"
    sim.fresh_cars()
    sim._begin(False)
    rng = Random(seed)
    u = rng.uniform
    slot = 2 * rng.randrange(size) + index % 2
    rival = 2 * rng.randrange(size) + 1 - slot % 2
    leader = {"beaten": rival, "teammate": (slot + 2) % (size * 2)}.get(race)
    d = 1 if slot % 2 == 0 else -1
    x, y, vx, vy = u(-1250, 1250), u(-950, 950), u(-115, 115), u(-100, 100)
    speed, heading = u(680, 950), d * pi / 2 + u(-.30, .30)
    if kind == "air":
        # Vary height, climb rate and closing speed, with a crossing point
        # inside a boosted double jump's flight envelope.
        t, z = u(.84, 1.25), u(375, 860)
        vz = (518 + 330 * (t - 1) - z) / t + 325 * t
        gap = speed * t + 520 * t * t + 55
        trail = 190
    else:
        t, z, vz = 1.25, rs.RLConst.BALL_REST_Z, 0.
        gap = u(1830, 2210)
        trail = 285
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y, z), vel=rs.Vec(vx, vy, vz)))
    for i, car in enumerate(sim._cars):
        a = heading if i % 2 == slot % 2 else heading + pi
        if i == leader:
            # The committed car is already on a ballistic path to the
            # same ball. It needs no further boost or jump to get there.
            s = .48
            state = _car(x + vx * s - 1600 * s * cos(a), y + vy * s - 1600 * s * sin(a),
                         z if kind == "air" else 17, a, 1600, 30, airborne=kind == "air")
            state.vel = rs.Vec(state.vel.x, state.vel.y, vz)
        elif i in (slot, rival):
            length = gap + (0 if i == slot else trail)
            state = _car(x + vx * t - length * cos(a), y + vy * t - length * sin(a),
                         17, a, speed, 70)
        else:
            # The remaining cars are recovering well outside the race.
            state = _car((-1 if i < 2 else 1) * (900 + 350 * i), (1 if i % 2 else -1) * 3800,
                         17, a, 500, 40)
        car.set_state(state)
    sim._observe()
    return slot, rival, leader, u(15., 280.)


def _measure(result, tick, slot, frame, action, sim):
    after = sim.frame(slot)
    if tick < 5:
        result["boosted"] |= action.boost and frame.me.boost > 0
        result["speed"] = round(hypot(*after.me.vel))
    result["jumped"] |= action.jump and frame.me.grounded and not after.me.grounded
    hits = [i for i, f in enumerate(sim._frames) if f.touched]
    if hits == [slot]:
        result["first"] = True
        result["highFirst"] = not after.me.grounded and after.me.pos[2] > 250
        result["useful"] = (dist(frame.velocity, after.velocity) > 220
                            and after.velocity[1] * after.me.direction > 300)
    return hits


def _empty():
    return dict(boosted=False, jumped=False, speed=0, first=False, highFirst=False, useful=False)


def _trial(sim, driver, size, kind, race, index):
    slot, rival, leader, clock = _start(sim, size, kind, race, index)
    result = _empty()
    controls = [Controls()] * (2 * size)
    delay = 5 if kind == "air" else 0
    for tick in range(32):
        frame = sim.neural_frame(slot, clock - tick / 15)
        controls[slot] = action = driver.step(frame)
        if rival != leader:
            controls[rival] = _charge(kind, tick - delay) if tick >= delay else Controls(throttle=1.)
        goal = sim.step_neural(*controls)
        hits = _measure(result, tick, slot, frame, action, sim)
        if hits or goal:
            break
    result["leaderFirst"] = hits == [leader]
    result["rivalFirst"] = hits == [rival]
    return result


def benchmark(weights, pairs=12, sizes=(1, 2, 3), *, driver_factory=Driver):
    """Pin weights once, resetting both physics and uncued seat memory on every start."""
    if type(pairs) is not int or pairs < 1:
        raise ValueError("Pairs must be a positive integer")
    rows = []
    for size in sizes:
        sim = Simulation(0, size, reference=True)
        for kind in ("ground", "air"):
            for race in ("open", "beaten", "teammate")[:2 if size == 1 else 3]:
                totals = Counter()
                for i in range(pairs):
                    totals.update(_trial(sim, driver_factory(weights), size, kind, race, i))
                totals["speed"] = round(totals["speed"] / pairs)
                rows.append(dict(size=size, kind=kind, race=race, pairs=pairs, **totals))
    return rows


def _opportunity(frame, forecast):
    """Flag a plausible race before seeing anyone's next action or outcome."""
    me = frame.me
    if me.demolished or not me.grounded or me.pos[2] > 40 or me.boost < 15 or hypot(*me.vel) > 2000:
        return
    hit = forecast[me.id]
    x, y, z = hit.point
    if not .45 <= hit.time <= 1.55 or abs(x) > 3700 or abs(y) > 4750:
        return
    dx, dy = x - me.pos[0], y - me.pos[1]
    if dx * cos(me.yaw) + dy * sin(me.yaw) < .65 * max(700., hypot(dx, dy)):
        return
    for other in forecast.values():
        if other.car.id == me.id:
            continue
        margin = .12 if other.car.team == me.team else -.08
        if other.time < hit.time + margin:
            return
    if z < 150:
        return "ground"
    if z > 320 and frame.ball[2] > 240:
        return "air"


def rolling(weights, pairs=12, sizes=(1, 2, 3), *, driver_factory=Driver):
    """Measure live decisions after two seconds of continuous uncued self-play.

    Counts are estimates. Models share starts but can create different races.
    A race ends at first contact, a goal or two seconds, whichever comes first.
    """
    if type(pairs) is not int or pairs < 1:
        raise ValueError("Pairs must be a positive integer")
    rows = []
    for size in sizes:
        totals = {kind: Counter(_empty()) for kind in ("ground", "air")}
        sim = Simulation(f"rolling-probe-v1/{size}", size, reference=True)
        for _ in range(pairs):
            sim.fresh_cars()
            sim.reset("midfield")
            drivers = [driver_factory(weights) for _ in sim._cars]
            active = {}
            for tick in range(150):
                frames = [sim.neural_frame(i, 180 - tick / 15) for i in range(len(drivers))]
                if 30 <= tick <= 120:
                    forecast = intercepts(frames[0])
                    for i, frame in enumerate(frames):
                        if i % 2 not in active and (kind := _opportunity(frame, forecast)):
                            active[i % 2] = (i, kind, tick, _empty())
                controls = [d.step(f) for d, f in zip(drivers, frames)]
                goal = sim.step_neural(*controls)
                for team, (i, kind, start, result) in list(active.items()):
                    hits = _measure(result, tick - start, i, frames[i], controls[i], sim)
                    if hits or goal or tick - start >= 29:
                        totals[kind].update(result)
                        totals[kind]["races"] += 1
                        del active[team]
                if goal:
                    break
        for kind, row in totals.items():
            count = row.pop("races", 0)
            row["speed"] = round(row["speed"] / count) if count else None
            rows.append(dict(size=size, kind=kind, games=pairs, races=count, **row))
    return rows


def _acceleration_trial(sim, driver, size, kind, index):
    slot = index % (2 * size)
    rng = Random(8533051 + 100 * size + index)
    rival, _, warm, _, clock = accel._reset(sim, size, slot, rng, kind)
    controls = [None] * (2 * size)
    check = None
    fast = landed = False
    for tick in range(warm + 45):
        frame = sim.neural_frame(slot, clock - tick / 15)
        # No imposed run-up or launch cue. Only the opponent uses the delay.
        controls[slot] = action = driver.step(frame)
        controls[rival] = Controls() if tick < warm else accel._drive(sim.frame(rival))
        for i, other in enumerate(sim._frames):
            if i not in (slot, rival):
                car = other.me
                target = (car.pos[0] * .7, -car.direction * 3600, 17)
                controls[i] = _ground(car, target, "cover", 1600)
        goal = sim.step_neural(*controls)
        after = sim.neural_frame(slot)
        native = sim._cars[slot].get_state()
        fast |= native.is_supersonic
        if (check is None and action.jump and frame.me.grounded and native.has_jumped
                and not after.me.grounded and after.me.vel[2] > 0):
            launch = frame.time
            check = Chain(slot) if kind == "chain_dash" else _Move(kind, slot, hypot(*frame.me.vel))
        if check is not None and not check.closed:
            # Time the evaluator from the first real takeoff, leaving the
            # network's entire observation history on the original clock.
            _, landed = check.step(sim, replace(frame, time=frame.time - launch),
                                   replace(after, time=after.time - launch), action, goal)
        hits = [i for i, f in enumerate(sim._frames) if f.touched]
        if hits or goal:
            break
    return dict(jumped=check is not None, supersonic=fast, first=hits == [slot],
                verified=landed, verifiedFirst=landed and hits == [slot])


def acceleration(weights, pairs=20, sizes=(1, 2, 3), *, driver_factory=Driver):
    """Count verified mechanics separately from speed and winning the race."""
    if type(pairs) is not int or pairs < 1:
        raise ValueError("Pairs must be a positive integer")
    rows = []
    for size in sizes:
        sim = Simulation(0, size, reference=True)
        for kind in accel.KINDS:
            totals = Counter()
            for i in range(pairs):
                totals.update(_acceleration_trial(sim, driver_factory(weights), size, kind, i))
            rows.append(dict(size=size, kind=kind, pairs=pairs, **totals))
    return rows


def refuel(weights, pairs=8, sizes=(2, 3), *, driver_factory=Driver):
    """Fixed unseen routes. Verification and selection are independent of the model."""
    from neural_refuel import _Run, _trial as route
    if type(pairs) is not int or pairs < 1:
        raise ValueError("Pairs must be a positive integer")
    rows = []
    for size in sizes:
        if size not in (2, 3):
            raise ValueError("Boost recovery needs a teammate")
        sim = Simulation(0, size, reference=True)
        for kind in ("corner", "mid", "small"):
            solved = 0
            for side in (0, 1):
                rng = Random(f"refuel-probe-v1/{size}/{kind}/{side}")
                accepted = 0
                for _ in range(200 * pairs):
                    # Training uses bit 86. No failure by the tested model
                    # can remove a case or trigger another attempt on it.
                    run = _Run(size, 2*rng.randrange(size)+side, kind, (1 << 87) | rng.getrandbits(63))
                    if route(sim, run, lambda: None, idle=True)[0] != "clear":
                        continue
                    if route(sim, run, lambda: None)[0] != "ready":
                        continue
                    driver = driver_factory(weights)
                    result, _ = route(sim, run, lambda: None,
                                      driver=lambda frames, reset: [driver.step(frames[0])])
                    solved += int(result == "ready")
                    accepted += 1
                    if accepted == pairs:
                        break
                else:
                    raise RuntimeError(f"Too few verified {kind} routes in {size}v{size} on side {side}")
            rows.append(dict(size=size, kind=kind, starts=2*pairs, solved=solved))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=driver_path(FOLDER / "exhibition.npz"))
    parser.add_argument("--pairs", type=int, help="Starts per test (8 per side for refuel, 20 for acceleration, otherwise 12)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rolling", action="store_true", help="Use continuous self-play instead of paired races")
    mode.add_argument("--acceleration", action="store_true", help="Test speed flips, wave dashes and chain dashes")
    mode.add_argument("--refuel", action="store_true", help="Test collecting boost and returning to support")
    args = parser.parse_args()
    generation, model = load_approved(args.export)
    run = refuel if args.refuel else acceleration if args.acceleration else rolling if args.rolling else benchmark
    rows = run(model) if args.pairs is None else run(model, args.pairs)
    print(json.dumps(dict(generation=generation, rows=rows)))
