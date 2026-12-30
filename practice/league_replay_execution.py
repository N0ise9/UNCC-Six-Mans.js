"""Independent execution checks from anonymous held-out Soccar approaches.

Replay packets end at the handover. Only the scorer sees what happened next.
Every seat is a physical RocketSim car, with the same frozen traffic policy
for both trials. No input labels, replay trajectories or scripted opponents
are used after handover.
"""
from collections import Counter
from dataclasses import replace
from math import dist, hypot
from typing import NamedTuple

import numpy as np

from scenes import valid_scene


class Case(NamedTuple):
    size: int
    slot: int
    history: np.ndarray
    arrival: float
    flight: tuple
    impulse: tuple


def _scene(row):
    # reset_scene expects alternating seats. Its legacy source category is
    # required only by the scene validator and never passed to a controller.
    return dict(source="elite", ball=row[7:10].tolist(), ballVelocity=row[10:13].tolist(),
                ballSpin=row[13:16].tolist(),
                cars=[dict(p=c[:3].tolist(), v=c[3:6].tolist(), q=c[6:10].tolist(),
                           omega=c[10:13].tolist(), boost=float(c[13]))
                      for c in row[16:].reshape(-1, 21)])


def _aligned(a, b, cosine):
    return sum(x*y for x, y in zip(a, b)) >= cosine*hypot(*a)*hypot(*b)


def _supported(car):
    # Match the floor branch of simulation._replay_car without importing
    # RocketSim in the trainer. A replay can't prove a spare airborne flip.
    if car[2] > 32:
        return False
    x, y, z, w = map(float, car[6:10])
    k = 2/max(1e-8, x*x+y*y+z*z+w*w)
    up = k*(x*z+w*y), k*(y*z-w*x), 1-k*(x*x+y*y)
    return up[2] > .7 and abs(sum(a*b for a, b in zip(car[3:6], up))) <= 200


def cases(frames, limit=2):
    """Sample clean, isolated touches across colors and phases of one game."""
    rows = np.asarray(frames, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] not in (58, 100, 142):
        raise ValueError("Expected a decoded Soccar replay")
    if not len(rows) or limit <= 0:
        return []
    size = (rows.shape[1]-16)//42
    cars = rows[:, 16:].reshape(len(rows), 2*size, 21)
    t, ball = rows[:, 0], rows[:, 7:10]
    dt = np.diff(t)
    if (not (rows[:, 1] == size).all() or not (dt > 0).all()
            or not np.isfinite(rows[:, :16]).all() or not np.isfinite(cars[..., :14]).all()):
        return []
    dv = np.diff(rows[:, 10:13], axis=0, prepend=rows[:1, 10:13])
    dv[1:, 2] += 650*dt
    force = np.linalg.norm(dv, axis=1)
    # A vertical floor bounce beside a parked car is not a touch.
    hits = np.flatnonzero((force > 500) & ((ball[:, 2] > 170) |
                          (np.linalg.norm(dv[:, :2], axis=1) > 400)))
    if not len(hits):
        return []
    # Spread the search through the game, avoiding a bias toward the opening.
    gap = np.linalg.norm(cars[..., :3]-ball[:, None], axis=-1)
    best = np.minimum(gap[hits-1], gap[hits])
    order = np.argsort(best, axis=1)
    choice = np.take_along_axis(best, order[:, :2], axis=1)
    possible = (choice[:, 0] < 220) & (choice[:, 1] > 320)
    indices = np.flatnonzero(possible)
    indices = indices[np.argsort((hits[indices]*.61803398875) % 1)]
    found = []
    for k in indices[:128]:
        i, seat = int(hits[k]), int(order[k, 0])
        # Begin far enough away to require driving. Vary the available time
        # and allow for the replay's native timestamp quantization.
        start, end = np.searchsorted(t, [t[i]-.65-.1*(i % 4), t[i]+.14])
        if (not start or end >= len(rows) or t[i]-t[start] < .55
                or not _supported(cars[start, seat])):
            continue
        past = np.searchsorted(t, t[start]-np.arange(9, 0, -1)/15)
        a = int(past[0])
        section = rows[a:end+1]
        if (past[-1] >= start or (np.diff(past) <= 0).any() or (dt[a:end] > .08).any()
                or (section[:, 2] != rows[i, 2]).any() or section[:, 6].any()
                or (section[:, 4:6] != rows[i, 4:6]).any()
                or (force[start+1:i] > 320).any() or (force[i+1:end+1] > 320).any()):
            continue
        close = ball[i-1:end+1]
        if ((np.abs(close[:, 0]) > 3860).any() or (np.abs(close[:, 1]) > 4880).any()
                or (np.abs(close[:, :2]).sum(1) > 7700).any() or (close[:, 2] > 1840).any()
                or np.delete(gap[i-1:end+1], seat, axis=1).min() < 260):
            continue
        flight = (ball[end]-ball[i])/(t[end]-t[i])
        if (gap[start, seat] < 550 or gap[start].min() < 280
                or dist(cars[start, seat, :3], cars[i, seat, :3]) < 320
                or hypot(*flight) < 500 or not _aligned(flight, rows[i, 10:13], .85)):
            continue
        slot = 2*(seat % size) + seat//size
        selected = np.r_[past, start]
        history = rows[selected]
        history[:, 16:] = cars[selected].reshape(len(history), 2, size, 21).transpose(
            0, 2, 1, 3).reshape(len(history), -1)
        history[-1, 16:].reshape(-1, 21)[:, 14:] = 0.  # no human command at handover
        if not all(valid_scene(_scene(row), size) for row in history):
            continue
        found.append(Case(size, slot, history, float(t[i]-t[start]),
                          tuple(flight.tolist()), tuple(dv[i].tolist())))
        if len(found) >= limit and (limit == 1 or len({c.slot % 2 for c in found}) == 2):
            break
    if len(found) > limit:
        color = found[0].slot % 2
        found.sort(key=lambda c: c.slot % 2 == color)
    return found[:limit]


def _drive(history, slot, policy, traffic):
    """Run the controllers without providing a target, arrival or future state."""
    from arena import Controls
    from match_exchange import values
    from match_forecast import forecast
    from match_free_play import Adapter
    from match_policy import goal_lane
    from match_rollout import MOTOR_HZ
    from match_rotation import Rotation
    from simulation import Simulation

    size = (history.shape[1]-16)//42
    sim = Simulation(3623+slot, size, reference=True, stable_pickups=True)
    if not sim.stable_pickups:
        raise RuntimeError("Unverified replay execution pickup order")
    drivers = [Adapter(policy if j == slot else traffic, None) for j in range(2*size)]
    rotations = [Rotation(), Rotation()]
    counts = Counter()
    scores = tuple(map(int, history[-1, 4:6]))

    def observe(time, remaining):
        frames = [replace(sim.neural_frame(j, remaining), time=time, scores=scores)
                  for j in range(len(drivers))]
        roles = {}
        if size > 1:
            for side, rotation in enumerate(rotations):
                view = forecast(frames[side])
                assignments, _ = rotation.observe(view, goal_lane(view, 1-side), counts)
                roles.update(assignments)
        return [(f, roles.get(f.me.id)) for f in frames]

    # Prime temporal features and rotation from the observation prefix only.
    for row in history[:-1]:
        sim.reset_scene(_scene(row))
        for driver, (frame, role), car in zip(drivers, observe(float(row[0]), float(row[3])),
                                              row[16:].reshape(-1, 21), strict=True):
            driver.prepare(frame, role, None)
            driver.last = frame
            throttle, steer, jump, boost, slide = np.nan_to_num(car[14:19])
            driver.executed(Controls(float(throttle), float(steer), jump=bool(jump),
                                     boost=bool(boost), handbrake=bool(slide)))
    # Traffic that starts airborne has no unverified spare jump or flip,
    # identically for both policies. The measured seat starts on its wheels.
    sim.reset_scene(_scene(history[-1]))
    sim.brake_slots = tuple(range(len(drivers)))
    initial = sim.frame(slot).me.pos
    stamp, remaining = float(history[-1, 0]), float(history[-1, 3])

    def midpoint(tick, frames):
        return [driver.midpoint(f) for driver, f in zip(drivers, frames, strict=True)]

    hit = None
    for tick in range(24):
        now = tick/MOTOR_HZ
        before = sim.frame(slot)
        commands = [driver.step(f, role, None)[0] for driver, (f, role) in
                    zip(drivers, observe(stamp+now, max(0., remaining-now)), strict=True)]
        goal = sim.step_neural(*commands, refine=midpoint, midpoint_only=True)
        for driver, car in zip(drivers, sim._cars, strict=True):
            driver.executed(Controls(*values(car.get_controls())))
        after = sim.frame(slot)
        interfered = any(sim.frame(j).touched for j in range(len(drivers)) if j != slot)
        if hit is None:
            if interfered:
                return None
            if after.touched:
                impulse = tuple(b-a for a, b in zip(before.velocity, after.velocity))
                if dist(initial, after.me.pos) < 200:
                    return None
                hit = tick, impulse, after.ball
        elif interfered:
            return hit[0], hit[1], None
        elif tick == hit[0]+2:
            return hit[0], hit[1], tuple((b-a)*MOTOR_HZ/2 for a, b in zip(hit[2], after.ball))
        if goal:
            break
    return (hit[0], hit[1], None) if hit else None


def evaluate(cases, candidate, baseline):
    """Score matched approaches. Require both the intended impulse and exit."""
    from match_rollout import MOTOR_HZ
    result = dict(attempts=0, candidate=dict(contacts=0, directions=0),
                  baseline=dict(contacts=0, directions=0))
    for case in cases:
        result["attempts"] += 1
        for name, driver in (("candidate", candidate), ("baseline", baseline)):
            hit = _drive(case.history, case.slot, driver, baseline)
            if hit is None or abs((hit[0]+.5)/MOTOR_HZ-case.arrival) > .32:
                continue
            result[name]["contacts"] += 1
            _, impulse, flight = hit
            if (flight is not None and hypot(*flight) >= 300 and hypot(*impulse) >= 250
                    and _aligned(impulse, case.impulse, .5) and _aligned(flight, case.flight, .8)):
                result[name]["directions"] += 1
    return result
