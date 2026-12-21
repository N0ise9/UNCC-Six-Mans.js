"""Verify floor-to-air races in fresh training simulations, away from qualification."""
from collections import OrderedDict
from dataclasses import replace
from math import atan2, cos, dist, hypot, remainder, sin, tau
from random import Random

import numpy as np
import RocketSim as rs

from arena import Controls
from neural_aerial_teacher import Flight, _climbs, plan
from neural_features import CHANNELS, History, INPUTS, labels
from neural_play import ScriptedTeam, threat
from neural_races import drive, read
from neural_trials import _car
from simulation import Simulation


HEIGHTS = (800, 1000, 1300, 1600)


def momentum(frame):
    """Propose a boost-free double jump using the current velocity and a level nose."""
    me = frame.me
    if frame.kickoff or not me.grounded or me.pos[2] > 35 or me.demolished:
        return None
    bx, by, bz = frame.ball
    vx, vy, vz = frame.velocity
    best, gap = None, 136.
    for age in range(8, 20):
        t = age/15
        travel = t * (1 - .015*t)
        target = bx + vx*travel, by + vy*travel, bz + vz*travel - 325*t*t
        if abs(target[0]) > 3850 or abs(target[1]) > 4850 or target[2] < 275:
            continue
        # The first jump is held for 3 decisions. The level second press
        # adds only vertical velocity, leaving throttle and momentum in XY.
        height = 17 + (566 - 325*t)*t - 29 + 292*(t - 4/15)
        nose = 100 + 35*t*t
        error = hypot(target[0]-me.pos[0]-t*me.vel[0]-nose*cos(me.yaw),
                      target[1]-me.pos[1]-t*me.vel[1]-nose*sin(me.yaw),
                      target[2]-height-40)
        if error < gap:
            best, gap = Flight(t, target, 0, 0), error
    return best


def _start(sim, size, slot, seed, *, height=0):
    """Vary where a lofted ball will cross the approach lanes, including falling balls."""
    rng = Random(seed)
    u = rng.uniform
    sim.fresh_cars()
    sim._begin(False)
    d = 1 - 2 * (slot % 2)
    if height:
        # Place the approach near a reachable climb, with a range of speeds,
        # heading errors and time to adjust. The pilot must plan from scratch.
        lo, hi = {800: (17, 20), 1000: (20, 24), 1300: (25, 28), 1600: (29, 31)}[height]
        ticks = rng.randint(lo, hi)
        pitch = 4 if height >= 1300 or rng.random() < .65 else 3
        if pitch == 3:
            ticks += 3
        _, run, rise, _, _ = next(row for row in _climbs(ticks) if row[0] == pitch)
        coast, lead, flight = False, rng.randint(5, 15), ticks / 15
    else:
        coast = rng.random() < .46
        lead = rng.randint(5, 24)
        flight = u(.56, 1.15)
    total = lead / 15 + flight
    x, y = u(-2050, 2050), d*u(-900, 1050)
    z = u(180, 1360)
    vx, vy = u(-470, 470), u(-690, 430)*d
    age = total * (1 - .015 * total)
    if height:
        target = max(height + u(25, 90), rise + u(25, 125))
    else:
        target = u(320, 505) if coast else u(345, 690)
    vz = (target - z + 325*total**2)/age
    if height and rng.random() < .35:
        # A fresh bounce can still be rising at the interception. Start the
        # drop in the lead-in so the pilot only sees the actual rebound.
        drop = (lead - 2.25) / 15
        climb = total - drop
        impact = (target - 93 + 325*climb**2) / (.6 * climb * (1 - .015*climb))
        z = 93 + drop * (impact - 325*drop)
        vz = -impact + 650*drop
    ball = rs.BallState(pos=rs.Vec(x-vx*age, y-vy*age, z),
                        vel=rs.Vec(vx, vy, vz), ang_vel=rs.Vec(*(u(-2.8, 2.8) for _ in range(3))))
    sim._arena.ball.set_state(ball)
    if height:
        speed = u(360, min(1150, (3650 - run - 160) / total))
        extra = run + u(50, 250)
    else:
        speed = u(880, 1560) if coast else u(510, 1280)
        extra = 35*flight**2 + u(30, 180) if coast else 500*flight**2 + u(40, 250)
    gap = min(3650, speed*total + extra)
    yaw = atan2(d, u(-.5, .5))
    if height:
        fuel = u(34*flight, 100)
    else:
        fuel = u(18, 35) if flight < .83 and rng.random() < .65 else u(36, 96)
        if coast:
            fuel = rng.choice((0., u(1, 15)))
    sim._cars[slot].set_state(_car(x-gap*cos(yaw), y-gap*sin(yaw), 17, yaw+u(-.12, .12), speed, fuel))
    allies = [i for i in range(slot%2, 2*size, 2) if i != slot]
    rivals = list(range(1-slot%2, 2*size, 2))
    rng.shuffle(allies)
    rng.shuffle(rivals)

    def place(i, cx, cy):
        angle = atan2(y-cy, x-cx) + u(-.3, .3)
        if height:
            # Include rotating support and recovering opponents. With all
            # six cars already pointed at the ball, few long climbs are safe.
            angle += rng.choice((-1, 0, 1)) * u(.25, 2.6)
        sim._cars[i].set_state(_car(cx, cy, 17, angle, u(340, 1170), u(20, 95)))

    side = 1 if x < 0 else -1
    place(rivals[0], x+side*u(180, 1380), y+d*min(3530, total*u(1570, 2150)+200))
    if size > 1:
        place(allies[0], side*u(2150, 2960), y-d*u(1640, 3130))
        place(rivals[1], -side*u(2270, 2940), y+d*u(1750, 3170))
    if size > 2:
        place(allies[1], u(-620, 620), -d*u(4140, 4620))
        place(rivals[2], u(-620, 620), d*u(4140, 4620))
    sim._observe()
    return lead, speed, u(12., 300.), (rng.randrange(5), rng.randrange(5))


def _trial(sim, size, slot, seed, *, ground=False, height=0):
    """Simulate to contact and follow the outcome, allowing every car to respond."""
    lead, speed, clock, scores = _start(sim, size, slot, seed, height=height)
    cars = [f.me for f in sim._frames]
    if any(dist(car.pos, other.pos) < 300 for i, car in enumerate(cars) for other in cars[:i]):
        return None
    side = slot % 2
    mates = ScriptedTeam("control" if seed % 2 else "defensive")
    rivals = ScriptedTeam("aggressive" if seed % 3 else "control")
    sequence, contact, flight = [], None, None
    launched = False
    for tick in range(lead + 41):
        frames = [sim.neural_frame(i, clock - tick/15) for i in range(2*size)]
        frame = frames[slot]
        me = frame.me
        controls = [None] * len(frames)
        controls[side::2] = mates(frames[side::2], tick == 0)
        controls[1-side::2] = rivals(frames[1-side::2], tick == 0)
        if tick < lead:
            # Track a predicted lane from the current observation. Both
            # approaches share this history before committing to the race.
            t = min(2.5, dist(me.pos, frame.ball) / (speed + 400))
            angle = atan2(frame.ball[1]+t*frame.velocity[1]-me.pos[1],
                          frame.ball[0]+t*frame.velocity[0]-me.pos[0])
            turn = remainder(angle-me.yaw, tau) - .11*me.angular[2]
            cmd = Controls(throttle=float(hypot(*me.vel) < speed),
                           steer=float((turn > .055) - (turn < -.055)))
        elif ground:
            cmd = drive(frame)
        elif contact is None:
            if not flight:
                coast = me.boost < 16
                flight = momentum(frame) if coast else plan(frame, min_height=height)
                race = read(frame)
                if not flight or not race or not race.safe(flight.eta):
                    return None
            cmd = flight.action(frame, tick-lead)
            if coast:
                cmd = replace(cmd, boost=False)
        else:
            cmd = controls[slot]
        controls[slot] = cmd
        goal = sim.step_neural(*controls)
        after = sim.frame(slot)
        if after.me.demolished or sim._cars[slot].get_state().car_contact_cooldown_timer > 0:
            return None
        hits = [i for i, car in enumerate(sim._frames) if car.touched]
        if ground:
            if hits or goal:
                if tick >= lead and len(hits) == 1 and hits[0] % 2 != side:
                    return tick
                return None
            continue
        if any(i != slot for i in hits) or after.scores[1-side] or threat(after, -me.direction) > .08:
            return None
        if contact is not None:
            if goal or tick-contact >= 8:
                if goal or (after.ball[1]-origin)*me.direction > 305:
                    return contact, sequence, scores
                return None
            continue
        sequence.append((frame, cmd))
        launched |= me.grounded and me.pos[2] < 35 and cmd.jump and not after.me.grounded
        if hits:
            if height and (min(frame.ball[2], after.ball[2]) < height or
                           not any(not f.me.grounded and f.me.boost > 0 and c.boost
                                   for f, c in sequence)):
                return None
            if (not launched or after.me.grounded or after.me.pos[2] <= 250
                    or (not coast and not any(cmd.boost for _, cmd in sequence))
                    or (after.velocity[1]-frame.velocity[1])*me.direction <= 300
                    or after.velocity[1]*me.direction <= 600):
                return None
            contact, origin = tick, after.ball[1]
        if goal:
            return None
    return None


def verified_race(sim, size, slot, seed):
    high = _trial(sim, size, slot, seed)
    if not high:
        return None
    contact, steps, scores = high
    lost = _trial(sim, size, slot, seed, ground=True)
    if lost is None or not 2 <= lost-contact <= 17:
        return None
    return steps, scores


def _verify(sim, size, slot, seed):
    race = verified_race(sim, size, slot, seed)
    return encode_flight(*race) if race else None


def encode_flight(steps, scores, *, start=None):
    """Rebuild the driver's own history and supervise only the chosen suffix."""
    history, previous = History(), None
    rows, targets = [], []
    for frame, cmd in steps:
        rows.append(history.observe(replace(frame, scores=scores), previous))
        previous = cmd
        action = labels({name: getattr(cmd, name) for name in CHANNELS})
        if frame.me.grounded and not cmd.jump:
            action[2:5] = [-1]*3
        elif not frame.me.grounded:
            action[1] = action[7] = -1
        if frame.me.boost <= 0:
            action[6] = -1
        targets.append(action)
    if start is None:
        launch = next(i for i, (f, c) in enumerate(steps) if f.me.grounded and c.jump)
        start = launch - 2
    if start < 2 or len(steps) - start < 8:
        return None
    x = np.stack([np.concatenate((rows[i], rows[i-2])) for i in range(start, len(rows))])
    return x, np.asarray(targets[start:], np.int64)


class AirLessons:
    """Bounded, uncued demonstrations. Only the imitation loss sees the steps."""
    def __init__(self):
        self.fields = {}
        self.paths = OrderedDict()

    def practice(self, rng, counts):
        size = rng.randrange(1, 4)
        slot = rng.randrange(size*2)
        seed = rng.getrandbits(60)
        if size not in self.fields:
            self.fields[size] = Simulation(seed, size, reference=True)
        counts["air_attempts"] += 1
        counts[f"air_{size}_attempts"] += 1
        race = verified_race(self.fields[size], size, slot, seed)
        if not race:
            return None
        steps, scores = race
        path = encode_flight(steps, scores)
        if path is not None and seed not in self.paths:
            self.paths[seed] = path
            if len(self.paths) > 128:
                self.paths.popitem(last=False)
            counts["air_verified"] += 1
            counts[f"air_{size}_verified"] += 1
            counts["air_frames"] += len(path[0])
            if path[0][2, 34] < .16:
                counts["air_momentum"] += 1
            launch = next(i for i, (f, c) in enumerate(steps) if f.me.grounded and c.jump)
            return self.fields[size], size, slot, seed, steps, launch

    def sample(self, n, rng):
        if n <= 0 or len(self.paths) < 8:
            return None
        x = np.zeros((n, INPUTS), np.float32)
        y = np.full((n, 8), -1, np.int64)
        order = rng.sample(range(n), n)
        paths = list(self.paths.values())
        rng.shuffle(paths)
        # Include the lead-in, takeoff, hold/release/second press and flight
        # in every four examples, even when the bank exceeds the batch size.
        rest = []
        for states, actions in paths:
            used = (2, rng.randrange(2), rng.randrange(3, 7), rng.randrange(7, len(states)))
            for i in used:
                slot = order.pop()
                x[slot], y[slot] = states[i], actions[i]
                if not order:
                    return x, y
            rest.extend((states, actions, i) for i in range(len(states)) if i not in used)
        rng.shuffle(rest)
        for slot, (states, actions, i) in zip(order, rest):
            x[slot], y[slot] = states[i], actions[i]
        return x, y
