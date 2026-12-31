"""Supplementary starts for matched advisory simulations, independent of replays."""
from math import atan2, cos, hypot, sin
from random import Random
from types import SimpleNamespace

import numpy as np
import torch

from league_branches import COPIES
from league_memory import SHAPE


SLOTS = 14  # Seven real 15 Hz decisions, each with a midpoint.


def _car(x, y, heading, speed, boost):
    c, s = cos(heading), sin(heading)
    return (x, y, 17., speed*c, speed*s, 0., 0., 0., 0.,
            c, s, 0., -s, c, 0., 0., 0., 1., boost)


def _aerial(rng, inputs):
    # Importing an airborne public pose loses suspension and jump history.
    # Let the physics engine build both from a grounded launch instead.
    double = rng.random() < .5
    inputs[:, 0] = 1.
    inputs[1:7, 5] = 1.
    inputs[2:10, 2] = rng.uniform(.90, 1.)
    inputs[11:, 2] = rng.uniform(-.95, -.75)
    inputs[4:, 6] = 1.
    if double:
        inputs[10, 5] = 1.  # Neutral stick, after a release.
    x, y = rng.uniform(-850., 850.), rng.uniform(-1850., -450.)
    heading = rng.uniform(.93, 2.21)
    speed = rng.uniform(830., 1230.)
    actor = _car(x, y, heading, speed, rng.uniform(52., 97.))
    # Vary both the flight time and the approach angle. Approximate the
    # reachable contact envelope, leaving steering and boost to the driver.
    t = rng.uniform(.97, 1.42)
    rise = (t-1./3.) if double else 0.
    along = speed*t+380.*t*t-105.*rise+rng.uniform(-110., 65.)
    across = rng.uniform(-220., 220.)
    height = 420.+550.*(t-1.)+267.*rise+rng.uniform(-60., 95.)
    forward, lateral = rng.uniform(-650., 230.), rng.uniform(-610., 610.)
    vz = 325.*t+rng.uniform(-275., 115.)
    c, s = cos(heading), sin(heading)
    dx, dy = along-t*forward, across-t*lateral
    ball = (x+c*dx-s*dy, y+s*dx+c*dy, height+325.*t*t-vz*t,
            c*forward-s*lateral, s*forward+c*lateral, vz)
    return actor, ball


def _approach(rng, inputs, ball, deadline):
    """Start a keeper cutting across, stepping up or rotating back to a shot."""
    x, y, _, vx, vy, _ = ball
    side = rng.choice((-1., 1.))
    returning = rng.random() < .45
    for _ in range(32):
        # Choose a meeting in front of the goal. Work back to a legal car
        # pose, leaving acceleration, steering and any lift to the driver.
        meet = rng.uniform(.94, deadline-.08)
        heading = atan2(rng.uniform(-1.3, -.15) if returning else rng.uniform(.05, 3.), side)
        speed = rng.uniform(430., 1530.) if returning else rng.uniform(0., 850.)
        distance = speed*meet+rng.uniform(170., 360.)
        cx, cy = x+vx*meet-distance*cos(heading), y+vy*meet-distance*sin(heading)
        if abs(cx) > 3100. or not -4880. <= cy <= -2050. or abs(cx)+abs(cy) > 7270.:
            continue
        # Avoid a collision before the 14 setup controls have finished.
        if hypot(x-cx, y-cy) < 1050.:
            continue
        inputs[:, 0] = rng.uniform(.15, .78)
        inputs[:6, 1] = rng.uniform(-.14, .14)
        return _car(cx, cy, heading, speed, 0. if rng.random() < .1 else rng.uniform(5., 100.))
    return None


def _defense(rng, inputs, *, varied=False):
    # In local coordinates the focal player defends negative Y. Place a
    # shot through the opening and the car a drive or jump away from its line.
    t = rng.uniform(1.32, 1.78)
    vx, vy = rng.uniform(-840., 840.), rng.uniform(-2600., -1500.)
    target = rng.uniform(-610., 610.)
    if rng.random() < .4:
        # A short hop into a bouncing low shot instead of every threat
        # requiring a double jump. First bounce occurs after the setup.
        bounce = t*rng.uniform(.6, .86)
        z = rng.uniform(130., 260.)
        vz = (93.-z)/bounce+325.*bounce
    else:
        vz = 325.*t+rng.uniform(-170., 20.)
        z = rng.uniform(145., 423.)+325.*t*t-vz*t
    ball = (target-vx*t, -5220.-vy*t, z, vx, vy, vz)
    if varied:
        actor = _approach(rng, inputs, ball, t)
        if actor is not None:
            return actor, ball
    side = rng.choice((-1., 1.))
    speed = rng.uniform(140., 505.)
    # Aim at an interception in front of the line. A car that coasts along
    # the same heading after setup should usually arrive too late.
    intercept = t+620./vy
    distance = speed*intercept+rng.uniform(210., 475.)
    heading = atan2(rng.uniform(.1, .4), side)
    actor = _car(target+vx*620./vy-distance*cos(heading),
                 max(-4900., -4600.-distance*sin(heading)), heading, speed, rng.uniform(18., 85.))
    inputs[:, 0] = rng.uniform(.15, .32)
    return actor, ball


def _pursuer(rng, ball):
    # A real attacker can follow a shot into the box. Start behind the ball
    # with room to react, then leave every command to the opposing policy.
    x, y = ball[0]+rng.uniform(-690., 690.), ball[1]+rng.uniform(680., 1220.)
    heading = atan2(-5120.-y, -x)+rng.uniform(-.32, .32)
    return _car(x, y, heading, rng.uniform(720., 1630.), rng.uniform(0., 87.))


def _other(rng, cars, ball):
    # No other player can spawn inside the setup or on the incoming ball.
    # They use their own controller throughout and may contest the play.
    for _ in range(256):
        x, y = rng.uniform(-3400., 3400.), rng.uniform(-4140., 4140.)
        if abs(x)+abs(y) >= 7300.:
            continue
        if any(hypot(x-c[0], y-c[1]) < 1750. for c in cars):
            continue
        if min(hypot(x-ball[0]-t*ball[3], y-ball[1]-t*ball[4]) for t in (0., .25, .5)) > 1450.:
            heading = atan2(ball[1]-y, ball[0]-x)+rng.uniform(-1.2, 1.2)
            return _car(x, y, heading, rng.uniform(50., 1050.), rng.uniform(3., 95.))
    raise RuntimeError("Could not find a clear car spawn")


class Probe:
    def __init__(self, mode, held_out, state, clock, warmup, actors, kinds):
        self.held_out = held_out
        self.warmup = warmup
        info = SimpleNamespace(mode=mode, actors=tuple(actors), kinds=tuple(kinds))
        self.prepared = ((state.repeat_interleave(COPIES, 0), clock.repeat_interleave(COPIES, 0)), info)

    def seats(self):
        (state, _), info = self.prepared
        seats = info.mode*2
        return state.new_zeros(len(state)*seats, *SHAPE), state.new_zeros(len(state), seats, 8)


def build(mode, seed, device, *, held_out, count=8):
    """Build varied matched starts without advancing any training RNG."""
    if (type(mode) is not int or mode not in (1, 2, 3) or type(held_out) is not bool or
            type(seed) is not int or seed < 0 or type(count) is not int or count < 1):
        raise ValueError("Invalid advisory scenario request")
    # Distinct deterministic streams even with matching replay seeds.
    rng = Random((seed << 4) | (mode << 1) | int(held_out))
    side = rng.randrange(2)
    first = rng.randrange(2)
    state = np.empty((count, 9+19*2*mode), np.float32)
    clock = np.empty((count, 3), np.float32)
    warmup = np.zeros((count, SLOTS, 8), np.float32)
    actors, kinds = [], []
    for i in range(count):
        aerial = (i+first) % 2 == 0
        team = (side+i//2) % 2
        focal = team*mode+rng.randrange(mode)
        actors.append(focal)
        kinds.append("aerial" if aerial else "defense")
        # Preserve the exact historical evaluation stream. Keep some familiar
        # training examples while expanding the distribution of approaches.
        varied = not held_out and not aerial and rng.random() < .8
        actor, ball = (_aerial(rng, warmup[i]) if aerial else
                       _defense(rng, warmup[i], varied=varied))
        cars = [actor]
        if varied and rng.random() < .7:
            rival = _pursuer(rng, ball)
            if hypot(rival[0]-actor[0], rival[1]-actor[1]) >= 1750.:
                cars.append(rival)
        pressure = len(cars) == 2
        while len(cars) < 2*mode:
            cars.append(_other(rng, cars, ball))
        cars[0], cars[focal] = cars[focal], cars[0]
        if pressure:
            index = 0 if focal == 1 else 1
            opponent = (1-team)*mode+rng.randrange(mode)
            cars[index], cars[opponent] = cars[opponent], cars[index]
        state[i, :6] = ball
        state[i, 6:9] = [rng.uniform(-2., 2.) for _ in range(3)]
        pose = state[i, 9:].reshape(-1, 19)
        pose[:] = cars
        if team:
            # Rotate every world-space vector, including spin and basis.
            state[i, :9].reshape(3, 3)[:, :2] *= -1
            pose[:, :18].reshape(-1, 6, 3)[:, :, :2] *= -1
        clock[i] = rng.uniform(12., 275.), rng.randrange(5), rng.randrange(5)
    return Probe(mode, held_out, torch.as_tensor(state, device=device),
                 torch.as_tensor(clock, device=device), torch.as_tensor(warmup, device=device),
                 actors, kinds)
