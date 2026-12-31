"""Training-only, fully reactive multiplayer starts for the large driver."""
from math import atan2, cos, expm1, hypot, pi, sin
from random import Random
from types import SimpleNamespace

import numpy as np
import torch

from league_branches import COPIES, GROUPS
from league_planning_starts import _car, _other, _pursuer
from league_skill_schedule import SKILLS


def _travel(t):
    return -expm1(-.03*t)/.03


def _defense(rng):
    # Work backwards from an unopposed goal through the mouth. A separate
    # attacker follows for a second touch if the keeper spills the shot.
    fast = rng.random() < .5
    t = rng.uniform(.76, 1.08) if fast else rng.uniform(1.13, 1.85)
    vy = -rng.uniform(2460., 3670.) if fast else -rng.uniform(1520., 2540.)
    vx = rng.uniform(-1120., 1120.)
    x, y = rng.uniform(-560., 560.)-vx*_travel(t), -5220.-vy*_travel(t)
    if rng.random() < .47:
        bounce = t*rng.uniform(.42, .85)
        z = rng.uniform(120., 290.)
        vz = (93.-z)/bounce+325.*bounce
    else:
        z, vz = 93.15, 0.
    ball = (x, y, z, vx, vy, vz)

    # Pick a reachable meeting ahead of goal. The keeper begins away from
    # the shot line and must steer, accelerate or brake to make the block.
    meet = max(.44, t-max(.32, rng.uniform(520., 1050.)/-vy))
    ax, ay = x+vx*_travel(meet), y+vy*_travel(meet)
    angle = atan2(rng.uniform(-.58, .95), rng.choice((-1., 1.)))
    speed = rng.uniform(280., 1080.)
    distance = speed*meet+rng.uniform(140., 385.)*meet*meet
    cx, cy = ax-distance*cos(angle), ay-distance*sin(angle)
    lateral = abs((cx-x)*vy-(cy-y)*vx)/hypot(vx, vy)
    if lateral < 260. or cy > min(y-350., -2300.):
        return None
    # A rotating keeper still has to turn into the block. Shorter throws
    # can also start from awkward angles, but leave room for a steering arc.
    turn = rng.uniform(.66, min(1.32, t+.24)) if rng.random() < .56 else rng.uniform(0., .56)
    keeper = _car(cx, cy, angle+rng.choice((-turn, turn)), speed, rng.uniform(3., 86.))
    # Being clear at spawn is insufficient if the defender can coast
    # through the shot without any inputs. Reject near-passive blocks.
    for i in range(1, int(18*t)+2):
        dt = i/15.
        coast = min(dt, speed/525.)
        run = coast*(1.-262.5*coast/speed)
        slide = _travel(dt)-(110.*dt*dt/hypot(vx, vy) if z < 95. else 0.)
        if hypot(cx+keeper[3]*run-x-vx*slide, cy+keeper[4]*run-y-vy*slide) < 245.:
            return None
    return keeper, _pursuer(rng, ball), ball


def _attack(rng):
    # The learner has to initiate the shot. Vary its alignment, the
    # incoming ball and the defender's approach to the near or far post.
    x, y = rng.uniform(-1870., 1870.), rng.uniform(1350., 3320.)
    ball = (x, y, 93.15, rng.uniform(-475., 475.), rng.uniform(-430., 290.), 0.)
    angle = atan2(5120.-y, rng.uniform(-640., 640.)-x)+rng.uniform(-.57, .57)
    gap = rng.uniform(730., 1730.)
    actor = _car(x-gap*cos(angle), y-gap*sin(angle), angle+rng.uniform(-.55, .55),
                 rng.uniform(250., 1270.), rng.uniform(8., 82.))
    dx, dy = rng.uniform(-1510., 1510.), rng.uniform(3950., 4850.)
    keeper = _car(dx, dy, atan2(y-dy, x-dx)+rng.uniform(-1.25, 1.25),
                  rng.uniform(30., 890.), rng.uniform(7., 92.))
    return actor, keeper, ball


def _approach(rng, kind):
    x, y = rng.uniform(-1720., 1720.), rng.uniform(-1950., 240.)
    angle = pi/2+rng.uniform(-.96, .96)
    c, s = cos(angle), sin(angle)
    if kind == "aerial":
        # Solve for a point above jump height that can be met with a
        # boosted launch. All takeoff commands come from the policy.
        t = rng.uniform(.89, 1.36)
        speed, fuel = rng.uniform(590., 1190.), rng.uniform(53., 100.)
        reach = speed*t+rng.uniform(175., 355.)*t*t
        height = rng.uniform(320., 475.)+440.*(t-.89)
        vx, vy = rng.uniform(-375., 375.), rng.uniform(-375., 375.)
        vz = rng.uniform(-340., -35.) if rng.random() < .5 else rng.uniform(180., 480.)
        ball = (x+c*reach-vx*_travel(t), y+s*reach-vy*_travel(t),
                height+325.*t*t-vz*t, vx, vy, vz)
        angle += rng.uniform(-.23, .23)
    else:
        if kind == "boost":
            speed, fuel = rng.uniform(480., 1120.), rng.uniform(6., 31.)
            gap, turn = rng.uniform(1630., 2800.), rng.uniform(0., .38)
        elif kind == "powerslide":
            speed, fuel = rng.uniform(1020., 1670.), rng.uniform(5., 65.)
            gap, turn = rng.uniform(810., 1620.), rng.uniform(1.68, 2.52)
        else:  # Overshot the ball, still moving away at speed.
            speed, fuel = rng.uniform(670., 1760.), rng.uniform(0., 78.)
            gap, turn = rng.uniform(530., 1380.), rng.uniform(2.48, pi)
        if kind == "boost":
            bearing = angle+turn*rng.choice((-1., 1.))
        else:
            # Overshoot on the return run or a lateral rotation. A proper
            # turn can then clear upfield without first circling the ball.
            across = rng.uniform(1.15, 1.93) if rng.random() < .23 else rng.uniform(0., 1.15)
            bearing = pi/2+across*rng.choice((-1., 1.))
            angle = bearing+turn*rng.choice((-1., 1.))
        ball = (x+gap*cos(bearing), y+gap*sin(bearing), 93.15,
                rng.uniform(-260., 260.), rng.uniform(-235., 235.), 0.)
    actor = _car(x, y, angle, speed, fuel)
    # A comparable race on limited fuel, more time when turning or
    # launching. This opponent is free to challenge or retreat immediately.
    if kind == "boost":
        gap, approach = gap*rng.uniform(.89, 1.22), bearing
        closing = speed*rng.uniform(.83, 1.15)
    elif kind in ("recovery", "powerslide") and rng.random() < .72:
        # Some defenders are still coming across from a wide position.
        # The player has time to turn, but can be challenged on exit.
        gap = rng.uniform(2790., 4280.)
        approach = pi/2+rng.choice((-1., 1.))*rng.uniform(.38, 1.13)
        closing = rng.uniform(90., 450.)
    else:
        gap, approach, closing = rng.uniform(1830., 3170.), pi/2, rng.uniform(240., 970.)
    approach += rng.uniform(-.63, .63)
    rival = _car(ball[0]+gap*cos(approach), ball[1]+gap*sin(approach),
                 approach+pi+rng.uniform(-.31, .31), closing, rng.uniform(9., 84.))
    return actor, rival, ball


def _start(rng, kind):
    for _ in range(128):
        if kind == "defense":
            scene = _defense(rng)
        elif kind == "attack":
            scene = _attack(rng)
        else:
            scene = _approach(rng, kind)
        if scene is None:
            continue
        actor, rival, ball = scene
        if abs(ball[0]) > 3650. or abs(ball[1]) > 4500. or not 93. <= ball[2] <= 1850.:
            continue
        if hypot(actor[0]-rival[0], actor[1]-rival[1]) < 900.:
            continue
        if all(abs(x) < 3800. and abs(y) < 4900. and abs(x)+abs(y) < 7350. and
               hypot(x-ball[0], y-ball[1]) > 475. for x, y, *_ in (actor, rival)):
            return scene
    raise RuntimeError("Could not place a clear training approach")


def build(mode, seed, device, kinds):
    """Return four matched unforced continuations per requested training kind."""
    if (type(mode) is not int or mode not in (1, 2, 3) or type(seed) is not int or seed < 0 or
            not isinstance(kinds, tuple) or not 1 <= len(kinds) <= GROUPS or
            any(k not in SKILLS for k in kinds)):
        raise ValueError("Invalid skill practice request")
    rng = Random((seed << 8) | (mode << 4) | 11)
    state = np.empty((len(kinds), 9+38*mode), np.float32)
    clock = np.empty((len(kinds), 3), np.float32)
    actors, sides = [], {}
    first = rng.randrange(2)
    for i, kind in enumerate(kinds):
        team = sides.get(kind, (first+len(sides)) % 2)
        sides[kind] = 1-team
        actor, rival, ball = _start(rng, kind)
        focal = team*mode+rng.randrange(mode)
        opponent = (1-team)*mode+rng.randrange(mode)
        actors.append(focal)
        cars = [actor, rival]
        state[i, :6] = ball
        state[i, 6:9] = [rng.uniform(-1.5, 1.5) for _ in range(3)]
        pose = state[i, 9:].reshape(-1, 19)
        pose[focal], pose[opponent] = actor, rival
        for seat in range(2*mode):
            if seat not in (focal, opponent):
                car = _other(rng, cars, ball)
                cars.append(car)
                pose[seat] = car
        if team:
            state[i, :9].reshape(3, 3)[:, :2] *= -1
            pose[:, :18].reshape(-1, 6, 3)[:, :, :2] *= -1
        clock[i] = rng.uniform(12., 288.), rng.randrange(5), rng.randrange(5)
    initial = tuple(torch.as_tensor(v, device=device).repeat_interleave(COPIES, 0) for v in (state, clock))
    return initial, SimpleNamespace(mode=mode, actors=tuple(actors), kinds=kinds, held_out=False)
