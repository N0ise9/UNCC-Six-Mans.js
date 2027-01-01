"""Reactive doubles and standard starts. Import poses, never a mechanic in progress."""
from math import atan2, cos, hypot, pi, sin
from random import Random

import numpy as np
import torch

from league_design_sim import starts
from league_planning_starts import _car


FIELDS = 64
TEST_SEED = 518745
KINDS = ("release", "receive", "challenge", "rotate", "cover", "handoff", "loft", "cross")


def _scene(rng, kind, *, developing=False):
    side = rng.choice((-1., 1.))
    draw = rng.uniform
    bx, by = draw(-1350., 1350.), draw(-1400., 1400.)
    ball = (bx, by, 93.15, draw(-290., 290.), draw(-400., 400.), 0.)

    def car(dx, dy, speed, *, heading=None, fuel=None, turn=.30):
        # Coordinates are ball-relative. Change both alignment and momentum.
        if heading is None:
            heading = atan2(-dy, -dx)
        return _car(bx+dx, by+dy, heading+draw(-turn, turn), speed,
                    draw(8., 93.) if fuel is None else fuel)

    if kind in ("loft", "cross"):
        # Work backwards from an airborne interception. The high arc stays
        # within the ceiling, with no automatic jump, boost or guide inputs.
        t = draw(1.22, 1.68)
        cross = kind == "cross"
        vx = side*draw(490., 920.) if cross else draw(-190., 190.)
        vy = draw(-380., 300.)
        vz = draw(200., 540.) if cross else draw(-160., 240.)
        height = draw(740., 855.) + (t-1.22)*430.
        ball = (bx, by, height+325.*t*t-vz*t, vx, vy, vz)
        speed = draw(670., 1110.)
        distance = speed*t+draw(145., 300.)*t*t
        heading = pi/2+draw(-.66, .66)
        actor = car(vx*t-distance*cos(heading), vy*t-distance*sin(heading), speed,
                    heading=heading, turn=.18, fuel=draw(56., 98.))
        partner = car(-side*draw(1000., 1850.), draw(-2690., -1510.), draw(300., 1040.))
    elif kind in ("release", "receive") and developing:
        # A moving runner can cut across a diagonal feed. Place both
        # approaches around a possible meeting point. The giver still has
        # to strike the ball and the runner must adjust to the real flight.
        bx, by = side*draw(1400., 2300.), draw(-1600., 700.)
        ball = (bx, by, 93.15, draw(-60., 60.), draw(-50., 100.), 0.)
        angle = pi/2+side*draw(.64, 1.14)
        distance, speed = draw(460., 720.), draw(780., 1220.)
        giver = car(-distance*cos(angle), -distance*sin(angle), speed, turn=.07)
        path = draw(1450., 2090.)
        heading = pi/2+side*draw(-.36, .48)
        pace = draw(260., 680.)
        run = pace*((distance-155.)/(speed+200.)+path/1700.)
        runner = car(path*cos(angle)-run*cos(heading), path*sin(angle)-run*sin(heading),
                     pace, heading=heading, turn=.14)
        actor, partner = (giver, runner) if kind == "release" else (runner, giver)
    elif kind in ("release", "receive"):
        bx, by = side*draw(1320., 2360.), draw(-1050., 1170.)
        ball = (bx, by, 93.15, draw(-180., 180.), draw(-90., 340.), 0.)
        angle = pi/2+side*draw(.55, 1.17)
        distance = draw(530., 1080.)
        giver = car(-distance*cos(angle), -distance*sin(angle), draw(620., 1330.), turn=.20)
        runner = car(-side*draw(1450., 2490.), draw(230., 990.), draw(210., 810.),
                     heading=pi/2-side*draw(.30, 1.3), turn=.35)
        actor, partner = (giver, runner) if kind == "release" else (runner, giver)
    elif kind == "challenge":
        partner = car(side*draw(120., 490.), -draw(490., 890.), draw(810., 1430.))
        # Let the second car see the commitment and brake or turn before
        # entering the 1100-unit cut zone. A continued charge can still fail.
        actor = car(-side*draw(320., 670.), -draw(1420., 1640.), draw(640., 1120.))
    elif kind == "rotate":
        ball = (bx, by, 93.15, draw(-290., 290.), -draw(450., 1210.), 0.)
        if developing:
            # Vary how far into the turn the car is. It still starts
            # beyond the ball and outside any valid support position.
            actor = car(side*draw(660., 1130.), draw(155., 410.), draw(260., 780.),
                        heading=-pi/2+side*draw(-.4, 1.2), fuel=draw(0., 34.))
        else:
            actor = car(side*draw(370., 1000.), draw(180., 770.), draw(280., 1120.),
                        heading=pi/2+side*draw(.4, 1.9), fuel=draw(0., 22.))
        partner = car(-side*draw(180., 620.), -draw(1110., 1850.), draw(750., 1370.))
    elif kind == "cover":
        by = draw(-1860., -330.)
        ball = (bx, by, 93.15, draw(-300., 300.), -draw(480., 1240.), 0.)
        partner = car(side*draw(410., 850.), -draw(350., 820.), draw(610., 1390.))
        actor = car(-side*draw(960., 1680.), -draw(1320., 2270.), draw(360., 1210.), turn=1.3)
    else:
        # A departing first player can still change course and cut back in.
        partner = car(side*draw(320., 680.), -draw(190., 670.), draw(740., 1320.),
                      heading=atan2(-1., side))
        actor = car(-side*draw(390., 980.), -draw(1210., 2130.), draw(660., 1350.))

    if developing and kind in ("release", "receive", "rotate"):
        challenger = car(draw(-950., 950.), draw(2250., 3200.), draw(340., 940.))
    else:
        challenger = car(draw(-1180., 1180.), draw(1140., 2470.), draw(430., 1220.))
    keeper = car(-bx+draw(-1030., 1030.), draw(3360., 4670.)-by, draw(20., 730.), turn=.85)
    return actor, partner, challenger, keeper, ball


def _clear(cars, ball):
    return (93. <= ball[2] <= 1830. and
            all(abs(x) < 3730. and abs(y) < 4860. and abs(x)+abs(y) < 7350.
                and hypot(x-ball[0], y-ball[1]) > 280.
                and all(hypot(x-other[0], y-other[1]) > 430. for other in cars[:i])
                for i, (x, y, *_) in enumerate(cars)))


def build(mode, seed, device, *, evaluation, frames=None):
    """Use independent streams. Fixed tests never import training replay states."""
    if mode not in (2, 3) or (evaluation and (seed != TEST_SEED or frames is not None)):
        raise ValueError("Invalid mixed-team starts")
    rng = Random((seed << 4) | (mode << 1) | int(evaluation))
    state = np.empty((FIELDS, 9+38*mode), np.float32)
    clock = np.empty((FIELDS, 3), np.float32)
    actors, high = [], []
    for i in range(FIELDS):
        kind = KINDS[i % len(KINDS)]
        high.append(kind in ("loft", "cross"))
        team = (i//len(KINDS)+i) % 2
        seat = rng.randrange(mode)
        actors.append(team*mode + seat)
        # In each set of four, keep one of each difficulty even when the
        # middle two starts are replaced by scenes from real training data.
        developing = i//len(KINDS) % 4 in (0, 1)
        for _ in range(100):
            actor, partner, rival, keeper, ball = _scene(rng, kind, developing=developing)
            attacking, defending = [actor, partner], [rival, keeper]
            if mode == 3:
                # A third player in a supporting lane, sometimes already
                # committed. The focal car is not always the last defender.
                for sign, group in ((1, attacking), (-1, defending)):
                    x = rng.choice((-1, 1))*rng.uniform(960., 3200.)
                    y = rng.uniform(-3580., 530.)*sign
                    heading = atan2(ball[1]-y, ball[0]-x)+rng.uniform(-.85, .85)
                    group.append(_car(x, y, heading, rng.uniform(210., 1270.), rng.uniform(0., 95.)))
            if _clear(attacking+defending, ball):
                break
        else:
            raise RuntimeError("No legal team start")
        state[i, :6] = ball
        state[i, 6:9] = [rng.uniform(-2., 2.) for _ in range(3)]
        pose = state[i, 9:].reshape(2, mode, 19)
        pose[team] = np.roll(attacking, seat, axis=0)
        pose[1-team] = defending
        if team:
            state[i, :9].reshape(3, 3)[:, :2] *= -1
            pose[..., :18].reshape(-1, 6, 3)[:, :, :2] *= -1
        clock[i] = rng.uniform(17., 284.), rng.randrange(5), rng.randrange(5)
    state, clock = torch.as_tensor(state, device=device), torch.as_tensor(clock, device=device)
    # Mix in real legal ground starts whenever the current training replay
    # fits. Preserve every high-ball setup and half of each ground family.
    if frames is not None and int(frames[0, 1]) == mode:
        imported = starts(frames, 24, seed, device)
        if imported is not None:
            slots = [j for j in range(FIELDS) if not high[j] and (j//8) % 4 in (1, 2)]
            which = torch.tensor(slots[:len(imported[0])], device=device)
            state[which], clock[which] = imported
    return (state, clock), tuple(actors), tuple(high)
