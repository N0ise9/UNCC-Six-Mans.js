"""Retarget a qualified wall approach to a rising or falling crossing."""
from dataclasses import replace
from math import atan2, cos, pi, remainder, sin, tau

import numpy as np
import RocketSim as rs

from academy_entry import _launch, _preview, adjust


def ramp_pose(frame):
    """Keep the measured heading when RocketSim rebuilds a flat launch."""
    car = frame.me
    if not car.grounded or car.pos[2] > 30. or car.pitch or car.roll:
        return frame
    # At shallow angles, matrix -> yaw -> matrix can shift the heading
    # by a float32 step. The resulting wheel impulse on the seam can
    # change the entire approach. Only accept a round-tripping heading.
    def reported(angle):
        return rs.Angle(yaw=angle).as_rot_mat().as_angle().yaw

    yaw = float(np.float32(car.yaw))
    drift = reported(yaw) - yaw
    if drift and reported(yaw - drift) == yaw:
        return replace(frame, me=replace(car, yaw=yaw - drift))
    return frame


def _arc(frame):
    # Ball-only prediction preserves the bounce and spin through the curved seam.
    arena, car = _launch(frame)
    arena.remove_car(car)
    line = []
    for _ in range(36):
        arena.step(8)
        line.append(arena.ball.get_state().pos.as_tuple())
    return line


def _position(car, side):
    x, _, z = car.pos
    if z < 24.:
        bend, across = 0., abs(x)
    elif z < 256.:
        bend = atan2(abs(x)-3840., 256.-z)
        across = 3840. + 239.*bend
    else:
        bend, across = pi/2, 3960.+z
    right = side*cos(car.yaw)*cos(car.pitch)*cos(bend) + sin(car.pitch)*sin(bend)
    heading = atan2(sin(car.yaw)*cos(car.pitch), right)
    rotation = car.angular[2]*cos(bend)-side*car.angular[0]*sin(bend)
    return across, heading, rotation


def _run(frame, path, target, jump, shift, boost):
    x, y, z = target
    side = 1 if x > 0 else -1

    def pilot(tick, current):
        cmd = path[min(tick, len(path)-1)]
        car = current.me
        across, heading, rate = _position(car, side)
        aim = atan2(y-shift-car.pos[1], 3960.+z-across)
        delta = side*remainder(aim-heading, tau)
        steer = float(np.float32(1.+max(-1., min(1., 5.*delta-.51*rate))))-1.
        burn = cmd.boost if boost is None else abs(delta) < boost
        return replace(cmd, steer=steer, jump=tick >= jump, boost=burn)

    return _preview(frame, "wall", pilot)


def refine_wall(frame, ranked, choice, best):
    """Open a bounded second search only if transferred paths miss the target."""
    if not ranked:
        return choice
    arc = _arc(frame)
    seen, candidates = set(), []
    floor = frame.me.pos[2] < 30.
    for eta in ((23, 26, 21, 28, 24, 30) if floor else (21, 18, 23, 16, 25)):
        target = arc[eta-1]
        if target[2] < 250:
            continue
        for shift in (55., 0., 115.):
            for jump in ((eta-4, eta-2, 40) if abs(target[0]) < 3955. else (40,)):
                for boost in (3.2, .5, .23, None):
                    path, hit, err = _run(frame, ranked[0][0], target, jump, shift, boost)
                    if err is None:
                        continue
                    if abs(err) < 1.35:
                        return path
                    if abs(err) < best:
                        best, choice = abs(err), path
                    sig = hit, round(err, 1)
                    if sig not in seen:
                        candidates.append((path, hit, err))
                        seen.add(sig)
    for path, hit, err in sorted(candidates, key=lambda r: abs(r[2]))[:5]:
        proposal = adjust(frame, "wall", path, hit, err)
        if proposal is not None:
            trial, _, error = _preview(frame, "wall", None, proposal)
            if error is not None and abs(error) < best:
                best, choice = abs(error), trial
                if best < 1.35:
                    break
    return choice
