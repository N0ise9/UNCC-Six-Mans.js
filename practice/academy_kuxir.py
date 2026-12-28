"""Aim a fast, single-touch wall pinch using the approach and the dodge together."""
from math import atan2, copysign, cos, degrees, remainder, sin, tau

import numpy as np
import RocketSim as rs

from academy_finishing import _error
from arena import Controls
from neural_specials import KUXIR_FINISH, KUXIR_LAUNCH, pace


def forecast(arena, car, frame, ball):
    """Measure speed on the way out and again at the far goal in the preview."""
    d = frame.me.direction
    initial = arena.blue_score if d == 1 else arena.orange_score
    angle = abs(degrees(_error(ball, d)))
    speed = pace(ball.vel.as_tuple())
    finish = 0.
    # Keep near misses for refinement. Only simulate the long flight if
    # the shot can reach the goal mouth with competitive speed.
    if angle < 4.5 and speed > KUXIR_LAUNCH - 8:
        car.set_controls(rs.CarControls())
        for _ in range(64):
            arena.step(8 if ball.pos.y*d < 4800 else 2)
            ball = arena.ball.get_state()
            if (arena.blue_score if d == 1 else arena.orange_score) > initial:
                finish = pace(ball.vel.as_tuple())
                break
            if ball.vel.y*d < 0 or (abs(ball.pos.x) > 2600 and abs(ball.pos.y) > 3900):
                break
    return angle, speed, finish


def _axis(x):
    return float(np.float32(1.+max(-1., min(1., x))))-1.


def contact(frame):
    # Estimate when the nose will reach the wall. A side flip can
    # accelerate the last part of the approach by a full decision.
    return round(15*(3903.-abs(frame.me.pos[0]))/max(1., abs(frame.me.vel[0])))


def proposals(frame, variant):
    """Instructor variations for both sides of an off-axis launch."""
    m = frame.me
    short = abs(remainder(atan2(m.vel[1], m.vel[0])-m.yaw, tau)) < .24
    eta = contact(frame)
    for i in range(1600):
        j = i + 1600*variant
        yield (2 if short != (i % 3 == 0) else 3, .78+.22*((j*.29311) % 1.),
               .08+.9*((j*.754877) % 1.), (j//3) % (eta+1),
               .96*((j*.424458) % 1.-.5), 1.55*((j*.618033) % 1.-.5),
               -(j % 4) if j % 4 != 3 else 0, 2.1*((j*.37125) % 1.)-1.37)


def transfer(frame, bank, order):
    """Adapt an observed strike to the incoming pass without using lesson seeds."""
    profiles = bank[order[:80], 8:]
    eta = contact(frame)
    for row in profiles:
        yield tuple(row)
    for j in range(1800):
        k, u, brake, delay, pitch, roll, lead, angle = profiles[j % len(profiles)]
        # Change the launch timing and contact edge independently.
        if j % 3:
            k = 2 if j % 2 else 3
            delay = (j//3) % (eta+1)
        if j % 5:
            lead = -(j % 4) if j % 4 != 3 else 0
        yield (k, max(.74, min(1., u+.32*((j*.29311) % 1.-.5))),
               max(.01, min(1., brake+1.4*((j*.754877) % 1.-.5))), delay,
               pitch+1.1*((j*.424458) % 1.-.5), roll+1.6*((j*.618033) % 1.-.5),
               lead, max(-1.55, min(1.55, angle+2.2*((j*.37125) % 1.-.5))))


def aim(frame, candidates, preview):
    m = frame.me
    heading = atan2(m.vel[1], m.vel[0])
    sign = copysign(1., remainder(heading-m.yaw, tau))
    wall = copysign(1., m.pos[0])*m.direction
    eta = contact(frame)
    best = (True, float("inf"))
    choice = selected = None
    promising = []

    def attempt(params, collect=False):
        nonlocal best, choice, selected
        k, u, reverse, delay, pitch, roll, lead, angle = params
        strike = eta+int(lead)
        if strike < 2 or strike >= 11:
            return False
        turn, brake = _axis(sign*u), _axis(-sign*reverse)
        pitch, roll = _axis(pitch), _axis(sign*roll)
        path = [Controls(yaw=turn if i < k else brake if i < k+2 else 0.,
                         pitch=pitch if i < 3 else 0., roll=roll if i < 3 else 0.,
                         boost=i >= delay) for i in range(strike)]
        path.append(Controls(jump=True, pitch=_axis(-cos(angle)), yaw=_axis(wall*sin(angle)),
                             boost=strike >= delay))
        path.extend([Controls()]*3)
        shot = preview(frame, "kuxir", heading, path)
        if not shot:
            return False
        error, launch, finish = shot
        valid = error <= 2. and launch >= KUXIR_LAUNCH and finish >= KUXIR_FINISH
        # A slower line with a smaller angle must not trap refinement.
        cost = (max(0., error-1.8) + .08*error + max(0., KUXIR_LAUNCH+.5-launch)*.35
                + max(0., KUXIR_FINISH+.5-finish)*.22)
        rank = not valid, cost
        if rank < best:
            best, choice, selected = rank, path, params
        if collect and launch > KUXIR_LAUNCH-12 and error < 6:
            promising.append((cost, params))
        return valid and error <= 1.85 and finish >= KUXIR_FINISH+.5

    for i, candidate in enumerate(candidates):
        if attempt(candidate, True):
            return choice
        if i in (85, 270, 690, 1350) and promising:
            # A tiny change in dodge direction or pitch often retains
            # the angle but avoids a speed-killing bounce.
            for _, line in sorted(promising)[:6]:
                for step in (.15, .06, .025, .01):
                    for axis in (7, 4, 5):
                        for delta in (step, -step):
                            trial = list(line)
                            trial[axis] += delta
                            if attempt(trial):
                                return choice
            promising.clear()
            if not best[0]:
                break
    if best[0] and selected is not None:
        # At high speed, even a small steering change can move the
        # collision by a physics tick. Refine all five continuous axes
        # around the strongest lines, keeping each actual improvement.
        for _, start in [(best[1], selected), *sorted(promising)[:5]]:
            line = start
            for step in (.25, .1, .05, .02, .01, .005, .002, .001):
                for axis in (7, 4, 5, 1, 2):
                    for delta in (step, -step):
                        trial = list(line)
                        trial[axis] += delta
                        prior = best
                        if attempt(trial) or not best[0]:
                            return choice
                        if best < prior:
                            line = trial
    return choice
