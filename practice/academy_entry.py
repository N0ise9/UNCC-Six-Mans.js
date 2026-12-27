"""Refine wall and aerial practice examples against the predicted exit of the ball."""
from dataclasses import replace
from math import atan2, degrees, dist, remainder, tau

import numpy as np

from academy_finishing import _error, _inputs, _reset
from arena import Controls
import neural_entries
from neural_examples import PROPOSALS
from simulation import _observe


def approach(skill, initial, variant):
    # Launching immediately can lock in a sideways velocity that no amount
    # of air steering can undo. Try a short, controlled run-up on retries.
    lineup = (0, 3, 2)[variant % 3] if (skill == "aerial" and initial.me.grounded
                                       and initial.ball[2] >= 260) else 0

    def pilot(tick, frame):
        if lineup:
            if tick < lineup:
                car = frame.me
                eta = 1.35 - frame.time
                dx = frame.ball[0] - car.pos[0] + eta*frame.velocity[0]
                dy = frame.ball[1] - car.pos[1] + eta*frame.velocity[1]
                angle = remainder(atan2(dy, dx) - car.yaw, tau)
                turn = max(-1., min(1., angle*6. - .42*car.angular[2]))
                # Closing quickly on a high ball leaves too little room
                # to rise. On a retry, brake before taking off instead of
                # overshooting the ball while the nose is still coming up.
                short = initial.ball[1] - initial.me.pos[1] < 1250.
                return Controls(-1. if short and variant % 3 == 1 else .4, turn)
            tick -= lineup
            frame = replace(frame, time=tick/15)
        elif variant:
            shift = (-1, 1, -2)[(variant-1) % 3]
            if skill == "aerial":
                tick = max(0, tick + shift)
                frame = replace(frame, time=tick/15)
            else:
                frame = replace(frame, ball=tuple(x + v*shift/15
                                                  for x, v in zip(frame.ball, frame.velocity)))
        if initial.ball[2] < 260:
            return neural_entries.pilot(skill, frame, tick)
        return PROPOSALS[skill](frame)

    path = refine(initial, skill, pilot)
    return lambda tick, frame: path[tick] if path and tick < len(path) else pilot(tick, frame)


def _launch(frame):
    arena, car = _reset(frame)
    if not frame.me.grounded:
        state = car.get_state()
        state.has_jumped = state.has_double_jumped = True
        state.is_on_ground = False
        state.wheels_with_contact = (False,)*4
        car.set_state(state)
    return arena, car


def _preview(frame, skill, pilot, path=None):
    arena, car = _launch(frame)
    d = frame.me.direction
    line = []
    closest, near = float("inf"), 0
    for tick in range(40):
        state = car.get_state()
        ball = arena.ball.get_state()
        if path is None:
            current = replace(frame, time=tick/15, me=_observe(car, state),
                              ball=ball.pos.as_tuple(), velocity=ball.vel.as_tuple(),
                              flip_available=state.has_flip_or_jump())
            cmd = pilot(tick, current)
        elif tick < len(path):
            cmd = path[tick]
        else:
            cmd = Controls(throttle=1., boost=True)
        line.append(cmd)
        car.set_controls(_inputs(cmd))
        arena.step(8)
        end, ball = car.get_state(), arena.ball.get_state()
        gap = dist(end.pos.as_tuple(), ball.pos.as_tuple())
        if gap < closest:
            closest, near = gap, tick
        if end.ball_hit_info.is_valid:
            if skill == "aerial":
                valid = not end.is_on_ground and end.pos.z > 220 and ball.pos.z > 320 and d*ball.vel.y > 300
            else:
                valid = abs(end.pos.x) > 3700 and end.pos.z > 240 and ball.pos.z > 230 and d*ball.vel.y > 650
            return line, tick, degrees(_error(ball, d)) if valid else None
        # The ball initially rolls away on a floor-to-wall approach.
        if closest < 400 and tick > near + 3:
            break
    return line, near, None


def refine(frame, skill, pilot):
    """A hit can still send the ball wide. Try an earlier turn and a finer one.

    Only propose inputs. Other players, contact attribution and the actual
    post-touch path still have to pass the independent full-field simulation.
    """
    if skill == "wall":
        from academy_wall_entry import ramp_pose, refine_wall
        frame = ramp_pose(frame)
    path, hit, error = _preview(frame, skill, pilot)
    choice = adjust(frame, skill, path, hit, error)
    if choice:
        path, hit, error = _preview(frame, skill, None, choice)
    best = abs(error) if error is not None else float("inf")
    if best < 1.35:
        return path
    # Aiming pulses alone cannot repair a missed crossing. Reuse the
    # trajectory search with this instructor attempt as the only input.
    if skill == "wall":
        return refine_wall(frame, [(path, hit, error)], choice, best)
    if skill == "aerial" and frame.me.grounded and frame.ball[2] >= 260.:
        from academy_entry_aim import _retime
        launch = next((t for t, cmd in enumerate(path) if cmd.jump), None)
        if launch is not None:
            return _retime(frame, {launch: path}, choice, best)
    return choice


def adjust(frame, skill, path, hit, error):
    """Correct a candidate path with physics, independent of its source."""
    best, choice = abs(error) if error is not None else float("inf"), None
    if best < 1.:
        return None
    # A short flight or a glancing wall impact can need more than one
    # frame of steering authority. First correct one impulse. For a miss,
    # turn for several ticks, then trim pitch or heading around that line.
    for sweep in range(3):
        if sweep == 2 and choice is None:
            break
        if choice:
            path, hit, error = _preview(frame, skill, None, choice)
        for axis, start, stop in _pulses(frame, skill, path, hit, sweep):
            first = getattr(path[start], axis)
            points = [(first, error)] if error is not None and stop == start+1 else []
            for value in (-1., 1., -.5, .5, 0.):
                if abs(first-value) < 1.e-6 and stop == start+1:
                    continue
                # A sign change can bracket the ideal exit. Verify every
                # proposal because a different impact face breaks continuity.
                for _ in range(5):
                    candidate = path.copy()
                    analog = float(np.float32(1.+value))-1.
                    for i in range(start, stop):
                        candidate[i] = replace(path[i], **{axis: analog})
                    line, _, miss = _preview(frame, skill, None, candidate)
                    if miss is None:
                        break
                    if abs(miss) < best:
                        best, choice = abs(miss), line
                        if best < 1.:
                            return choice
                    opposite = [(x, y) for x, y in points if y*miss < 0.]
                    points.append((value, miss))
                    if not opposite:
                        break
                    x, y = min(opposite, key=lambda pair: abs(value-pair[0]))
                    value += (x-value)*min(.85, max(.15, miss/(miss-y)))
    return choice


def _pulses(frame, skill, path, hit, sweep):
    if sweep == 1:
        if skill == "wall":
            for t in (0, 2, 4, 6):
                if t+3 < hit and not any(cmd.jump for cmd in path[t:t+3]):
                    yield "steer", t, t+3
        else:
            # Do not turn a neutral second jump into a directional dodge.
            for t in (0, 1, 5, 7):
                if t+3 >= hit or any(i and path[i].jump and not path[i-1].jump for i in range(t, t+3)):
                    continue
                yield "yaw", t, t+3
                yield "pitch", t, t+3
        return
    tried = set()
    for lead in (10, 15, 6, 12, 8, 18, 4, 13, 9):
        i = max(0, hit-lead)
        if i and path[i].jump and not path[i-1].jump:
            i -= 1
        if i in tried or (skill == "wall" and path[i].jump):
            continue
        tried.add(i)
        axis = "steer" if skill == "wall" or (not i and frame.me.grounded) else "yaw"
        yield axis, i, i+1
        if sweep == 2 and axis == "yaw":
            yield "pitch", i, i+1
