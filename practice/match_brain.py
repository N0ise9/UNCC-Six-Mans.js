"""One anonymous, disposable decision trace. No weights or labels leave the trainer."""
from math import cos, hypot, isfinite, sin
from time import time, time_ns

import numpy as np

from arena import Controls
from match_forecast import forecast
from match_freedom import (Direct, PRESSES, TOGGLES, _controls, _opening_action,
                           _parameters, layers_for)
from policy import save_snapshot


def _activity(row):
    return np.rint(np.clip(row, -1., 1.)*100).astype(np.int16).tolist()


def _axes(command):
    return [round(float(v), 4) for v in (command.throttle, command.steer, command.pitch,
                                        command.yaw, command.roll)]


def _attitude(axes):
    """World-space forward and roof vectors, including vertical and inverted cars."""
    fx, fy, fz, ux, uy, uz = map(float, axes)
    if (abs(fx*fx+fy*fy+fz*fz-1.) < .005 and abs(ux*ux+uy*uy+uz*uz-1.) < .005
            and abs(fx*ux+fy*uy+fz*uz) < .005):
        return [round(x, 5) for x in (fx, fy, fz, ux, uy, uz)]


def _orientation(c):
    if c.demolished or not all(map(isfinite, (c.pitch, c.yaw, c.roll))):
        return None
    cp, sp = cos(c.pitch), sin(c.pitch)
    cy, sy = cos(c.yaw), sin(c.yaw)
    cr, sr = cos(c.roll), sin(c.roll)
    return _attitude((cp*cy, cp*sy, sp, -cr*sp*cy-sr*sy, -cr*sp*sy+sr*cy, cp*cr))


def decision(weights, x, frame, command, tick, reward=None, *, expected=None, move=None):
    """Re-run the exact inference without exploration. Never take a new random draw."""
    direct = isinstance(weights, Direct)
    network = None
    if direct and getattr(weights.design, "name", None) == "large":
        from league_brain_activity import capture, planning
        history = weights.motion_history
        if history is None:
            history = np.zeros(weights.design.history_shape, np.float32)
        activity = {}
        h1, h2, out = weights.design.trace(x, history, activity=activity)
        main, memory = capture(activity)
        network, = main
    else:
        h1, h2, out = layers_for(weights, x)
    if direct and weights.design is not None:
        # Keep the leading units for older dashboard clients as well.
        h1, h2 = h1[:96], h2[:96]
    if expected is not None and not np.allclose(out, expected, rtol=1e-5, atol=1e-5):
        raise ValueError("Policy changed before inspection")
    mean, _, logits = _parameters(out, np.tanh)
    chance = 1./(1.+np.exp(-((PRESSES if direct else TOGGLES)+logits)))
    if move is not None and move.taken:
        from match_moves import center as adjusted
        center, chance = adjusted(move)
    elif direct:
        center = Controls(*np.clip(mean, -1., 1.))
    else:
        # Assisted predicts a change to a command, including button toggles.
        # Show the resulting controller probabilities instead of toggle odds.
        action = np.concatenate((mean, np.zeros(3)))
        if x[13] and x[26] == 0.:
            action = _opening_action(action)
        center = _controls(x[-8:], action)
        chance = np.where(x[-3:], 1.-chance, chance)

    def car(c):
        return [int(c.team), *map(round, c.pos), round(c.yaw, 4), int(c.demolished)]

    path = forecast(frame).prediction
    # Sample every 200 ms and include early goals even before the first point.
    route = [list(map(round, p)) for _, p in path[5::6]]
    if len(path) % 6:
        route.append(list(map(round, path[-1][1])))
    roster = (frame.me, *frame.others)
    row = dict(tick=int(tick), clock=None if frame.remaining is None else round(frame.remaining, 2),
                score=list(map(int, frame.scores)), inputs=_activity(x), h1=_activity(h1), h2=_activity(h2),
                action=_axes(command)+[int(command.jump), int(command.boost), int(command.handbrake)],
                policy=_axes(center)+[round(float(v), 4) for v in chance], value=round(float(out[-1]), 4),
                reward=None if reward is None else round(float(reward), 5),
                ball=list(map(round, (*frame.ball, *frame.velocity))),
                cars=[car(c) for c in roster], path=route,
                attitude=[_orientation(c) for c in roster],
                hitboxes=[c.hitbox for c in roster],
                read=[round(frame.me.boost, 1), round(hypot(*frame.me.vel)),
                      round(float(x[21])*3, 3), round(float(x[21])*3+float(x[25])*4, 3),
                      int(x[27]), int(x[13]), round(float(x[26])*2)])
    if network is not None:
        row["network"] = network
        if memory is not None:
            row["memory"] = memory[0]
        plan = planning(activity)
        if plan is not None:
            row["planning"] = plan[0]
    return row


def snapshot(source, weights, generation, rival, side, mode, frames):
    data = dict(version=1, source=source, precision=getattr(weights, "precision", False),
                driver="autonomous" if isinstance(weights, Direct) else "assisted",
                updated=round(time()*1000), generation=int(generation), rival=rival,
                side=int(side), mode=int(mode), frames=list(frames))
    if isinstance(weights, Direct) and weights.design is not None:
        data.update(architecture=weights.design.name, hiddenWidth=weights.design.width)
    return data


def publish(home, weights, generation, game):
    """Use the completed window so all delayed rewards have been attributed."""
    observed = game.pop("observations", ())
    if not observed or home is None:
        return
    try:
        folder = home/"match"
        marker = (folder/"brain-training-watch").stat()
        if not 0 <= time_ns()-marker.st_mtime_ns < 12_000_000_000:
            return
        frames = []
        for tick, frame in observed:
            record, reward, _ = game["paths"][0][tick-game["firstTick"]]
            x, action, out = record
            command = Controls(*np.clip(action[:5], -1., 1.), *map(bool, action[5:]))
            frames.append(decision(weights, x, frame, command, tick, reward, expected=out,
                                   move=getattr(record, 'move', None)))
        packet = snapshot("training", weights, generation, game["rival"], game["side"],
                          game["mode"], frames)
        save_snapshot(folder/"brain-training.json", packet)
    except (OSError, ValueError, TypeError, IndexError, ArithmeticError):
        # A missing viewer, file lock or invalid sample cannot interrupt PPO.
        return
