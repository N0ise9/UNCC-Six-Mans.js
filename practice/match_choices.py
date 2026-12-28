"""One decision space for scrimmages, recorded matches and sparring examples."""
from collections import Counter
from dataclasses import replace
from math import dist

import numpy as np

import match_attack
from match_anticipation import next_play
from match_execution import _PAD
from match_guard import incoming
from match_plans import plan
from match_policy import BASE_WIDTH, INDEX, N, goal_lane, read
from match_rotation import SIGNALS, Rotation
from match_routes import options, safe_detour


def _attacking_options(f, obs, decision):
    """Keep a viable second touch or outlet when the direct shot is covered."""
    me = f.me
    if (obs.role or obs.danger or f.kickoff or me.demolished or not me.grounded
            or me.pos[2] > 55 or f.ball[1]*me.direction < 2800 or obs.race <= .35
            or dist(me.pos, f.ball) >= 1900 or f.ball[2] >= 330 or obs.point[2] > 235):
        return
    # Each six-value lane includes quality, interception margin, follow-up,
    # direction and travel time. Positive margins mean room to play.
    shot, carry, _, outlet = decision.features[:24].reshape(4, 6)
    if (shot[5] and shot[1] > 0) or decision.features[28]*3. > 1.45:
        return

    def offer(key, base, quality):
        i = INDEX[key]
        if obs.bias[i] < -100 and decision.target(key) is not None:
            obs.bias[i] = base
            # The planner already scored the lane, but only applied a bias
            # to skills that were available before it evaluated the field.
            decision.bias[i] = .7*max(-1., min(1., quality))

    room = decision.features[26]
    if carry[1] > 0:
        score = carry[0]+.25*room
        offer("control", 1.8, score)
        offer("catch" if f.velocity[2] < -200 else "ground_dribble", 1.8, score)
        offer("bounce_dribble", .5, score)
    if outlet[1] > 0 and outlet[4] > -.15:
        offer("pass_play", .9, outlet[0]+.12*room)


def _continue_control(f, obs, decision, previous):
    """Keep a viable controlled touch in contention when the shot is covered."""
    if (previous not in ("catch", "control", "ground_dribble", "bounce_dribble")
            or obs.role or obs.danger or f.kickoff or not f.me.grounded or f.me.demolished
            or f.ball[1]*f.me.direction < -1000 or f.ball[2] > 245 or obs.race <= .35
            or dist(f.ball, f.me.pos) > 420 or dist(f.velocity, f.me.vel) > 650):
        return
    shot, carry = decision.features[:12].reshape(2, 6)
    if not shot[5] or shot[1] >= 0 or not carry[5] or carry[1] <= 0:
        return
    i = INDEX[previous]
    if obs.bias[i] > -100:
        # Human and sparring examples have no previous skill token. In
        # possession, fall back toward that read as coverage increases.
        # Keep the physical history, alternatives and normal continuity prior.
        confidence = min(1., -2.*shot[1], 5.*carry[1], (obs.race-.35)*3.)
        obs.state[BASE_WIDTH-N+i] *= 1.-confidence
        obs.bias[i] += .75*confidence


def choices(frame, *, context=None, previous=None, opening=None, last=None,
            assignment=None, layout=14):
    obs = read(frame, previous, opening, last, context=context, assignment=assignment)
    parts = [obs.state]
    if layout >= 10:
        parts.append(np.asarray(assignment.features, np.float32) if assignment else
                     np.zeros(SIGNALS, np.float32))
    play = next_play(frame) if layout >= 14 and not obs.danger else None
    decision = plan(frame, obs, assignment, play=play) if layout >= 9 else None
    interval = 5
    if layout >= 11:
        if match_attack.initiative(frame):
            interval = match_attack.prepare(frame, obs, decision)
        elif layout >= 14:
            # Triples retain their conservative approach. Evaluate the
            # projected contact here too, including a cross still in the air.
            match_attack.prepare(frame, obs, decision, triples=True)
        if layout >= 14:
            _attacking_options(frame, obs, decision)
            _continue_control(frame, obs, decision, previous)
        parts.append(decision.features)
    if layout >= 12:
        parts.append(options(frame, obs, decision, assignment))
    if len(parts) > 1:
        obs = replace(obs, state=np.concatenate(parts))
    if layout < 12 and assignment is not None and assignment.rank:
        for key in _PAD:
            pad = decision.target(key)
            if pad is None or not safe_detour(frame, pad, assignment):
                obs.bias[INDEX[key]] = -1e4
    if decision is not None:
        available = obs.bias > -100
        obs.bias[available] += decision.bias[available]
    if layout >= 14 and not obs.role and obs.danger and incoming(frame):
        # A single keeper owns the deadline. A general defense choice can
        # otherwise send even a perfectly placed keeper away from the ball.
        key = "low_boost_save" if frame.me.boost < 18 else "save"
        obs.bias.fill(-1e4)
        obs.bias[INDEX[key]] = 0.
    return obs, decision, interval


def recorded_choice(frame, context, key):
    """Reconstruct feasible choices from a human replay without guessing prior commands."""
    if frame.me.demolished or frame.kickoff or key not in INDEX:
        return None
    assignment = None
    if any(c.team == frame.me.team for c in frame.others):
        roles, _ = Rotation().observe(frame, goal_lane(frame, 1-frame.me.team), Counter())
        assignment = roles.get(frame.me.id)
    obs, _, _ = choices(frame, context=context, assignment=assignment)
    if obs.bias[INDEX[key]] > -100 and np.count_nonzero(obs.bias > -100) > 1:
        return obs
