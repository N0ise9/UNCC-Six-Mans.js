"""One decision space for scrimmages, recorded matches and sparring examples."""
from collections import Counter
from dataclasses import replace

import numpy as np

import match_attack
from match_execution import _PAD
from match_plans import plan
from match_policy import INDEX, goal_lane, read
from match_rotation import SIGNALS, Rotation
from match_routes import options, safe_detour


def choices(frame, *, context=None, previous=None, opening=None, last=None,
            assignment=None, layout=12):
    obs = read(frame, previous, opening, last, context=context, assignment=assignment)
    parts = [obs.state]
    if layout >= 10:
        parts.append(np.asarray(assignment.features, np.float32) if assignment else
                     np.zeros(SIGNALS, np.float32))
    decision = plan(frame, obs, assignment) if layout >= 9 else None
    interval = 5
    if layout >= 11:
        if match_attack.initiative(frame):
            interval = match_attack.prepare(frame, obs, decision)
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
