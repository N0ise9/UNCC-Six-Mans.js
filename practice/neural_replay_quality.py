"""Training-only replay outcomes. Later frames never enter policy observations."""
from functools import cache
from math import dist, hypot

import numpy as np

from neural_team_verify import TeamVerifier, _arrival, _decode, _respond


# Columns follow the nine velocity labels and five other-car labels.
SOURCE, IMITATE, PAIR = 14, 15, 16
TRAIN_COLUMNS = PAIR + 1
WASTED_BOOST, UNCHECKED, INCONCLUSIVE, CONFIRMED, CORRECTED = range(-1, 4)


def _threat(scene, direction):
    """A near-term shot down the goal mouth, excluding high clearances."""
    x, y, z = scene["ball"]
    vx, vy, vz = scene["ballVelocity"]
    if direction * vy < 600:
        return False
    t = max(0., 5120 - direction * y) / (direction * vy)
    return t < 1.25 and abs(x + t * vx) < 770 and z + t * (vz - 325 * t) < 500


def _burning_at_cap(scenes, tick, slot):
    """Ignore a sustained boost press at top speed on a straight, flat run."""
    a, b, c = (s["cars"][slot] for s in scenes[tick - 1:tick + 2])
    if b["boost"] - c["boost"] < 1 or a["boost"] - b["boost"] < 1:
        return False
    if any(car["p"][2] > 35 or abs(car["v"][2]) > 100 or abs(car["omega"][2]) > 1.2
           for car in (a, b, c)):
        return False
    if min(hypot(*car["v"]) for car in (a, b, c)) < 2250:
        return False
    return sum(x*y for x, y in zip(a["v"], c["v"])) > .992 * hypot(*a["v"]) * hypot(*c["v"])


def outcome(scenes, tick, slot):
    """Return imitation confidence and whether a successful outcome is protected.

    Look ahead a quarter to half a second. Only attribute a change to a car
    with uncontested proximity at release. A teammate's mistake, a 50/50 or
    a brief absence of a follow-up is insufficient evidence to discount it.
    """
    now = scenes[tick]
    me = now["cars"][slot]
    gap = dist(me["p"], now["ball"])
    if gap > 450:
        return 1., False
    if any(i != slot and dist(row["p"], now["ball"]) < max(450, gap + 200)
           for i, row in enumerate(now["cars"])):
        return 1., False
    d = 1 - 2 * (slot % 2)
    end = min(tick + 4, len(scenes) - 1)
    for later in scenes[tick + 1:end + 1]:
        if _threat(later, d) or later["ball"][1] * d > 5120:
            return 1., True
        if any(i != slot and i % 2 == slot % 2 and dist(c["p"], later["ball"]) < 245
               for i, c in enumerate(later["cars"])):
            return 1., True
    last = scenes[end]
    if gap < 245 and _threat(last, -d) and not _threat(now, -d):
        return 0., False
    gaps = [dist(car["p"], last["ball"]) for car in last["cars"]]
    opponent, ally = min(gaps[1 - slot % 2::2]), min(gaps[slot % 2::2])
    if opponent < 350 and ally > opponent + 200:
        return (.2 if gap < 245 and opponent < 240 else .5), False
    if opponent < 850 and ally > opponent + 350:
        return .75, False  # Likely loss of the race. A deliberate dump is possible.
    return 1., gaps[slot] < 245


def supervision(scenes, tick, slot, target):
    confidence, protected = outcome(scenes, tick, slot)
    if (target[6] == 1 and target[5] == 0 and target[7] == 0
            and _burning_at_cap(scenes, tick, slot)):
        target[6] = -1  # Keep the other measured controls and all forecasts.
        return confidence, WASTED_BOOST, protected
    return confidence, UNCHECKED, protected


@cache
def _verifier():
    # Lazy and process local. The stream worker and rotating sampler never
    # share mutable arenas with each other, assessment or live drivers.
    return TeamVerifier((1, 2, 3))


def _candidate(row, labels):
    state = _decode(row, replay=True)
    if state is None:
        return None
    cars, ball = state
    me = cars[0]
    if me.boost < 7 or hypot(me.vel.x, me.vel.y) < 150:
        return None
    # Both runs use the same follow-up strategy. Test the recorded driver
    # against one distinct, plausible approach using only the initial state.
    times = [_arrival(c, ball) for c in cars[::2]]
    role = sum(t < times[0] for t in times[1:])
    command = _respond(me, ball, 1, role, times[0])
    if command.throttle < .9:
        return None
    recorded = (int(labels[1]) - 1, bool(labels[6]))
    steer = int(command.steer > .33) - int(command.steer < -.33)
    proposal = (steer, bool(command.boost))
    if proposal == recorded:
        return None
    return state, recorded, proposal


def _winner(human, alternate):
    """Accept clear gains only. Prefer goals over a positional heuristic."""
    if human[0] != alternate[0]:
        return CONFIRMED if human[0] > alternate[0] else CORRECTED
    if human[0]:
        return INCONCLUSIVE
    if human[1] > alternate[1] + .18 and human[2] <= alternate[2]:
        return CONFIRMED
    if alternate[1] > human[1] + .18 and alternate[2] <= human[2]:
        return CORRECTED
    return INCONCLUSIVE


def _compare(state, recorded, proposal, second=15):
    # A 15 Hz control decision lasts 8 physics ticks. Replay states are
    # sampled 15 ticks apart. Require the same winner at both durations.
    verifier = _verifier()
    def run(ticks):
        return _winner(verifier._trial(state, recorded, ticks),
                       verifier._trial(state, proposal, ticks))
    first = run(8)
    return first if first != INCONCLUSIVE and run(second) == first else INCONCLUSIVE


def reconsider(history, seat, age, stats, size):
    """Revisit an approach before a costly simulated touch in this rollout.

    Only the auxiliary teacher label can change. Never replace a sampled
    action or its PPO probability, reward or return with a hypothetical one.
    """
    key = f"cycle_{size}_"
    stats[key + "setbacks"] += 1
    touch = len(history) - age
    if age < 1 or touch < 1:
        return  # The approach belongs to the previous rollout.
    # Work back at most a third of a second, stopping at any reset. The
    # stored action must have been held for both lengths we will compare.
    for i in range(touch - 1, max(-1, touch - 6), -1):
        row = history[i]
        if row[-2][seat] or row[0][seat, 3]:
            break
        action = row[1][seat]
        if (action[0] != 2 or action[5] or action[7] or
                not np.array_equal(action, history[i + 1][1][seat])):
            continue
        candidate = _candidate(row[0][seat], action)
        if candidate is None:
            continue
        state, played, proposal = candidate
        stats[key + "paired"] += 1
        if _compare(state, played, proposal, second=16) == CORRECTED:
            # The same alternative must beat the actual input at both
            # 8 and 16 physics ticks using identical opponent responses.
            correction = [-1] * 8
            if played[0] != proposal[0]:
                correction[1] = proposal[0] + 1
            if played[1] != proposal[1]:
                correction[6] = int(proposal[1])
            row[-1][seat] = correction
            stats[key + "corrected"] += 1
        return


def compare_training_rows(inputs, labels, future, protected, clips):
    """Check a bounded set of reconstructible starts in the replay compiler."""
    # Require all relevant controls to be observed. Never reconstruct
    # jumps, slides, wall play or missing aerial controls from trajectories.
    mask = ((labels[:, 0] == 2) & (labels[:, 1] >= 0) & (labels[:, 5] == 0)
            & (labels[:, 6] >= 0) & (labels[:, 7] == 0) & (inputs[:, 35] == 1)
            & ~np.asarray(protected, dtype=bool))
    choices = np.flatnonzero(mask)
    if not len(choices):
        return
    # Prioritize concerning decisions, then the nearest approaches. A full
    # streamed game (32 clips) costs at most four comparisons, a large cache
    # at most 128. Order is deterministic when resuming a partial game.
    distance = np.linalg.norm(inputs[choices, 9:12], axis=1)
    order = np.lexsort((distance, future[choices, IMITATE]))
    budget = min(128, 4 * ((clips + 31) // 32))
    seen = set()
    for i in choices[order]:
        key = inputs[i, 9:26].tobytes()
        if key in seen:
            continue
        candidate = _candidate(inputs[i], labels[i])
        if candidate is None:
            continue
        state, recorded, proposal = candidate
        result = _compare(state, recorded, proposal)
        future[i, PAIR] = result
        if result == CORRECTED:
            # Only supervise channels whose tested intervention differed.
            # The movement and intent labels remain what actually happened.
            labels[i] = -1
            if recorded[0] != proposal[0]:
                labels[i, 1] = proposal[0] + 1
            if recorded[1] != proposal[1]:
                labels[i, 6] = int(proposal[1])
            future[i, IMITATE] = .8
        seen.add(key)
        if len(seen) >= budget:
            break


def account(counts, future, used):
    """Count optimizer exposures only. Cached examples can repeat."""
    if counts is None or not used or future.shape[1] != TRAIN_COLUMNS:
        return
    pairs = future[:used, PAIR]
    counts["replay_rows"] += used
    counts["replay_downweighted"] += int(np.count_nonzero(
        ((future[:used, IMITATE] < 1) & (pairs != CORRECTED)) | (pairs == WASTED_BOOST)))
    counts["replay_pairs"] += int(np.count_nonzero(pairs > UNCHECKED))
    counts["replay_confirmed"] += int(np.count_nonzero(pairs == CONFIRMED))
    counts["replay_corrected"] += int(np.count_nonzero(pairs == CORRECTED))


def metrics(counts):
    return {name: counts.get("replay_" + name, 0)
            for name in ("rows", "downweighted", "pairs", "confirmed", "corrected")}
