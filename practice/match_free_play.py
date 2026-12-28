"""Shared direct-control inference and independent offline RocketSim matches."""
from collections import Counter
from dataclasses import replace
from math import hypot

import numpy as np

from arena import Controls
import match_creation
import match_freedom
from match_exchange import Exercise, Exchange, values as _values
from match_choices import choices
from match_context import Context
from match_outcomes import Outcomes
from match_policy import goal_lane, read
from match_rollout import (FINISHES, MOTOR_HZ, STARTS, MatchTeam, _pickup, _potential,
                           finishing_start, reset)
from match_rotation import CONFLICT_COST, Rotation
from neural_kickoff import spawn_role
from simulation import Simulation


def _observation(f, context, role, last, key, opening, previous, reference):
    """Use the direct driver's executed controls for history, never the teacher's."""
    raw = context.observe(f, previous)
    x = np.zeros(match_freedom.INPUTS, np.float32)
    if f.me.demolished:
        # No intercept or forecast lane is defined for an absent car.
        obs = read(f, key, opening, last, context=raw)
        x[:len(obs.state)] = obs.state
    else:
        obs, _, _ = choices(f, context=raw, previous=key, opening=opening,
                            last=last, assignment=role)
        x[:-17] = obs.state
    x[-17:-9] = _values(previous)
    x[-9] = bool(f.flip_available)
    x[-8:] = _values(reference)
    return x


def _difference(reference, command):
    """Treat a float32 copy of the reference as the exact same command."""
    ref, out = _values(reference), _values(command)
    delta = tuple(0. if np.float32(a) == np.float32(b) else b-a
                  for a, b in zip(ref[:5], out[:5])) + tuple(a != b for a, b in zip(ref[5:], out[5:]))
    return delta if any(delta) else None


def _apply(reference, delta):
    """Hold the 15 Hz choice relative to the evolving 120 Hz reference."""
    if delta is None:
        return reference
    axes = (max(-1., min(1., a+b)) for a, b in zip(_values(reference)[:5], delta[:5]))
    return Controls(*axes, reference.jump != delta[5], reference.boost != delta[6],
                    reference.handbrake != delta[7])


class Adapter:
    """One car, one play. The live and simulation paths use the same commands."""
    def __init__(self, weights, rng):
        self.weights, self.rng = weights, rng
        self.context = Context()
        self.previous = Controls()
        self.last = self.key = self.opening = self.delta = None

    def step(self, frame, assignment, proposal, *, key=None):
        if self.weights is None:
            return proposal, None
        if not frame.kickoff:
            self.opening = None
        elif self.opening is None:
            self.opening = spawn_role(frame)
        obs = _observation(frame, self.context, assignment, self.last, self.key,
                           self.opening, self.previous, proposal)
        action, record = match_freedom.sample(self.weights, obs, self.rng)
        self.delta = _difference(proposal, action)
        self.last, self.key = frame, key
        # Use the sampled command directly at the decision boundary. Only
        # future packets need the deltas, and an unchanged proposal keeps
        # its original precision instead of round-tripping through float32.
        self.previous = proposal if self.delta is None else action
        return self.previous, record

    def refine(self, frame, proposal):
        self.previous = _apply(proposal, self.delta)
        return self.previous

    def executed(self, action):
        """Include any final pulse from the shared fractional-brake implementation."""
        self.previous = action


def play(home, foundation, weights, size, side, start, seed, seconds, training):
    """Return per-seat training paths or a deterministic, record-free comparison."""
    ticks = round(seconds*MOTOR_HZ)
    if side not in (0, 1) or ticks < 1:
        raise ValueError("A match needs a valid team and at least one decision")
    exercise = start if isinstance(start, Exercise) else None
    restored = False
    if exercise:
        if (not training or weights is None or seconds > 12
                or exercise.rival not in ("protected", "standard", "Nexto")):
            raise ValueError("Invalid independent training field")
        start = exercise.start
        restored = not isinstance(start, str)
    if not restored and start not in STARTS and (not training or start not in FINISHES + match_creation.STARTS):
        raise ValueError("Invalid opening for direct play")
    sim = Simulation(seed, size, reference=not training, stable_pickups=not training)
    if not training and not sim.stable_pickups:
        raise RuntimeError("Cannot verify boost pickup order for the matched benchmark")
    teacher = MatchTeam(home, foundation)
    native = exercise is not None and exercise.rival == "Nexto"
    shadow = None
    if native:
        import match_opponents
        opponent = match_opponents.opponent("Nexto", home, sim, range(1-side, 2*size, 2))
    elif exercise and exercise.rival == "standard":
        if exercise.weights is None:
            raise ValueError("Missing Standard policy")
        opponent = MatchTeam(home, exercise.weights)
    else:
        opponent = MatchTeam(home, foundation)
    if exercise and exercise.rival != "protected":
        shadow = MatchTeam(home, foundation)
    exchange = Exchange(side, shadow) if exercise else None
    slots = range(side, 2*size, 2)
    commands = [Controls()]*(2*size)
    rotation = Rotation()
    rng = np.random.default_rng(seed) if training and weights is not None else None
    paths = [[] for _ in slots] if rng is not None else []
    counts = Counter(dict.fromkeys(("games", "wins", "draws", "losses", "goalsFor", "goalsAgainst",
                                    "touches", "shots", "saves", "ownGoalTouches", "decisions",
                                    "changed", "jumps", "boosts", "handbrakes"), 0))
    picked = Counter()
    sim._arena.set_boost_pickup_callback(_pickup, picked)
    score = [0, 0]

    def refine(_, frames):
        # Reference controllers see the physical result, not an imagined
        # trajectory. Nothing filters the learner's final eight channels.
        teacher.correct(frames, side, commands)
        if not native:
            opponent.correct(frames, 1-side, commands)
        if exchange:
            exchange.refine(frames)
        for slot, driver in zip(slots, drivers):
            commands[slot] = driver.refine(frames[slot], commands[slot])
        return commands

    def credit(i, when, amount):
        # Outcomes attributes delayed passes, shots and own goals to the
        # exact 15 Hz decision that made the contact, never a later command.
        if paths:
            record, reward, done = paths[i][when]
            paths[i][when] = record, reward+amount, done
        counts["reward"] += amount/size

    def receive(i, when):
        if (i, when) in outlets:
            credit(i, when, .04)
            counts["preparedReceives"] += 1

    fresh = True
    for tick in range(ticks):
        if fresh:
            if tick == 0 and restored:
                start.restore(sim)
            elif tick == 0 and start in FINISHES:
                finishing_start(sim, side, start)
            elif tick == 0 and start in match_creation.STARTS:
                match_creation.start(sim, side, start)
            else:
                reset(sim, "kickoff" if tick else start)
            sim.brake_slots = slots if native else tuple(range(2*size))
            outcomes, outlets = Outcomes(side), set()
            rotation.clear()
            drivers = [Adapter(weights, rng) for _ in slots]

        frames = [replace(sim.neural_frame(i, seconds-tick/MOTOR_HZ), scores=tuple(score))
                  for i in range(2*size)]
        ours = frames[side::2]
        first = ours[0]
        references = teacher(ours, fresh)
        if exchange:
            exchange.observe(sim, frames, tick, fresh, references)
        commands[1-side::2] = opponent(frames[1-side::2], fresh)
        # The teacher can hold a tactic across several decisions. Read
        # current roles every time and charge the approach *before* this tick.
        roles = {}
        if size > 1:
            roles, extra = rotation.observe(first, goal_lane(first, 1-side), counts)
            if not fresh:
                for i, f in enumerate(ours):
                    if f.me.id in extra:
                        credit(i, tick-1, -CONFLICT_COST)
        records = []
        for i, slot in enumerate(slots):
            f, ref = ours[i], references[i]
            action, record = drivers[i].step(f, roles.get(f.me.id), ref, key=teacher.seats[i].key)
            commands[slot] = action
            records.append(record)
            counts["decisions"] += 1
            counts["changed"] += int(action != ref)
            counts["jumpChanges"] += int(action.jump != ref.jump)
            counts["boostChanges"] += int(action.boost != ref.boost)
            counts["handbrakeChanges"] += int(action.handbrake != ref.handbrake)
            counts["jumps"] += int(action.jump)
            counts["boosts"] += int(action.boost)
            counts["handbrakes"] += int(action.handbrake)

        picked.clear()
        if exchange:
            issued = tuple(commands)
            lost = counts["giveaways"]
        goal = sim.step_neural(*commands, refine=refine)
        after = [sim.frame(i) for i in range(2*size)]
        end = after[side]
        score[0] += end.scores[0]
        score[1] += end.scores[1]
        keys = [s.key for s in teacher.seats]
        bonuses = outcomes.step(frames, after, keys, tick, counts, original=credit, receive=receive)
        if exchange:
            executed = tuple(Controls(*_values(car.get_controls())) for car in sim._cars)
            exchange.step(tick, frames, after, issued, end.scores[1-side] or counts["giveaways"] > lost,
                          executed=executed)
        release = size > 1 and any(f.touched for f in after[side::2])
        # Mirror match_rollout.play's physical reward. There is no bonus
        # for agreeing with the teacher or for changing an input.
        shared = 4.*(end.scores[side]-end.scores[1-side]) - _potential(first)
        if not goal:
            shared += _potential(end)
        if tick == ticks-1:
            shared += 1.25*((score[side] > score[1-side]) - (score[side] < score[1-side]))
        for i, slot in enumerate(slots):
            f, a, seat = ours[i], after[slot], teacher.seats[i]
            reward = shared+bonuses[i]
            outlets.discard((i, tick-42))
            if (release and not a.touched and seat.assignment and seat.assignment.rank
                    and not seat.assignment.yielding and not f.me.demolished
                    and seat.key in ("positioning", "joint_pass", "pathing", "defense")):
                outlets.add((i, tick))
            car = sim._cars[slot]
            pickups, large = picked[car.id], picked["large", car.id]
            counts["boostPickups"] += pickups
            counts["largeBoostPickups"] += large
            if not seat.danger and f.me.boost < 30. and a.me.boost > f.me.boost:
                reward += .015*pickups + .04*large
            demo = a.me.demolished and not f.me.demolished
            if demo:
                reward -= .14
            if a.me.grounded and not f.me.grounded and f.me.pos[2] > 20 and hypot(*a.me.vel) > 850:
                reward += .015
            if a.me.boost < 1. and commands[slot].boost:
                reward -= .001
            if paths:
                paths[i].append((records[i], reward, goal or demo or tick == ticks-1))
            counts["reward"] += reward/size
            # Fractional braking can have changed the last physical input.
            drivers[i].executed(executed[slot] if exchange else Controls(*_values(car.get_controls())))
        fresh = goal

    ours, theirs = score[side], score[1-side]
    counts["goalsFor"], counts["goalsAgainst"] = ours, theirs
    counts["games"] = 1
    counts["wins" if ours > theirs else "losses" if ours < theirs else "draws"] = 1
    result = dict(paths=paths, counts=counts)
    if exchange:
        result.update(exchange.finish(), source=exercise.source, rival=exercise.rival, mode=size)
    return result
