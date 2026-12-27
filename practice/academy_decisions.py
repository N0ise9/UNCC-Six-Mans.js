"""Batch independent mechanics decisions while keeping each retry on its own clock."""
from random import Random

import numpy as np
import torch

import academy_recall
from academy_half_flip import plan_flip
from academy_jump import plan_jump
from academy_landing import plan_routes
from academy_possession import POSSESSION, plan_possession
from academy_routes import plan_burst
from academy_shooting import SHOTS, plan_shots
from academy_strikers import FINISHERS, plan_finishes
from academy_chip import plan_chip
from academy_rebound_aim import plan_returns
from academy_outlet_aim import plan_outlets
from academy_outlet import OUTLETS
from academy_flight_aim import FLIGHTS, plan_flights
from academy_board_aim import SKILLS as BOARDS, plan_boards
from academy_save_aim import SKILLS as SAVES, plan_saves
from academy_pressure_aim import PRESSURE, plan_pressure
from academy_trick_aim import TRICKS, MUSTYS, plan_mustys, plan_resets, plan_tricks
from academy_bump_aim import plan_bumps
from academy_chain_aim import CHAINS, plan_chains
from academy_single_reset_aim import plan_single_reset
from academy_flick_aim import FLICKS, plan_flicks
from academy_carry_aim import CARRIES, plan_carries
from academy_passing import plan_passes
from academy_ceiling_aim import plan_ceiling
from academy_entry_aim import plan_entries, SKILLS as ENTRIES
from academy_joint_aim import plan_teams
from academy_pancake import plan_pancake
from academy_pogo import plan_pogo
from academy_dish_aim import plan_dish
from academy_drift_aim import plan_drift
from academy_freestyle_aim import DASHES, plan_freestyle
from academy_air_control_aim import plan_air_control
from academy_redirect_aim import plan_redirects
from academy_pinch_aim import SKILLS as PINCHES, plan_pinches
from academy_feedback import decision_count
from academy_speed_flip import plan_sprint
from academy_steering import analog_axes


PLANNERS = ((OUTLETS, plan_outlets), (PRESSURE, plan_pressure), (FLIGHTS, plan_flights),
            (BOARDS, plan_boards), (SAVES, plan_saves),
            (TRICKS, plan_tricks), (MUSTYS, plan_mustys), (CARRIES, plan_carries), (PINCHES, plan_pinches),
            (("flip_reset",), plan_single_reset), (("chain_reset",), plan_resets), (("pass_play",), plan_passes),
            (FLICKS, plan_flicks), (CHAINS, plan_chains), (("air_bump",), plan_bumps),
            (("redirect",), plan_redirects),
            (("air_control",), plan_air_control),
            (("pancake",), plan_pancake),
            (("pogo",), plan_pogo),
            (("doomsee",), plan_dish),
            (("two_wheel_drift",), plan_drift),
            (DASHES, plan_freestyle),
            (("ceiling_shot",), plan_ceiling),
            (ENTRIES, plan_entries),
            (("joint_pass",), plan_teams))


def planned_controls(actor, states, skills=None):
    """Use the same fitted controllers for individual and batched runs."""
    return [plan for keys, planner in PLANNERS if skills is None or not skills.isdisjoint(keys)
            if (plan := planner(actor, states)) is not None]


def perturb(choices, states, rng):
    row = rng.randrange(len(choices))
    axes = [0, 1, 5, 7] if states[row, 35] else [2, 3, 4]
    if not states[row, 35] and states[row, 6]:
        axes.append(5)
    if states[row, 34] > 0:
        axes.append(6)
    channel = rng.choice(axes)
    if channel < 5 and choices.dtype.kind == "f" and rng.random() < .5:
        value = choices[row, channel]
        options = [value + delta for delta in (-.5, -.25, .25, .5) if 0. <= value + delta <= 2.]
        choices[row, channel] = rng.choice(options)
    else:
        choices[row, channel] = (round(choices[row, channel]) + rng.choice((1, 2) if channel < 5 else (1,))) % (
            3 if channel < 5 else 2)


@torch.inference_mode()
def predict(actor, states, sizes):
    """Recheck near ties using the original CPU shape, including all joint-pass roles."""
    if actor is None:
        return np.tile([1, 1, 1, 1, 1, 0, 0, 0], (len(states), 1))
    # Physics plans may use a more precise first observation than the network.
    states = states.astype(np.float32, copy=False)
    if hasattr(actor, "logits"):
        logits = actor.logits(states)
        cpu = actor.actor
    else:
        logits = actor(torch.from_numpy(states)).numpy()
        cpu = actor
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite mechanics policy prediction")
    if len(sizes) != 1 or cpu is not actor:
        top = np.sort(logits, axis=2)
        near = (top[:, :, 2] - top[:, :, 1] <= .002).any(axis=1)
        if near.any():
            offset = 0
            for size in sizes:
                end = offset + size
                if near[offset:end].any():
                    logits[offset:end] = cpu(torch.from_numpy(states[offset:end])).numpy()
                offset = end
    choices = logits.argmax(axis=2)
    choices[:, 5:] = logits[:, 5:, :2].argmax(axis=2)
    if hasattr(cpu, "steering"):
        choices = cpu.steering.apply_to(states, choices, logits)
    else:
        choices = analog_axes(choices, logits)
    if hasattr(cpu, "landing"):
        choices = cpu.landing.apply_to(states, choices)
    if hasattr(cpu, "routes"):
        cpu.routes.steer(states, choices)
    if hasattr(cpu, "opening"):
        cpu.opening.apply(states, choices)
    if hasattr(cpu, "catch"):
        cpu.catch.apply(states, choices)
    if hasattr(cpu, "dribble"):
        cpu.dribble.apply(states, choices)
    return choices


class Decisions:
    """One policy snapshot for a wave. A retry changes one input at its seeded tick."""

    def __init__(self, actor, args, originals=None, *, alternate=False):
        self.actor = actor
        self.roles = [size if key == "joint_pass" else 1 for key, size, *_ in args]
        self.recovery = any(case[0] == "recovery" for case in args)
        self.half_flip = any(case[0] == "half_flip" for case in args)
        self.speed_flip = any(case[0] == "speed_flip" for case in args)
        self.boost = any(case[0] == "boost" for case in args)
        self.burst = None
        self.possession = any(case[0] in POSSESSION for case in args)
        self.follow = None
        self.ground = any(case[0] in SHOTS for case in args)
        self.shots = None
        self.finishing = any(case[0] in FINISHERS for case in args)
        self.chipping = any(case[0] == "chip_shoot" for case in args)
        self.trajectory = any(case[0] == "trajectory" for case in args)
        self.skills = {case[0] for case in args}
        self.mixed = None
        saved = getattr(getattr(actor, "actor", actor), "certificates", {})
        if not self.skills.isdisjoint(saved):
            if len(self.skills) == 1:
                self.actor = academy_recall.select(actor, args[0][0])
            else:
                self.mixed = academy_recall.MixedDecisions(Decisions, actor, args, originals, alternate)
        self.plans = []
        self.finishes = self.chip = self.returns = None
        self.double_jump = any(case[0] == "double_jump" for case in args)
        self.jump = None
        self.flips = None
        self.sprint = None
        self.routes = None
        self.alternate = alternate
        self.originals = originals
        self.tick = 0
        if originals is not None:
            self.rng = [Random(f"retry/{case[2]}") for case in args]
            self.change = [rng.randrange(decision_count(row, size))
                           for rng, row, size in zip(self.rng, originals, self.roles, strict=True)]

    def __call__(self, states, indices):
        sizes = [self.roles[i] for i in indices]
        if self.mixed is not None:
            self.tick += 1
            return self.mixed(states, indices, sizes)
        if self.tick == 0:
            if self.recovery:
                self.routes = plan_routes(self.actor, states, alternate=self.alternate)
            if self.half_flip:
                self.flips = plan_flip(self.actor, states)
            if self.double_jump:
                self.jump = plan_jump(self.actor, states)
            if self.speed_flip:
                self.sprint = plan_sprint(self.actor, states)
            if self.boost:
                self.burst = plan_burst(self.actor, states)
            if self.possession:
                self.follow = plan_possession(self.actor, states)
            if self.ground:
                self.shots = plan_shots(self.actor, states)
            if self.finishing:
                self.finishes = plan_finishes(self.actor, states)
            if self.chipping:
                self.chip = plan_chip(self.actor, states)
            if self.trajectory:
                self.returns = plan_returns(self.actor, states)
            self.plans = planned_controls(self.actor, states, self.skills)
            # Compare retries with the same precision as the stored trajectory.
            states = states.astype(np.float32, copy=False)
            if self.plans or any(p is not None for p in (self.routes, self.flips, self.jump, self.sprint, self.burst,
                                                         self.follow, self.shots, self.finishes, self.chip, self.returns)):
                self.offsets = np.cumsum([0, *self.roles])
        if self.originals is None:
            choices = predict(self.actor, states, sizes)
            self.steer(states, choices, indices)
            self.tick += 1
            return choices
        # A new prediction can be fractional even after a discrete prefix.
        choices = np.empty((len(states), 8), dtype=np.float32)
        pending, spans = [], []
        offset = 0
        for i, size in zip(indices, sizes):
            span = slice(offset, offset+size)
            # Repeat only *inference* on the divergent suffix. Physics, motion,
            # history and rewards still run for every tick of both attempts.
            old = slice(self.tick*size, (self.tick+1)*size)
            if self.tick <= self.change[i] and np.array_equal(
                    states[span], self.originals[i]["states"][old]):
                choices[span] = self.originals[i]["actions"][old]
            else:
                pending.append(states[span])
                spans.append(span)
            offset += size
        if pending:
            forecasts = predict(self.actor, np.concatenate(pending), [len(x) for x in pending])
            start = 0
            for span, rows in zip(spans, pending):
                choices[span] = forecasts[start:start+len(rows)]
                start += len(rows)
        self.steer(states, choices, indices)
        offset = 0
        for i, size in zip(indices, sizes):
            if self.tick == self.change[i]:
                span = slice(offset, offset+size)
                perturb(choices[span], states[span], self.rng[i])
            offset += size
        self.tick += 1
        return choices

    def steer(self, states, choices, indices):
        if not self.plans and all(p is None for p in (self.routes, self.flips, self.jump, self.sprint, self.burst,
                                                     self.follow, self.shots, self.finishes, self.chip, self.returns)):
            return
        rows = [j for i in indices for j in range(self.offsets[i], self.offsets[i+1])]
        if self.routes is not None:
            self.routes.steer(states, choices, rows, self.tick)
        if self.flips is not None:
            self.flips.apply(states, choices, rows)
        if self.jump is not None:
            self.jump.apply(states, choices, rows, self.tick)
        if self.sprint is not None:
            self.sprint.apply(states, choices, rows, self.tick)
        if self.burst is not None:
            self.burst(states, choices, rows)
        if self.follow is not None:
            self.follow(states, choices, rows)
        if self.shots is not None:
            self.shots(states, choices, rows)
        if self.finishes is not None:
            self.finishes(states, choices, rows, self.tick)
        if self.chip is not None:
            self.chip(states, choices, rows, self.tick)
        if self.returns is not None:
            self.returns(states, choices, rows)
        for plan in self.plans:
            plan(states, choices, rows, self.tick)
