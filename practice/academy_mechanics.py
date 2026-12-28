"""Sequential simulator lessons after Ground driving. No archived match weights."""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from itertools import islice
import os
from random import Random
import secrets
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import academy_recall
from academy_ball import SHOOTING
from academy_curriculum import (completed, correcting, lesson, note_retest, practice_progress,
                                readiness_due, record_readiness, remember_exam, tighten)
from academy_catch import Catch
from academy_decisions import Decisions, perturb, planned_controls, predict
from academy_dribble import DRIBBLES, Dribble
from academy_episode import episode, episodes_batch
from academy_feedback import UPDATES, PracticeMemory, _correction, improvement, measures, speed_dodges, training_windows
from academy_chip import Chip, plan_chip
from academy_rebound_aim import ReboundAim, plan_returns
from academy_outlet_aim import MODELS as OUTLET_MODELS, OutletAim
from academy_pressure_aim import PRESSURE, PressureAim
from academy_trick_aim import TRICKS, MUSTYS, TrickAim, MustyAim, ResetAim
from academy_bump_aim import BumpAim
from academy_chain_aim import CHAINS, ChainAim
from academy_single_reset_aim import SingleResetAim
from academy_flick_aim import FLICKS, FlickAim
from academy_carry_aim import CARRIES, CarryAim
from academy_passing import PassAim
from academy_ceiling_aim import CeilingAim
from academy_entry_aim import EntryAim, SKILLS as ENTRY_SKILLS
from academy_joint_aim import JointAim
from academy_pancake import PancakeAim
from academy_pogo import PogoAim
from academy_dish_aim import DishAim
from academy_drift_aim import DriftAim
from academy_freestyle_aim import DASHES, FreestyleAim
from academy_air_control_aim import AirControlAim
from academy_redirect_aim import RedirectAim
from academy_flight_aim import FLIGHTS, FlightAim
from academy_board_aim import SKILLS as BOARDS, BoardAim
from academy_save_aim import SKILLS as SAVES, SaveAim
from academy_pinch_aim import SKILLS as PINCHES, PinchAim
from academy_strikers import FINISHERS, Strikers, plan_finishes
from academy_inference import Accelerator
import academy_replay
from academy_half_flip import HalfFlip, plan_flip
from academy_jump import JumpAim, plan_jump
from academy_landing import Landing, plan_routes
from academy_opening import Opening
from academy_possession import POSSESSION, Possession, plan_possession
from academy_rewards import valid_focus
from academy_routes import ROUTES, Routes, plan_burst
from academy_shooting import Shooting, plan_shots
from academy_speed_flip import SpeedFlip, plan_sprint
from academy_steering import Steering
from academy_suite import ORDER, curriculum, roadmap
from academy_train import DEVELOPMENT, EXAM, save, throughput, utc
from academy_workers import DEFAULT_WORKERS, MemoryPressure, SimulationPool
from neural_features import INPUTS, LEGACY_WIDTH, V2_WIDTH
from policy import save_snapshot


FORMAT = "norm-academy-mechanics-1"
PRACTICE = 24
CASE_BITS = 12
SPEED_COURSE = 2  # Clearance for a clean first touch after opponent variation.
COURSE_REVISIONS = {"speed": ("speedCourse", SPEED_COURSE), "pathing": ("pathingCourse", 2),
                    "powerslide": ("powerslideCourse", 3), "recovery": ("recoveryCourse", 3),
                    "half_flip": ("halfFlipCourse", 2), "wave_dash": ("waveDashCourse", 2),
                    "speed_flip": ("speedFlipCourse", 2), "kickoff": ("kickoffCourse", 2),
                    "boost": ("boostCourse", 2), "small_pads": ("smallPadsCourse", 2),
                    "pacing": ("pacingCourse", 2), "control": ("controlCourse", 2),
                    "ground": ("groundShootingCourse", 3), "chip_shoot": ("chipShootingCourse", 2),
                    "direction": ("hitDirectionCourse", 3), "placement": ("placementCourse", 3),
                    "power_shot": ("powerShotCourse", 2), "flip_shot": ("flipShotCourse", 2),
                    "hook_shot": ("hookShotCourse", 2), "defense": ("defenseCourse", 2),
                    "save": ("saveCourse", 2), "low_boost_save": ("lowBoostSaveCourse", 2),
                    **{name: ("approachCourse", 2) for name in (*PRESSURE, *FLIGHTS, *PINCHES)},
                    "kuxir": ("approachCourse", 3),
                    "pass_play": ("approachCourse", 3),
                    "joint_pass": ("coordinatedCourse", 2),
                    "fake_challenge": ("approachCourse", 3),
                    "catch": ("catchCourse", 2), "ground_dribble": ("groundDribbleCourse", 2),
                    "bounce_dribble": ("bounceDribbleCourse", 2)}
STEERING_REVISION = 3
ASSESSMENT_INTERVAL = 8  # 192 practice starts, eight sequential updates and resumable checkpoints.
EVALUATION_ARENAS = 16
MINIBATCH = 1024
LEARNING_RATE = .00045


def practice_rate(stage, result, examples):
    """Limit steps for weak evidence and for already reliable performance."""
    rate = LEARNING_RATE
    if stage["successes"] >= stage["needed"]:
        misses = 1. - result["passed"] / result["total"]
        rate *= max(.25, min(1., 4 * misses))
    # Sampling normalizes away absolute evidence. A lone hint must never
    # get the same step as a verified play, even with a full minibatch.
    if examples:
        rate *= min(1., sum(weight for _, weight in examples) / .1)
    return rate


class Player(nn.Module):
    """Transfer ground control as advice. All eight actual controls remain learned."""

    def __init__(self, driver):
        super().__init__()
        self.certificates = {}  # Rebuilt from validated earlier lessons on resume.
        self.driver = deepcopy(driver).eval().requires_grad_(False)
        self.net = nn.Sequential(nn.Linear(INPUTS + 2, 256), nn.LayerNorm(256), nn.SiLU(),
                                 nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 24))
        prior = torch.zeros(8, 3)
        prior[:5, 1] = .25
        prior[0, 2] = .5
        prior[5:, 1] = -1.
        prior[5:, 2] = -1e9
        self.register_buffer("prior", prior)
        self.steering = Steering()
        self.landing = Landing()
        self.half_flip = HalfFlip()
        self.speed_flip = SpeedFlip()
        self.jump_aim = JumpAim()
        self.routes = Routes()
        self.opening = Opening()
        self.possession = Possession()
        self.shooting = Shooting()
        self.strikers = Strikers()
        self.chip = Chip()
        self.rebound = ReboundAim()
        for key, attr in OUTLET_MODELS.items():
            setattr(self, attr, OutletAim(key))
        self.pressure = PressureAim()
        self.pass_aim = PassAim()
        self.ceiling_aim = CeilingAim()
        self.entry_aim = EntryAim()
        self.joint_aim = JointAim()
        self.pancake_aim = PancakeAim()
        self.pogo_aim = PogoAim()
        self.dish_aim = DishAim()
        self.drift_aim = DriftAim()
        self.freestyle_aim = FreestyleAim()
        self.air_control_aim = AirControlAim()
        self.redirect_aim = RedirectAim()
        self.flight_aim = FlightAim()
        self.board_aim = BoardAim()
        self.wall_save_aim = SaveAim()
        self.pinch = PinchAim()
        self.trick_aim = TrickAim()
        self.musty_aim = MustyAim()
        self.reset_aim = ResetAim()
        self.carry_aim = CarryAim()
        self.bump_aim = BumpAim()
        self.chain_aim = ChainAim()
        self.single_reset_aim = SingleResetAim()
        self.flick_aim = FlickAim()
        self.direction_aim = Shooting("direction")
        self.placement_aim = Shooting("placement")
        self.catch = Catch()
        self.dribble = Dribble()

    def forward(self, x):
        # Team-relative XY, velocities and forward vector from neural_features.
        # The driving network expects car-relative coordinates in game units.
        dx, dy = (x[:, 9:11] * 5200).unbind(-1)
        vx, vy = (x[:, 22:24] * 2300).unbind(-1)
        c, s = F.normalize(x[:, 25:27], dim=1).unbind(-1)
        steering = self.driver(torch.stack((dx*c + dy*s, dy*c - dx*s, vx*c + vy*s,
                                            vy*c - vx*s, x[:, 33]*6), dim=1))
        return self.net(torch.cat((x, steering * x[:, 35:36]), dim=1)).view(-1, 8, 3) + self.prior


def _upgrade(weights):
    """Supply missing calibration state without replacing learned weights."""
    for key, value in Steering().state_dict(prefix="steering.").items():
        weights.setdefault(key, value)
    if not any(key.startswith("landing.") for key in weights):
        weights.update(Landing().state_dict(prefix="landing."))
    elif "landing.route_wins" not in weights:
        weights["landing.route_wins"] = torch.zeros(15, 2, dtype=torch.long)
    if not any(key.startswith("half_flip.") for key in weights):
        weights.update(HalfFlip().state_dict(prefix="half_flip."))
    if not any(key.startswith("jump_aim.") for key in weights):
        weights.update(JumpAim().state_dict(prefix="jump_aim."))
    if not any(key.startswith("speed_flip.") for key in weights):
        weights.update(SpeedFlip().state_dict(prefix="speed_flip."))
    if not any(key.startswith("routes.") for key in weights):
        weights.update(Routes().state_dict(prefix="routes."))
    else:
        # Certificates are checked tensor by tensor before advancing, without
        # a PyTorch load. Apply the same lossless migration to both snapshots.
        Routes().upgrade(weights, "routes.")
    if not any(key.startswith("opening.") for key in weights):
        weights.update(Opening().state_dict(prefix="opening."))
    for name, module in (("possession.", Possession), ("catch.", Catch), ("dribble.", Dribble),
                         ("shooting.", Shooting), ("direction_aim.", Shooting), ("placement_aim.", Shooting),
                         ("strikers.", Strikers), ("chip.", Chip), ("rebound.", ReboundAim),
                         ("pressure.", PressureAim), ("flight_aim.", FlightAim),
                         ("single_reset_aim.", SingleResetAim),
                         ("chain_aim.", ChainAim), ("flick_aim.", FlickAim),
                         ("bump_aim.", BumpAim), ("board_aim.", BoardAim), ("wall_save_aim.", SaveAim),
                         ("pinch.", PinchAim), ("trick_aim.", TrickAim), ("carry_aim.", CarryAim),
                         ("musty_aim.", MustyAim), ("reset_aim.", ResetAim), ("pass_aim.", PassAim),
                         ("redirect_aim.", RedirectAim),
                         ("air_control_aim.", AirControlAim),
                         ("pancake_aim.", PancakeAim),
                         ("pogo_aim.", PogoAim),
                         ("dish_aim.", DishAim),
                         ("drift_aim.", DriftAim),
                         ("freestyle_aim.", FreestyleAim),
                         ("ceiling_aim.", CeilingAim),
                         ("entry_aim.", EntryAim),
                         ("joint_aim.", JointAim)):
        if not any(key.startswith(name) for key in weights):
            weights.update(module().state_dict(prefix=name))
    for key, attr in OUTLET_MODELS.items():
        if not any(name.startswith(attr+".") for name in weights):
            weights.update(OutletAim(key).state_dict(prefix=attr+"."))
    PinchAim.upgrade(weights, "pinch.")
    ChainAim.upgrade(weights, "chain_aim.")
    FlickAim.upgrade(weights, "flick_aim.")
    return weights


def controls(model, rng=None, decisions=1):
    """Change one usable input at one decision on a practice retry only."""
    change = rng.randrange(decisions) if rng is not None else -1
    tick = 0
    routes = None
    flips = None
    jump = None
    sprint = None
    burst = None
    follow = None
    shots = None
    finishes = chip = returns = None
    plans = []
    @torch.inference_mode()
    def act(states):
        nonlocal tick, routes, flips, jump, sprint, burst, follow, shots, finishes, chip, returns, plans
        nonlocal model
        if tick == 0 and getattr(model, "certificates", None):
            model = academy_recall.select(model, academy_recall.objective(states[0]))
        choices = predict(model, states, [len(states)]).astype(np.float32, copy=False)
        if tick == 0:
            routes = plan_routes(model, states)
            flips = plan_flip(model, states)
            jump = plan_jump(model, states)
            sprint = plan_sprint(model, states)
            burst = plan_burst(model, states)
            follow = plan_possession(model, states)
            shots = plan_shots(model, states)
            finishes = plan_finishes(model, states)
            chip = plan_chip(model, states)
            returns = plan_returns(model, states)
            plans = planned_controls(model, states)
        if routes is not None:
            routes.steer(states, choices, list(range(len(states))), tick)
        if flips is not None:
            flips.apply(states, choices, list(range(len(states))))
        if jump is not None:
            jump.apply(states, choices, list(range(len(states))), tick)
        if sprint is not None:
            sprint.apply(states, choices, list(range(len(states))), tick)
        if burst is not None:
            burst(states, choices, list(range(len(states))))
        if follow is not None:
            follow(states, choices, list(range(len(states))))
        if shots is not None:
            shots(states, choices, list(range(len(states))))
        if finishes is not None:
            finishes(states, choices, list(range(len(states))), tick)
        if chip is not None:
            chip(states, choices, list(range(len(states))), tick)
        if returns is not None:
            returns(states, choices, list(range(len(states))))
        for plan in plans:
            plan(states, choices, list(range(len(states))), tick)
        if tick == change:
            perturb(choices, states, rng)
        tick += 1
        return choices
    return act


def _idle(states):
    return np.tile([1, 1, 1, 1, 1, 0, 0, 0], (len(states), 1))


def _edit(row, rng, roles, attempt):
    """Replay the same inputs except for one control before contact or a transition."""
    states, actions = row["states"], row["actions"].copy()
    touches = np.flatnonzero(states[::roles, 8])
    ticks = len(states) // roles
    end = int(touches[-1]) if len(touches) and touches[-1] else ticks
    if attempt % 2 == 0:
        tick = max(0, end - rng.randint(2, 7))
        car = 0
    else:
        tick = rng.randrange(ticks)
        car = rng.randrange(roles)
    index = tick * roles + car
    x = states[index]
    axis = 1 if x[35] else 3
    if attempt % 2:
        axes = [0, 1, 5, 7] if x[35] else [2, 3, 4]
        if not x[35] and x[6]:
            axes.append(5)
        if x[34] > 0:
            axes.append(6)
        axis = rng.choice(axes)
    if axis < 5 and actions.dtype.kind == "f":
        value = actions[index, axis]
        options = [v for v in (0., .25, .5, .75, 1., 1.25, 1.5, 1.75, 2.) if v != value]
        actions[index, axis] = rng.choice(options)
    else:
        actions[index, axis] = (actions[index, axis] + (1 if attempt < 2 or axis >= 5 else 2)) % (
            3 if axis < 5 else 2)
    return _replay(actions, roles)


def _replay(actions, roles):
    commands = iter(actions.reshape(-1, roles, actions.shape[1]))
    def replay(observations):
        item = next(commands, None)
        return item if item is not None else _idle(observations)
    return replay


def _aim_edits(row, roles):
    """Spend up to four existing retries on one pre-contact steering decision.

    Use observed misses on this field to estimate the local minimum of
    squared error. The estimate only proposes an input. RocketSim and the
    full grader decide if it helped, even for a two-unit miss.
    """
    states = row["states"][::roles]
    # A terminal hit never appears as a touch flag in the next observation.
    # Otherwise use the last touch, before any resulting flight or goal.
    hits = np.flatnonzero(states[:, 8])
    end = len(states)
    if len(hits) and np.linalg.norm(states[-1, 9:12]) * 5200 > 310:
        end = int(hits[-1])
    tick = max(0, end - 6)
    axis = 1 if states[tick, 35] else 3
    index = tick * roles
    initial = float(row["actions"][index, axis])
    samples = {initial: row["error"]**2}
    step = .08 if axis == 1 else .20
    centre = min(2.-step, max(step, initial))
    probes = [v for v in (centre-step, centre+step, centre) if abs(v-initial) > 1.e-5]
    tried = [initial]
    for _ in range(4):
        if probes:
            value = probes.pop(0)
        elif len(samples) >= 3:
            a, b, c = sorted(sorted(samples, key=samples.get)[:3])
            left = (samples[b]-samples[a])/(b-a)
            right = (samples[c]-samples[b])/(c-b)
            if right <= left + 1.e-8:
                return
            value = (a+b - left*(c-a)/(right-left)) / 2
        else:
            return
        value = max(0., min(2., value))
        if any(abs(value-v) < 1.e-5 for v in tried):
            return
        tried.append(value)
        actions = row["actions"].astype(np.float32, copy=True)
        actions[index, axis] = value
        result = yield _replay(actions, roles)
        if result["success"]:
            samples[value] = result["error"]**2


def _saved_focus(report, level, generation):
    reward = report.get("reward")
    if (isinstance(reward, dict) and reward.get("level") == level
            and reward.get("generation") == generation and valid_focus(reward.get("focus"))):
        return reward["focus"]
    return None


def _weak_group(stage, result):
    """Use aggregate counts only. Never copy assessment starts into practice."""
    if (stage.get("successes", 0) < stage.get("needed", 1) or result["qualified"]
            or stage.get("correction")):
        return None
    rates = [(p / n, name) for name, (p, n) in result.get("groups", {}).items()
             if n and p < stage["direction"] * n]
    return min(rates)[1] if rates else None


@dataclass(frozen=True)
class Instruction:
    level: int
    radius: float
    candidates: int
    refine: bool = False
    focus: dict | None = None
    capture: tuple[int, int] | None = None  # Fresh practice domain and rotating start index.
    aim_only: bool = False
    weak_group: str | None = None

    def __post_init__(self):
        if self.candidates not in (1, 2, 3):
            raise ValueError("Expected one to three instructor candidates")

    @classmethod
    def for_update(cls, stage, generation, report):
        previous = report.get("guidance")
        stalled = (generation - report.get("bestGeneration", generation) > 30
                   and (not report["current"]["qualified"] or any(not e["qualified"] for e in
                        report["exams"] + stage["retention"] + stage["graduation"])))
        sparse = previous and previous["passed"] * 2 < previous["starts"]
        scarce = bool(previous and previous.get("verified", previous["passed"]) * 6 < previous["starts"])
        refine = scarce or bool(stalled and sparse)
        # Detect a persistent accuracy gap from practice alone. A high
        # completion rate used to turn off corrections even at a plateau.
        aim_only = False
        if (not refine and previous and previous.get("window", 0) >= 4
                and previous.get("level") == stage["level"]
                and (stalled or stage.get("successes", 0) >= stage.get("needed", 1))):
            target = previous["starts"] * stage["overall"]
            aim_only = any(previous.get(precise, target) < target <= previous.get(completed, 0)
                           for precise, completed in (("precise", "completed"),
                                                      ("learnerPrecise", "learnerCompleted")))
        weak = _weak_group(stage, report["current"]) if stalled else None
        # A passed development check can hide a weak group in mastery.
        # Keep only its name after the live exam clears, and retire that
        # focus at the next development check, even if it arrives early.
        if (report.get("current", {}).get("qualified") and not stage.get("correction")
                and not stage.get("retention") and not stage.get("graduation")
                and stage.get("successes", 0) >= stage.get("needed", 1)):
            age = generation - report.get("developmentGeneration", generation)
            if age == 1 and report.get("exams"):
                weak = _weak_group(stage, report["exams"][-1])
            elif (1 < age <= ASSESSMENT_INTERVAL and previous
                  and previous.get("level") == stage["level"] and previous.get("generation") == generation - 1):
                weak = previous.get("weakGroup")
        return cls(stage["level"], stage["practiceRadius"], 3 if stalled or sparse else 2, refine,
                   _saved_focus(report, stage["level"], generation - 1), aim_only=aim_only,
                   weak_group=weak), stalled

    def targets(self, args):
        if not self.weak_group or self.capture is None or args[2] >> CASE_BITS != self.capture[0]:
            return False
        # cases() numbers each fresh triple independently of the seed, even
        # when the batch also contains retired tests or rehearsal courses.
        index = args[2] & ((1 << CASE_BITS) - 1)
        return curriculum(args[0]).groups[index % 3] == self.weak_group

    def _aim_practice(self, args):
        # Never revisit a retired exam start or a separate rehearsal here.
        return self.targets(args) or (self.aim_only and self.capture is not None
                                      and args[2] >> CASE_BITS == self.capture[0])

    def _edit_student(self, args):
        # A fixed quarter never selected odd starts (including one entire
        # wave dash launch type). Rotate it with the practice generation.
        return self.targets(args) or (self._aim_practice(args) and args[2] % 4 == self.capture[1] % 4)

    def demonstrate(self, args):
        """Keep the field, clock and opponents identical across instructor attempts."""
        skill = curriculum(args[0])
        state = dict(level=self.level, practiceRadius=self.radius)
        best = None
        variants = list(range(self.candidates))
        if args[0] == "powerslide" and self.candidates > 1:
            # Try a shorter skid on the same course before a later boost.
            # Every variant must redirect momentum inside the same bounds.
            variants = [0, 2, 1][:self.candidates]
        if args[0] == "speed" and self.level == 7 and args[3] < .35 and len(variants) > 1:
            # On short run-ups, teach the two-jump acceleration sequence
            # consistently, including starts where a ground rush barely passes.
            variants[0], variants[1] = variants[1], variants[0]
        if args[0] == "recovery":
            # Show a safe descent first so the learner sees both burns and
            # coasts. Test other approaches only if a proposal fails.
            variants = [3, *variants, 4]
        for attempts, variant in enumerate(variants, 1):
            demo = episode(*args, variant=variant)
            result, _ = measures(skill, state, [demo])
            if result["passed"]:
                demo["instructorAttempt"] = attempts
                best = demo
                break
            if best is None or (demo["success"], demo["progress"], -demo["error"]) > (
                    best["success"], best["progress"], -best["error"]):
                best = demo
        precise_miss = best["success"] and best["error"] > self.radius
        refine = self.refine or self.targets(args)
        if not result["passed"] and (refine or (precise_miss and self._aim_practice(args))):
            roles = args[1] if args[0] == "joint_pass" else 1
            rng = Random(f"refine/{args[2]}")
            keep = None
            aim = _aim_edits(best, roles) if precise_miss else None
            edit = next(aim, None) if aim else None
            for i in range(4):
                if edit is None and not refine:
                    break
                candidate = episode(*args, edit or _edit(best, rng, roles, i))
                attempts += 1
                score, _ = measures(skill, state, [candidate])
                if score["passed"]:
                    best = candidate
                    break
                gain = improvement(best, candidate, skill, state, self.focus)
                if gain > 1e-8:
                    hint = _correction(best, candidate, gain)
                    if hint is not None:
                        candidate["hint"] = hint
                        best = candidate
                elif gain < -1e-8 and "hint" not in best:
                    # A worse outcome also identifies a necessary input,
                    # for example releasing jump before a second jump.
                    hint = _correction(best, candidate, gain)
                    if hint and (keep is None or hint[1] > keep[1]):
                        keep = hint
                if edit is not None:
                    try:
                        edit = aim.send(candidate)
                    except StopIteration:
                        edit = None
            if keep and not score["passed"] and "hint" not in best:
                best.update(hint=keep, preserved=True)
        best["proposals"] = attempts
        return best

    def for_attempt(self, args, actor, original):
        if (args[0] == "powerslide" and actor is not None and not self.refine
                and (not original["success"] or original["error"] > self.radius)):
            return self._retry_slide(args, actor, original)
        if (original["success"] and original["error"] > self.radius and self._edit_student(args)):
            # On a rotating sample or the weak group, test a single change on
            # Norm's line if the instructor already passes on the first try.
            # Keep the primary demonstration intact for specialist fitting.
            demo = self.demonstrate(args)
            if demo["proposals"] == 1 and demo["success"]:
                skill = curriculum(args[0])
                state = dict(level=self.level, practiceRadius=self.radius)
                edits = _aim_edits(original, args[1] if args[0] == "joint_pass" else 1)
                edit = next(edits, None)
                while edit is not None:
                    candidate = episode(*args, edit)
                    if measures(skill, state, [candidate])[0]["passed"]:
                        advantage = min(.5, (original["error"]-candidate["error"])/self.radius)
                        demo["aimHint"] = _correction(original, candidate, advantage)
                        break
                    try:
                        edit = edits.send(candidate)
                    except StopIteration:
                        break
            return demo
        # On a lost race, test an earlier burn using the learner's own line.
        # The signed intercept margin comes from the visible starting field.
        # Keep the full search budget for sparse courses.
        if (args[0] != "car_control" or actor is None or self.refine or original["success"]
                or original["states"][0, V2_WIDTH + 26] > -.16):
            return self.demonstrate(args)
        state = dict(level=self.level, practiceRadius=self.radius)
        skill = curriculum(args[0])
        # Direct bearing is in half-turns. If accelerating immediately makes
        # the arc too wide, let the wheels turn farther before adding boost.
        for attempts, limit in enumerate((.48, .40), 1):
            pilot = controls(actor)

            def earlier(states, pilot=pilot, limit=limit):
                actions = pilot(states)
                facing = np.abs(states[:, LEGACY_WIDTH]) < limit
                actions[facing & (states[:, 35] > 0) & (states[:, 34] > 0), 6] = 1
                return actions

            candidate = episode(*args, earlier)
            if measures(skill, state, [candidate])[0]["passed"]:
                candidate["proposals"] = attempts
                if self.capture is None or args[2] >> CASE_BITS == self.capture[0]:
                    candidate["earlierBoost"] = True
                return candidate
        demo = self.demonstrate(args)
        demo["proposals"] += attempts
        return demo

    def _retry_slide(self, args, actor, original):
        """Practice only. Change one exit input, then let the frozen learner react."""
        actions = original["actions"]
        edits = []
        burn = np.flatnonzero(actions[:, 6])
        if len(burn) and burn[0] > 0 and actions[:burn[0], 7].any() and not actions[burn[0]-1, 7]:
            # Try accelerating one decision sooner without changing the pivot.
            edits.append((burn[0]-1, 6, 1))
        if original["success"]:
            # Precision uses pre-impact velocity. Steering on impact is too late.
            for i in (len(actions)-2, len(actions)-3):
                if i >= 0 and not actions[i, 7]:
                    edits.extend((i, 1, steer) for steer in (1., .5, 1.5, 0., 2., .75, 1.25)
                                 if steer != actions[i, 1])
        skill = curriculum(args[0])
        state = dict(level=self.level, practiceRadius=self.radius)
        for attempts, (tick, axis, value) in enumerate(edits, 1):
            pilot = controls(actor)
            clock = 0

            def retry(states):
                nonlocal clock
                choice = pilot(states)
                if clock == tick:
                    choice[0, axis] = value
                clock += 1
                return choice

            candidate = episode(*args, retry)
            if measures(skill, state, [candidate])[0]["passed"]:
                candidate["proposals"] = attempts
                if axis == 6 and (self.capture is None or args[2] >> CASE_BITS == self.capture[0]):
                    candidate["earlierBoost"] = True
                return candidate
        demo = self.demonstrate(args)
        demo["proposals"] += len(edits)
        return demo


def _clips(batch, trials, recordings, practice):
    """Send at most one pass and one miss per worker. Never include a seed."""
    seed, preferred = practice.capture
    stage = dict(level=practice.level, practiceRadius=practice.radius)
    skill = curriculum(batch[0][1][0])
    selected = {}
    for i, recording in recordings.items():
        group, (key, size, case, _) = batch[i]
        row = trials[i]
        failed = academy_replay.failures(skill, stage, row)
        passed = not failed
        # Rotate the first choice among starts without drawing from training RNG.
        rank = (case - (seed << CASE_BITS) - preferred) % PRACTICE
        if passed in selected and rank >= selected[passed][0]:
            continue
        data = recording.finished()
        if data is not None:
            selected[passed] = rank, i, dict(skill=key, level=practice.level, group=skill.groups[group],
                                            size=size, passed=passed, success=row["success"], error=row["error"],
                                            radius=practice.radius, failed=failed, frames=data)
    for rank, i, clip in selected.values():
        if clip["skill"] in PINCHES and recordings[i].pinch is not None:
            clip["pinch"] = recordings[i].pinch
        if recordings[i].shot is not None:
            clip["shot"] = recordings[i].shot
        if recordings[i].air_bump is not None:
            clip["airBump"] = recordings[i].air_bump
        if recordings[i].pass_failure:
            clip["passFailure"] = recordings[i].pass_failure
        if recordings[i].receiver_slot is not None:
            clip["receiverSlot"] = recordings[i].receiver_slot
        trials[i]["_replay"] = rank, clip


def _simulate(actor, batch, practice, *, diagnose=False):
    """Workers only see frozen policies. Never export exam observations."""
    starts = [args for _, args in batch]
    capture = getattr(practice, "capture", None) if actor is not None else None
    decisions = Decisions(actor, starts)
    # Exclude even the retired random exam starts occasionally reused for practice.
    if capture:
        recordings = {i: academy_replay.Recording(size, pinch=key if key in PINCHES else None)
                      for i, (key, size, case, _) in enumerate(starts)
                      if case >> CASE_BITS == capture[0]}
        trials = episodes_batch(starts, decisions, recordings=recordings)
    else:
        recordings = {}
        trials = episodes_batch(starts, decisions, diagnose=diagnose)
    if practice:
        retries = episodes_batch(starts, Decisions(actor, starts, trials))
        # Compare both flight paths on a regular sample of fresh starts.
        # Never choose the sample by success, or let a better second flight
        # replace the first attempt in the score, replay or training credit.
        routes = decisions.routes
        if capture and routes is not None and (capture[0] >> 8) % 4 == 0:
            selected = [i for i, case in enumerate(starts)
                        if case[0] == "recovery" and case[2] >> CASE_BITS == capture[0]
                        and routes.groups[i] >= 0]
            if selected:
                paired = [starts[i] for i in selected]
                other = episodes_batch(paired, Decisions(actor, paired, alternate=True))
                for i, row in zip(selected, other, strict=True):
                    grade = {k: row[k] for k in ("success", "error", "seconds", "efficiency", "stability")}
                    trials[i]["route_test"] = int(routes.groups[i]), bool(routes.turns[i]), grade
        results = [(first, second, practice.for_attempt(args, actor, first))
                   for first, second, args in zip(trials, retries, starts, strict=True)]
        if recordings:
            _clips(batch, trials, recordings, practice)
        return results
    for row in trials:
        del row["states"], row["actions"]
    return trials


def cases(key, seed, count, level, variant, *, rehearsal=None):
    """Each group sees all legal modes in practice. Exams also separate field sizes."""
    if count % 3 or variant not in (None, 0, 1, 2):
        raise ValueError("Expected balanced mechanics groups and a known exam")
    rng = Random(seed)
    for i in range(count):
        group = i % 3
        size = 1 + ((i // 3) % 3 if variant is None else variant)
        if key == "joint_pass":
            size = max(2, size)
        # Keep easier entries in rotation. Increase spread and pressure as
        # the objective tightens, including full-difficulty probes at level 7.
        course = rehearsal.get(i // 3, level) if rehearsal else level
        difficulty = min(1., (course - 1 + group + rng.random()) / 8.8)
        yield group, (key, size, (seed << CASE_BITS) + i, difficulty)


def practice_cases(key, seed, stage):
    """Keep readiness, qualification and retention starts out of training."""
    count = PRACTICE
    correction = correcting(stage)
    if correction:
        # Each triple contains one of each scenario group. Give the weak
        # course every legal team size, then randomize the remaining slots.
        rng = Random(f"correction/{seed}")
        triples = list(range(count // 3))
        half = count // 6
        focused = [rng.choice(triples[mode::3]) for mode in range(min(half, 3))]
        other = [i for i in triples if i not in focused]
        rng.shuffle(other)
        focused.extend(other[:half - len(focused)])
        rehearsal = dict.fromkeys(focused, correction["level"])
        # Mix other earlier courses with the current level, all graded at
        # the same final limits. Never replay a held-out exam seed.
        earlier = [i for i in range(1, stage["level"]) if i != correction["level"]]
        for i in other[len(other) - half // 2:]:
            rehearsal[i] = rng.choice(earlier)
        yield from cases(key, seed, count, stage["level"], None, rehearsal=rehearsal)
        return
    tests = stage["graduation"]
    if tests and not tests[-1]["qualified"]:
        # Sample balanced triples without retaining any serialized observations.
        prior_seed = int(tests[-1]["seed"])
        old = list(cases(key, prior_seed, EXAM, stage["level"], len(tests)-1))
        rng = Random(seed)
        # Each triple alternates the majority start. Rehearse one of each.
        indices = ([rng.randrange(offset, EXAM, 6) for offset in (0, 3)] if key == "wave_dash"
                   else rng.sample(range(0, EXAM, 3), 2))
        for index in indices:
            yield from old[index:index+3]
        count -= 6
    rehearsal = {}
    if key == "double_jump" and stage["level"] >= 5:
        # Longer approaches need a different takeoff. Retain the short
        # approach with a fresh balanced triple at the current precision.
        rng = Random(f"jump-rehearsal/{seed}")
        rehearsal[rng.randrange(count // 3)] = rng.randint(1, 4)
    if key in ("speed", "speed_flip") and stage["level"] == 7 and count >= 9:
        # Recheck short sprints and faster rolling entries at final tolerance.
        # Rotate two complete triples among the fresh practice starts only.
        rng = Random(f"speed-rehearsal/{seed}")
        short, other = rng.sample(range(count // 3), 2)
        rehearsal = {short: 1, other: rng.randint(2, 6)}
    yield from cases(key, seed, count, stage["level"], None, rehearsal=rehearsal)


def _review_starts(key, seed, level):
    """Fresh practice only. Rotate team sizes over foundation through last level."""
    courses = [1, (level+1)//2, level-1]
    Random(seed).shuffle(courses)
    return cases(key, seed, 9, level, None, rehearsal=dict(enumerate(courses)))


def _review_demo(guide, args):
    # Never export a failed review or any partial correction as an example.
    row = guide.demonstrate(args)
    if row["success"]:
        state = dict(level=guide.level, practiceRadius=guide.radius)
        if measures(curriculum(args[0]), state, [row])[0]["passed"]:
            return row
    return None


def learn(model, optimizer, examples, seed, steps=UPDATES):
    """Use one weight per play, evenly divided across its decisions and roles."""
    if not examples:
        return 0
    examples = training_windows(examples)
    device = next(model.net.parameters()).device
    x = torch.as_tensor(np.concatenate([row["states"] for row, _ in examples]), device=device)
    y = torch.as_tensor(np.concatenate([row["actions"] for row, _ in examples]), device=device)
    analog = None
    if y.is_floating_point():
        # Adjacent soft labels preserve every analog axis' actual magnitude.
        # Keep untested controls masked out of single-decision corrections.
        axes = (y[:, :5] - 1).clamp(-1, 1)
        analog = torch.stack(((-axes).relu(), 1 - axes.abs(), axes.relu()), dim=-1)
        analog = analog * (y[:, :5, None] != -100)
        y = y.round().long()
        y[:, :5] = -100
    weight = np.concatenate([np.full(len(row["states"]), gain / len(row["states"]), np.float64)
                             for row, gain in examples])
    # Sample the exact normalized distribution without repeatedly copying
    # observations or running a new categorical sampler on every GPU step.
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(weight), (steps, MINIBATCH), p=weight / weight.sum())
    for ids in torch.as_tensor(sample, device=device):
        # The sampling weights already limit partial evidence. Give a
        # single changed control its row's weight, without dividing by eight
        # again for the other controls that have no training target.
        targets = y[ids]
        logits = model(x[ids])
        losses = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="none")
        total = losses.view_as(targets).sum(1)
        count = (targets != -100).sum(1)
        if analog is not None:
            targets_analog = analog[ids]
            total = total - (targets_analog * F.log_softmax(logits[:, :5], dim=-1)).sum((1, 2))
            count = count + targets_analog.sum((1, 2))
        loss = (total / count.clamp_min(1)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return steps


class Paused(Exception):
    """An incomplete simulator batch can be replayed from its last checkpoint."""


class Mechanics:
    def __init__(self, folder, run_id, driver, generation, *, workers=DEFAULT_WORKERS, last_exam=None):
        self.folder, self.run_id = folder, run_id
        self.report = {"lastExam": last_exam} if last_exam else {}
        self.model = Player(driver).to(next(driver.parameters()).device)
        self.generation = generation
        self.pool = SimulationPool(workers)
        # The workers never create their own CUDA contexts. Sending the small
        # practice batches through the trainer costs as much as predicting locally.
        self.accelerator = Accelerator() if workers > 1 and next(self.model.parameters()).is_cuda else None
        self.times = deque(maxlen=30)
        self.replays = {}
        self.last_report = time.monotonic()

    def publish(self, phase, **status):
        self.last_report = time.monotonic()
        self.report.update(phase=phase, pid=os.getpid(), updatedAt=utc())
        # Attach display-only data to the outgoing status, never the saved report.
        status["replays"] = [clip for clip in self.replays.values()
                             if clip["skill"] == self.key and clip["level"] == self.stage["level"]
                             and clip["generation"] < self.generation]
        if self.accelerator is not None:
            status["assessmentInference"] = dict(cudaEnabled=self.accelerator.enabled,
                                                  cudaBatches=self.accelerator.calls,
                                                  cudaRows=self.accelerator.rows)
        save_snapshot(self.folder / "status.json", dict(self.report, resources=self.pool.snapshot(), **status))

    def check(self):
        if (self.folder / "paused").exists() or not (self.folder / "enabled").is_file():
            raise Paused()
        if time.monotonic() - self.last_report >= 15:
            self.publish(self.report.get("phase", "learning"))

    def simulate(self, actor, starts, *, practice=False, diagnose=False):
        workers = self.pool.workers
        if actor is not None and workers > 1:
            actor.share_memory()
        # Each lane gets a contiguous slice, including on short final waves.
        # Keep a start, its retry and its demonstration on the same worker.
        participants = 0
        run = partial(_simulate, diagnose=True) if diagnose else _simulate
        starts = iter(starts)
        arenas = 4 if practice else EVALUATION_ARENAS
        while batch := list(islice(starts, workers * arenas)):
            self.check()
            size = len(batch)
            n = min(workers, size)
            jobs = [(actor, batch[i*size//n:(i+1)*size//n], practice) for i in range(n)]
            if (not practice and actor is not None and self.accelerator is not None
                    and self.accelerator.enabled and size >= 4 * workers):
                parts = self.pool.wave(run, jobs, inference=self.accelerator)
                if not self.accelerator.enabled:
                    print(f"Continuing assessments on CPU: {self.accelerator.reason}", flush=True)
            else:
                parts = self.pool.wave(run, jobs)
            participants = max(participants, n)
            self.check()
            for part in parts:
                yield from part
        self.pool.completed(practice, participants)

    def seed(self, split, generation=0):
        # Disjoint domains for skill, level, generation and assessment kind.
        return ((1 << 183) | self.run_id << 112 | ORDER.index(self.key) << 104
                | self.stage["level"] << 96 | generation << 8 | split)

    def checkpoint(self, path=None):
        remember_exam(self.report, self.key)
        data = dict(format=FORMAT, run=self.run_id, key=self.key, report=self.report,
                    model=self.model.state_dict(), optimizer=self.optimizer.state_dict())
        if self.landing_optimizer is not None:
            data["landingOptimizer"] = self.landing_optimizer.state_dict()
        save(path or self.path, data)

    def restore(self, path):
        entry = torch.load(path, map_location="cpu", weights_only=True)
        if (entry["format"] != FORMAT or entry["run"] != self.run_id or entry["key"] != self.key
                or entry["report"]["skill"] != self.skill.name
                or entry["report"]["generation"] < self.entry_generation):
            raise ValueError("Incompatible Academy skill checkpoint")
        self.model.load_state_dict(_upgrade(entry["model"]))
        self.optimizer.load_state_dict(entry["optimizer"])
        if self.landing_optimizer is not None and "landingOptimizer" in entry:
            self.landing_optimizer.load_state_dict(entry["landingOptimizer"])
        self.report = entry["report"]
        self.report.pop("throughput", None)
        self.report.pop("guidance", None)
        self.report.pop("replays", None)
        if self.report["generation"] < self.generation:
            self.replays.clear()
        self.memory = PracticeMemory()
        self.report["suite"] = roadmap(self.key)
        self.stage = self.report["curriculum"]
        self.generation = self.report["generation"]
        if len(self.stage["cleared"]) < self.stage["level"]:
            self.skill.refresh_requirements(self.stage)
            checks = self.report["exams"] + self.stage["retention"] + self.stage["graduation"]
            revision = COURSE_REVISIONS.get(self.key)
            changed = revision and self.report.get(revision[0]) != revision[1]
            steering_changed = self.report.get("steeringRevision") != STEERING_REVISION
            if changed or steering_changed or ("current" in self.report and any("proficiency" not in row
                                                           for row in [self.report["current"], *checks])):
                # Keep the model and practice progress. Re-evaluate before
                # trusting any unfinished tests scored under the old rules.
                self.stage.update(retention=[], graduation=[])
                self.stage.pop("retestMiss", None)
                self.stage.pop("correction", None)
                self.report["exams"] = []
                if changed:
                    self.report[revision[0]] = revision[1]
                    self.report["history"] = []
                    self.report.pop("examSetbacks", None)
                    if self.key == "pass_play":
                        # The old outlet ran at the sender. Its steering examples
                        # could all be backward deflections. Keep solo returns,
                        # the neural weights and optimizer, and refit team leads.
                        aim = self.model.pass_aim
                        aim.examples[1].zero_()
                        aim.entries[1].zero_()
                        aim.recent[1].fill_(-1)
                    if self.key in ("pacing", "pass_play", "joint_pass", "kuxir") or self.key in SHOOTING:
                        # Earlier passes, holds and shots may lack outcome evidence.
                        # Keep weights and certificates. Re-earn this level,
                        # then retest earlier levels under the current rules.
                        field = {"kuxir": "priorPinchSuccesses", "pacing": "priorHoldSuccesses", "pass_play": "priorPassSuccesses",
                                 "joint_pass": "priorCoordinatedSuccesses",
                                 "direction": "priorDirectionSuccesses",
                                 "placement": "priorPlacementSuccesses"}.get(self.key, "priorShotSuccesses")
                        self.report[field] = self.stage["successes"]
                        self.stage.update(successes=0)
                        tighten(self.stage, 0, self.skill.levels)
                for name in ("best", "bestGeneration", "reward", "blind", "current", "developmentGeneration"):
                    self.report.pop(name, None)
        if "current" in self.report and "developmentGeneration" not in self.report:
            # Old versions tested every saved generation. If a newer checkpoint
            # lost its assessment ID, require a fresh test instead of guessing.
            if "assessmentInterval" not in self.report:
                self.report["developmentGeneration"] = self.generation
            else:
                self.report.pop("current")
        self.report["assessmentInterval"] = ASSESSMENT_INTERVAL
        self.report["steeringRevision"] = STEERING_REVISION
        self.memory.focus = _saved_focus(self.report, self.stage["level"], self.generation)

    def begin(self, key):
        self.times.clear()
        self.replays.clear()
        self.memory = PracticeMemory()
        self.pool.practice = self.pool.evaluation = 0
        self.key, self.skill = key, curriculum(key)
        self.entry_generation = self.generation
        self.path = self.folder / "mechanics" / key / "training.pt"
        self.path.parent.mkdir(exist_ok=True, parents=True)
        self.optimizer = torch.optim.AdamW(self.model.net.parameters(), lr=LEARNING_RATE)
        self.landing_optimizer = (torch.optim.AdamW(self.model.landing.boost.parameters(), lr=.006)
                                  if key == "recovery" else None)
        self.stage = lesson(standards=self.skill.levels)
        last_exam = self.report.get("lastExam")
        self.report = dict(version=1, skill=self.skill.name, suite=roadmap(key),
                           generation=self.generation, curriculum=self.stage, attempts=0, steps=0,
                           assessmentInterval=ASSESSMENT_INTERVAL, steeringRevision=STEERING_REVISION,
                           batchSize=MINIBATCH, examples=0, examplesPerSecond=0, startedAt=utc(),
                           gpu=torch.cuda.get_device_name() if next(self.model.parameters()).is_cuda else "CPU",
                           history=[], exams=[])
        if key in COURSE_REVISIONS:
            field, version = COURSE_REVISIONS[key]
            self.report[field] = version
        if key == "air_bump":
            self.report["airBumpCourse"] = 2
            revised = self.path.parent / "course-2" / "training.pt"
            if revised.exists():
                self.path = revised
            elif any(revised.parent.glob("*.pt")):
                raise RuntimeError("Missing revised air bump checkpoint")
            elif self.path.exists():
                self._resume_bump(revised)
                return
        if self.path.exists():
            self.restore(self.path)
        elif any(self.path.parent.glob("level-*.pt")):
            raise RuntimeError("Cannot replace an existing mechanics certificate")
        else:
            if last_exam:
                self.report["lastExam"] = last_exam
            self.checkpoint()

    def _resume_bump(self, revised):
        """Re-earn all levels of the changed drill, only on unfinished legacy runs."""
        fresh = self.report
        self.restore(self.path)
        if "airBumpCourse" in self.report or len(self.stage["cleared"]) == len(self.skill.levels):
            return
        if self.path.with_name(f"level-{len(self.skill.levels)}.pt").exists():
            raise RuntimeError("Cannot replace a certified air bump course")
        # Keep the restored weights, optimizer, generation and earlier skills.
        # Quarantine the old level files in place. Until the atomic checkpoint
        # succeeds, a restart can safely repeat this from the untouched original.
        self.path = revised
        self.path.parent.mkdir(exist_ok=True)
        self.memory = PracticeMemory()
        self.report = dict(fresh, generation=self.generation)
        self.stage = self.report["curriculum"]
        self.checkpoint()

    def evaluate(self, actor, seed, count, *, level=None, variant=None):
        stage = self.stage
        course = level or stage["level"]
        limit = stage["level"] if stage["level"] == len(self.skill.levels) else course
        spec = self.skill.levels[limit-1]
        development = actor is not None and seed == self.seed(1)
        results = list(self.simulate(actor, cases(self.key, seed, count, course, variant), diagnose=development))
        score, _ = measures(self.skill, dict(level=limit, practiceRadius=spec.radius), results)
        score["qualified"] = self.skill.passes(score, count, spec, self.skill.deadline)
        if development and all("checks" in t for t in results):
            from academy_execution import summarize
            from academy_feedback import _minimum
            score["execution"] = summarize(results, _minimum(self.skill, stage), spec.radius, self.skill.deadline)
        return score

    def prepare(self):
        r = self.report
        self.publish("learning")
        if "blind" not in r:
            r["blind"] = self.evaluate(None, self.seed(1), DEVELOPMENT)
            if r["blind"]["passed"]:
                raise RuntimeError("An unassisted spawn passed a mechanics course")
        if "current" not in r:
            self.record()
            self.checkpoint()
            self.publish("learning")

    def record(self):
        r = self.report
        result = self.evaluate(deepcopy(self.model).cpu().eval(), self.seed(1), DEVELOPMENT)
        r["current"] = result
        r["developmentGeneration"] = self.generation
        r["history"] = (r["history"] + [dict(generation=self.generation, passed=result["passed"],
                                           total=DEVELOPMENT)])[-100:]
        def rank(row):
            return (row["qualified"], row["passed"], min(g[0] for g in row["groups"].values()),
                    -(row["miss"] or 0), -(row["seconds"] or 0))
        if "best" not in r or rank(result) > rank(r["best"]):
            r.update(best=result, bestGeneration=self.generation)
            self.checkpoint(self.path.with_name("best.pt"))

    def recall(self):
        """Spot-check one past skill on fresh starts outside every training split."""
        keys = tuple(self.model.certificates)
        if not keys:
            return
        prior = self.report.get("recall", {})
        if self.generation - prior.get("generation", -64) < 64:
            return
        key = keys[(self.generation // 64) % len(keys)]
        actor = academy_recall.select(self.model, key)
        skill = curriculum(key)
        level = len(skill.levels)
        batch = cases(key, self.seed(6, self.generation), 9, level, None)
        trials = list(self.simulate(actor, batch))
        state = dict(level=level, practiceRadius=skill.levels[-1].radius)
        score, _ = measures(skill, state, trials)
        self.report["recall"] = dict(skill=key, generation=self.generation,
                                     certified=self.model.certificates[key].generation,
                                     passed=score["passed"], total=score["total"])

    def _review_level(self, number):
        # Early retests can uncover the same forgetting as graduation.
        # Only the aggregate failed level is used. No exam seed, observation
        # or result is supplied to the learner.
        stage = self.stage
        if correcting(stage):
            return None
        if self.key == "aerial" and stage["level"] >= 5 and self.model.entry_aim.needs_airborne():
            # Refill old checkpoints with newly flown examples. Rotate
            # through the three courses with reliably airborne starts.
            return 1 + number % 3
        earlier = stage.get("rehearse")
        if earlier and number <= earlier["through"]:
            return earlier["level"]
        return None

    def review(self, guide, number, guidance, budget):
        """Supplement sparse practice without replacing or scoring a single start."""
        level = self._review_level(number)
        if level is not None:
            batch = cases(self.key, self.seed(7, number), 9, level, None)
            guidance["reviewLevel"] = level
        else:
            if (guide.level < 2 or budget > 2 or guidance["verified"]*6 >= guidance["starts"]
                    or correcting(self.stage) or number % 3):
                return []
            batch = _review_starts(self.key, self.seed(5, number), guide.level)
        # No replay capture. Even simpler starts must clear today's full gates.
        review = replace(guide, candidates=2, refine=False, capture=None)
        jobs = [(review, args) for _, args in batch]
        accepted = []
        for i in range(0, len(jobs), self.pool.workers):
            self.check()
            rows = self.pool.wave(_review_demo, jobs[i:i+self.pool.workers])
            accepted.extend(row for row in rows if row is not None)
        guidance.update(reviewStarts=len(jobs), reviewPassed=len(accepted))
        return accepted

    def update(self):
        started = time.perf_counter()
        number = self.generation + 1
        stage, r = self.stage, self.report
        actor = deepcopy(self.model).cpu().eval()
        trials, retries, demos = [], [], []
        seed = self.seed(2, number)
        starts = list(practice_cases(self.key, seed, stage))
        # Spend extra simulation time only on unsolved starts. Increase
        # the search when recent instructors or the learner are struggling.
        guide, stalled = Instruction.for_update(stage, number, r)
        guide = replace(guide, capture=(seed, self.generation % PRACTICE))
        clips = {}
        for first, second, demo in self.simulate(actor, starts, practice=guide):
            # Detach display data before any examples enter the rehearsal queue.
            sample = first.pop("_replay", None)
            if sample is not None:
                rank, clip = sample
                passed = clip["passed"]
                if passed not in clips or rank < clips[passed][0]:
                    clips[passed] = sample
            trials.append(first)
            retries.append(second)
            demos.append(demo)
        if self.landing_optimizer is not None:
            self.model.landing.compare(trials, self.skill, stage)
        targeted = {i for i, (_, args) in enumerate(starts) if guide.targets(args)}
        result, original, improved, examples, budget, guidance = self.memory.examples(
            self.skill, stage, trials, retries, demos, targeted=targeted)
        if targeted:
            guidance["weakGroup"] = guide.weak_group
        review = self.review(guide, number, guidance, budget)
        if review:
            # Rehearsal never changes the original score, memory queue or
            # practice credit. Let a verified retest repair reach the fitted
            # controller too, with a bounded share of neural training.
            if "reviewLevel" in guidance:
                demos.extend(review)
                mass = max(.05, .15 * sum(w for _, w in examples))
            else:
                mass = min(.1, .20 * sum(w for _, w in examples)) if budget == 2 else .05
            examples.extend((row, mass / len(review)) for row in review)
            budget = min(UPDATES, budget + 1)

        start = time.perf_counter()
        for group in self.optimizer.param_groups:
            group["lr"] = practice_rate(stage, result, examples)
        if self.key == "speed" and stage["level"] == 7:
            examples = examples + list(speed_dodges(examples))
        steps = learn(self.model, self.optimizer, examples, self.seed(4, number), steps=budget)
        if self.key == "car_control" and steps:
            self.model.steering.fit(trials + retries)
        if self.landing_optimizer is not None and steps:
            self.model.landing.fit(demos, self.skill, stage, self.landing_optimizer)
        if self.key == "half_flip" and steps:
            self.model.half_flip.fit(demos, self.skill, stage)
        if self.key == "speed_flip" and steps:
            self.model.speed_flip.fit(demos, self.skill, stage)
        if self.key in ROUTES and steps:
            self.model.routes.fit(self.key, demos, self.skill, stage)
        if self.key == "kickoff" and steps:
            self.model.opening.fit(demos, self.skill, stage)
        if self.key in POSSESSION and steps:
            self.model.possession.fit(self.key, demos, self.skill, stage)
        if self.key == "ground" and steps:
            self.model.shooting.fit(demos, self.skill, stage)
        if self.key in FINISHERS and steps:
            self.model.strikers.fit(self.key, demos, self.skill, stage)
        if self.key == "chip_shoot" and steps:
            self.model.chip.fit(demos, self.skill, stage)
        if self.key == "trajectory" and steps:
            self.model.rebound.fit(demos, self.skill, stage)
        if self.key in OUTLET_MODELS and steps:
            getattr(self.model, OUTLET_MODELS[self.key]).fit(demos, self.skill, stage)
        if self.key in PRESSURE and steps:
            self.model.pressure.fit(self.key, demos, self.skill, stage)
        if self.key in BOARDS and steps:
            self.model.board_aim.fit(self.key, demos, self.skill, stage)
        if self.key in SAVES and steps:
            self.model.wall_save_aim.fit(self.key, demos, self.skill, stage)
        if self.key in FLIGHTS and steps:
            self.model.flight_aim.fit(self.key, demos, self.skill, stage)
        if self.key in PINCHES and steps:
            self.model.pinch.fit(self.key, demos, self.skill, stage)
        if self.key in TRICKS and steps:
            self.model.trick_aim.fit(self.key, demos, self.skill, stage)
        if self.key in MUSTYS and steps:
            self.model.musty_aim.fit(self.key, demos, self.skill, stage)
        if self.key == "flip_reset" and steps:
            self.model.single_reset_aim.fit(demos, self.skill, stage)
        if self.key == "chain_reset" and steps:
            self.model.reset_aim.fit(self.key, demos, self.skill, stage)
        if self.key == "air_bump" and steps:
            self.model.bump_aim.fit(demos, self.skill, stage)
        if self.key in FLICKS and steps:
            self.model.flick_aim.fit(self.key, demos, self.skill, stage, trials=trials)
        if self.key in CHAINS and steps:
            self.model.chain_aim.fit(self.key, demos, self.skill, stage)
        if self.key in CARRIES and steps:
            self.model.carry_aim.fit(self.key, demos, self.skill, stage)
        if self.key == "pass_play" and steps:
            self.model.pass_aim.fit(demos, self.skill, stage)
        if self.key == "ceiling_shot" and steps:
            self.model.ceiling_aim.fit(demos, self.skill, stage)
        if self.key in ENTRY_SKILLS and steps:
            self.model.entry_aim.fit(self.key, demos, self.skill, stage)
        if self.key == "joint_pass" and steps:
            self.model.joint_aim.fit(demos, self.skill, stage)
        if self.key == "pancake" and steps:
            self.model.pancake_aim.fit(self.key, demos, self.skill, stage)
        if self.key == "pogo" and steps:
            self.model.pogo_aim.fit(self.key, demos, self.skill, stage)
        if self.key == "doomsee" and steps:
            self.model.dish_aim.fit(self.key, demos, self.skill, stage)
        if self.key == "two_wheel_drift" and steps:
            self.model.drift_aim.fit(self.key, demos, self.skill, stage)
        if self.key in DASHES and steps:
            self.model.freestyle_aim.fit(self.key, demos, self.skill, stage)
        if self.key == "air_control" and steps:
            self.model.air_control_aim.fit(demos, self.skill, stage)
        if self.key == "redirect" and steps:
            self.model.redirect_aim.fit(demos, self.skill, stage)
        if self.key in ("direction", "placement") and steps:
            getattr(self.model, self.key+"_aim").fit(demos, self.skill, stage)
        if self.key == "catch" and steps:
            self.model.catch.fit(demos, self.skill, stage)
        if self.key in DRIBBLES and steps:
            self.model.dribble.fit(self.key, demos, self.skill, stage)
        if self.key == "double_jump" and steps:
            self.model.jump_aim.fit(demos, self.skill, stage)
        elapsed = time.perf_counter() - start
        needed = stage["successes"] < stage["needed"]
        tighten(stage, self.skill.practice_credit(stage, result), self.skill.levels)
        correction = correcting(stage)
        if correction:
            practice_progress(stage, PRACTICE, PRACTICE // 2)
            if steps:
                correction["changed"] = True
        # A batch without usable evidence cannot give an unchanged model
        # another shot at a failed test by drawing a fresh examination.
        if steps:
            checks = r["exams"] + stage["retention"] + stage["graduation"]
            if any(not result["qualified"] for result in checks):
                r["examSetbacks"] = min(2, r.get("examSetbacks", 0) + 1)
            stage.update(retention=[], graduation=[])
            r["exams"] = []
        self.generation = number
        r.update(generation=number, attempts=r["attempts"]+PRACTICE, steps=r["steps"]+steps,
                 examples=r["examples"]+steps*MINIBATCH, examplesPerSecond=round(steps*MINIBATCH/elapsed),
                 guidance=dict(**guidance, level=stage["level"], generation=number, stalled=stalled),
                 reward=dict(**original.summary(), focus=self.memory.focus, level=stage["level"], generation=number,
                             attempts=PRACTICE, passed=result["passed"], comparisons=PRACTICE,
                             improved=improved))
        # The first refit gets a quick recheck. After repeated exam misses
        # spend a normal practice cycle learning between full assessments.
        if (number - r.get("developmentGeneration", number - ASSESSMENT_INTERVAL) >= ASSESSMENT_INTERVAL
                or (needed and stage["successes"] >= stage["needed"])
                or (not correction and steps and r["current"]["qualified"] and stage["successes"] >= stage["needed"]
                    and r.get("examSetbacks", 0) < 2)):
            self.record()
        self.recall()
        self.checkpoint()
        for passed, (_, clip) in clips.items():
            self.replays[passed] = dict(clip, generation=number-1, frames=academy_replay.frames(clip["frames"]))
        self.times.append((time.perf_counter() - started, elapsed, steps > 0))
        r["throughput"] = throughput(self.times, self.pool.workers, kind="mechanics")
        r["throughput"]["practicePerMinute"] = PRACTICE * r["throughput"]["generationsPerMinute"]
        self.publish("learning")

    def qualify(self):
        stage, r = self.stage, self.report
        level = stage["level"]
        if (stage["successes"] < stage["needed"]
                or r.get("developmentGeneration") != self.generation
                or not self.skill.passes(r["current"], DEVELOPMENT, self.skill.levels[level-1], self.skill.deadline)
                or any(not s["qualified"] for s in r["exams"] + stage["retention"] + stage["graduation"])):
            return False
        correction = correcting(stage)
        if correction and not readiness_due(stage):
            return False
        frozen = deepcopy(self.model).cpu().eval()
        if correction:
            correction["checking"] = True
            self.publish("learning")
            result = self.evaluate(frozen, self.seed(30 + correction["level"], self.generation),
                                   DEVELOPMENT, level=correction["level"])
            record_readiness(stage, result, self.generation)
            self.checkpoint()
            self.publish("learning")
            if not result["qualified"]:
                return False
        if not r["exams"] and ("lastExam" in r or "correction" in stage):
            r.pop("lastExam", None)
            stage.pop("correction", None)
            self.checkpoint()
        self.publish("exam")
        for i in range(len(r["exams"]), len(self.skill.exams)):
            result = self.evaluate(frozen, self.seed(10+i, self.generation), EXAM, variant=i)
            r["exams"].append(result)
            self.checkpoint()
            self.publish("exam")
            if not result["qualified"]:
                return False
        for old in range(len(stage["retention"])+1, level):
            result = self.evaluate(frozen, self.seed(20+old, self.generation), DEVELOPMENT, level=old)
            stage["retention"].append(dict(**result, level=old, name=self.skill.levels[old-1].name))
            if not result["qualified"] and level < len(self.skill.levels):
                stage["rehearse"] = dict(level=old, through=self.generation + ASSESSMENT_INTERVAL)
            note_retest(stage, stage["retention"][-1], self.generation,
                        target=ASSESSMENT_INTERVAL * PRACTICE // 2)
            self.checkpoint()
            self.publish("exam")
            if not result["qualified"]:
                return False
        if level == len(self.skill.levels):
            for i in range(len(stage["graduation"]), len(self.skill.exams)):
                seed = (1 << 192) | secrets.randbits(192)
                result = self.evaluate(frozen, seed, EXAM, variant=i)
                result.update(seed=str(seed), qualified=self.skill.graduation_passes(result, EXAM))
                stage["graduation"].append(result)
                self.checkpoint()
                self.publish("exam")
                if not result["qualified"]:
                    return False
        if not self.skill.can_advance(stage, r["current"], None, r["blind"], r["exams"], DEVELOPMENT, EXAM):
            raise ValueError("Insufficient evidence for a mechanic certificate")
        stage["cleared"].append(completed(stage, self.generation, r["exams"]))
        self.checkpoint()
        return True

    def advance(self):
        level = self.stage["level"]
        if len(self.stage["cleared"]) != level:
            return False
        r = self.report
        if (r.get("developmentGeneration") != self.generation
                or not self.skill.can_advance(self.stage, r["current"], None, r["blind"], r["exams"], DEVELOPMENT, EXAM)):
            raise ValueError("Cannot advance an uncertified mechanic")
        path = self.path.with_name(f"level-{level}.pt")
        if not path.exists():
            self.checkpoint(path)
        certified = torch.load(path, map_location="cpu", weights_only=True)
        _upgrade(certified["model"])
        weights = self.model.state_dict()
        if (certified["format"] != FORMAT or certified["run"] != self.run_id
                or certified["key"] != self.key or certified["report"]["generation"] != self.generation
                or certified["report"]["exams"] != r["exams"]
                or certified["report"]["curriculum"] != self.stage
                or weights.keys() != certified["model"].keys()
                or any(not torch.equal(v.cpu(), certified["model"][k]) for k, v in weights.items())):
            raise ValueError("The stored mechanic does not match its qualification")
        if level == len(self.skill.levels):
            self.model.certificates[self.key] = academy_recall.Certificate(path, self.run_id, self.generation)
            return True
        self.stage = lesson(level + 1, self.stage["cleared"], self.skill.levels)
        self.times.clear()
        self.replays.clear()
        self.memory = PracticeMemory()
        for name in ("best", "bestGeneration", "reward", "blind", "current", "developmentGeneration",
                     "throughput", "guidance", "examSetbacks"):
            r.pop(name, None)
        r.update(curriculum=self.stage, exams=[], history=[])
        self.checkpoint()
        return False

    def run(self, watch):
        try:
            for key in ORDER[1:]:
                self.begin(key)
                while not self.advance():
                    self.prepare()
                    if self.qualify():
                        continue
                    self.check()
                    self.update()
                    if not watch:
                        raise Paused()
            self.report["suite"] = roadmap(self.key, finished=True)
            self.publish("mastered")
        except Paused:
            self.restore(self.path)
            self.publish("paused")
        except (MemoryPressure, MemoryError) as error:
            (self.folder / "paused").touch()
            self.pool.close()
            print(f"Pausing Academy for memory safety: {error}", flush=True)
            if self.path.exists():
                self.restore(self.path)
            self.publish("paused", pauseReason="memory")
        except Exception:
            self.publish("error")
            raise
        finally:
            self.pool.close()
