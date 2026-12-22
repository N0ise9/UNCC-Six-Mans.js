"""One fresh 15 Hz Academy mechanics attempt, without any legacy policies."""
from math import cos, dist, isfinite, sin
from random import Random

import numpy as np

from academy_metrics import Precision
from arena import Controls
from controller import Controller
import neural_drills
import neural_entries
from neural_examples import PROPOSALS
from neural_features import CHANNELS, INPUTS, WIDTH, History, commands, labels, pass_role
from neural_joint import FOLLOW_TICKS
from neural_kickoff import kickoff_target
from neural_play import ScriptedTeam
from neural_tactics import pass_controls
from neural_trials import CoreAttempt
from neural_variation import vary
from neural_watch import SKILLS, _prepare
from simulation import Simulation, rs


def _start(skill, size, seed, difficulty):
    if (skill not in SKILLS or type(size) is not int or size not in (1, 2, 3)
            or (skill == "joint_pass" and size < 2) or type(seed) is not int or seed < 0
            or type(difficulty) not in (float, int) or not 0 <= difficulty <= 1):
        raise ValueError("Invalid Academy mechanics course")
    # Same physics and seeded variation as Watch, preserving full-width Academy
    # seed domains. Never consult the other trainer's status or model files.
    sim, drill, passing, *_ = _prepare(skill, size, seed, difficulty, {}, Simulation(seed, size))
    vary(sim, 0, skill, Random(seed ^ 392081), passing.drill if passing else drill)
    return sim, drill, passing


class _Proposal:
    """Cold-start candidates. Verify the exact discrete inputs in the same simulator."""

    def __init__(self, skill, initial, passing, rng):
        self.skill, self.initial, self.passing = skill, initial, passing
        self.driver = Controller()
        if skill in neural_drills.MODULES:
            self.plan = neural_drills.MODULES[skill].demonstration(skill, initial, rng)
        self.lead = rng.uniform(.4, .5)

    def command(self, tick, slot, frame):
        if self.passing:
            drill = self.passing.drill
            if slot == 0:
                return pass_controls(drill, True, tick, 0, frame)
            if slot != drill.outlet:
                return self.driver.drive(frame, "cover")
            # Match the incoming ball's speed as it catches the receiver.
            car = frame.me
            u, v = cos(car.yaw), sin(car.yaw)
            gap = (car.pos[0] - frame.ball[0])*u + (car.pos[1] - frame.ball[1])*v
            speed = (frame.velocity[0] - car.vel[0])*u + (frame.velocity[1] - car.vel[1])*v
            run = self.passing.released and (gap <= 0 or speed > 300 and gap < speed * self.lead)
            return Controls(float(run))
        if self.skill in neural_drills.MODULES:
            if tick >= len(self.plan):
                return Controls()
            command = self.plan[tick]
            return command(frame) if callable(command) else command
        if self.skill in PROPOSALS:
            if self.initial.ball[2] < 260:  # Full floor approach before the climb or launch.
                return neural_entries.pilot(self.skill, frame, tick)
            return PROPOSALS[self.skill](frame)
        if self.skill == "kickoff":
            return kickoff_target(frame, self.initial, frame.time) or Controls()
        return self.driver.drive(frame, "strike" if self.skill == "ground" else "challenge")


def _choices(values, count):
    a = np.asarray(values)
    if (a.shape != (count, len(CHANNELS)) or a.dtype.kind not in "iu"
            or (a < 0).any() or (a[:, :5] > 2).any() or (a[:, 5:] > 1).any()):
        raise ValueError("Expected eight valid action indices per learning car")
    return a


def _core_progress(trial, after):
    """Feedback on learner-caused events before a first complete core result."""
    if trial.skill == "recovery":
        if not trial.righted:
            return 0.  # Angular momentum alone can temporarily level the wheels.
        return .45 * min(1., trial.righted) + .2 * trial.stable + .2 * (
            trial.stable and trial.landing is not None)
    if trial.skill == "kickoff" and trial.contact is not None:
        return .85
    initial = trial.start
    distance = max(1., dist(initial.me.pos, initial.ball))
    # Both closing the gap and moving the car matter on an incoming shot.
    approach = max(0., min(1., dist(initial.me.pos, after.me.pos) / distance,
                          1 - (dist(after.me.pos, after.ball) - 130) / distance))
    return (.12 * trial.adjusted + .08 * trial.accelerated + .10 * trial.launched
            + .12 * trial.aimed + .42 * approach * (trial.adjusted or trial.accelerated))


class _Motion:
    """Measure fuel cost over the actual path and brief reversals of car rotation."""

    def __init__(self):
        self.path = self.fuel = self.reversal = self.turn = 0.
        self.burn_until, self.boosting = 0., False

    def observe(self, before, after, command):
        car, new = before.me, after.me
        if car.demolished or new.demolished:
            return
        self.path += dist(car.pos, new.pos)
        # A pickup can hide fuel spent during a short pulse of boost.
        if command.boost and not self.boosting:
            self.burn_until = before.time + rs.RLConst.BOOST_MIN_TIME
        self.boosting = command.boost
        dt = after.time - before.time
        burn = dt if command.boost else min(dt, max(0., self.burn_until - before.time))
        self.fuel += max(car.boost - new.boost, min(car.boost, burn * rs.RLConst.BOOST_USED_PER_SECOND))
        for old, now in zip(car.angular, new.angular):
            # Wheels settling on the ground can oscillate around zero. Ignore
            # the first 0.1 rad/s on each axis when measuring reversals.
            a, b = max(0., abs(old) - .1), max(0., abs(now) - .1)
            self.turn += a + b
            if old * now < 0:
                self.reversal += 2 * min(a, b)

    def quality(self):
        # Sustained spins and intentional flips are valid in the air. Penalize
        # oscillation rather than requiring every mechanic to end upright.
        return self.path / max(1., self.path + 15*self.fuel), 1 - self.reversal / max(1., self.turn)


def episode(skill: str, size: int, seed: int, difficulty: float, act=None):
    """Score one attempt. Only act=None permits a scripted demonstration.

    The policy controls slot zero, and every teammate in joint passing.
    Rows are time-major, then Blue slot order. Each uses the current features
    and the same two-decision lookback as the eight-channel policy.
    """
    sim, drill, passing = _start(skill, size, seed, difficulty)
    slots = tuple(range(0, 2*size, 2)) if passing else (0,)
    histories = [History(pass_role(passing.drill, i) if passing else skill) for i in slots]
    reset = [0] * len(slots)
    motion = [_Motion() for _ in slots]
    rng = Random(f"academy-field/{seed}")
    opponents = ScriptedTeam(rng.choice(("aggressive", "control", "defensive")))
    partners = ScriptedTeam(rng.choice(("control", "defensive")))
    # Keep all legal kickoff spawns intact. Vary how the other team attacks
    # the ball, including a quick flip and a delayed challenge.
    kickoff_delay = rng.choice((None, 0, 0, 1, 2))
    length = 90 if drill else 75
    limit = length + (FOLLOW_TICKS if passing else 0)
    states = np.empty((limit, len(slots), INPUTS), np.float32)
    actions = np.empty((limit, len(slots), len(CHANNELS)), np.int64)

    def frames(tick):
        return [sim.neural_frame(i, max(0, length-tick) / 15) for i in range(size*2)]

    start = before = frames(0)
    trial = CoreAttempt(skill, before[0]) if not drill and not passing else None
    precision = Precision(skill, before[0])
    teacher = _Proposal(skill, before[0], passing, Random(f"demo/{seed}")) if act is None else None
    controls = [None] * (2*size)
    progress = credit = 0.
    success = False
    for tick in range(limit):
        for row, slot in enumerate(slots):
            memory = histories[row]
            states[tick, row, :WIDTH] = memory.observe(before[slot], controls[slot])
            if memory.fresh:
                reset[row] = tick
            prior = max(reset[row], tick-2)
            states[tick, row, WIDTH:] = states[prior, row, :WIDTH]
        if teacher:
            proposals = (teacher.command(tick, i, before[i]) for i in slots)
            choice = [labels({key: getattr(c, key) for key in CHANNELS}) for c in proposals]
        else:
            choice = act(states[tick])
        actions[tick] = _choices(choice, len(slots))
        controls[1::2] = opponents(before[1::2], tick == 0)
        if not passing and size > 1:
            controls[2::2] = partners(before[2::2], tick == 0)
        if skill == "kickoff" and before[0].kickoff:
            for i in range(1, 2*size):
                if i % 2 and kickoff_delay is None:
                    continue
                delay = kickoff_delay if i % 2 else 0
                controls[i] = (Controls() if tick < delay else
                               kickoff_target(before[i], start[i], (tick-delay)/15) or controls[i])
        if drill and drill.override:
            drill.override(sim, controls, tick)
        # Write learners last. Environmental scripts can never steer them.
        for row, slot in enumerate(slots):
            controls[slot] = commands(actions[tick, row])
        goal = sim.step_neural(*controls)
        after = frames(tick + 1)
        done = goal or tick + 1 >= length
        precision.observe(before[0], after[0], controls[0])
        for m, slot in zip(motion, slots):
            m.observe(before[slot], after[slot], controls[slot])
        if drill:
            change, success = drill.step(sim, before[0], after[0], controls[0], done)
            credit += change
            progress = max(progress, credit)
            done |= drill.finished
        elif passing:
            _, done = passing.step(sim, before[::2], after[::2], controls[::2], done)
            if passing.receiver is not None and not passing.ticks and not goal:
                length = tick + 1 + FOLLOW_TICKS
                done = False
            received = passing.drill.success and passing.receiver == passing.drill.outlet // 2
            # The sender has to find a moving receiver. Require control or a
            # new useful play after that reception, beyond a first deflection.
            success = received and (passing.retained or passing.shot or passing.onward or passing.carried)
            progress = .25 * passing.released + .15 * passing.paid + .30 * received + .1 * passing.cushioned
        else:
            success = trial.observe(sim, 0, controls[0])
            progress = max(progress, _core_progress(trial, after[0]))
            done |= trial.closed
        if success or done:
            break
        before = after
    error = float(precision.error())
    if not isfinite(error) or error < 0 or not isfinite(progress):
        raise ValueError("Invalid simulated mechanics outcome")
    # In coordinated play a smooth sender cannot cover for a wasteful receiver.
    efficiency, stability = np.min([m.quality() for m in motion], axis=0)
    progress = 1. if success else min(.95, progress)
    return dict(success=bool(success), seconds=after[0].time, progress=progress, error=error,
                efficiency=float(efficiency) if progress else 0., stability=float(stability) if progress else 0.,
                states=states[:tick+1].reshape(-1, INPUTS).copy(),
                actions=actions[:tick+1].reshape(-1, len(CHANNELS)).copy())


def demonstration(skill, size, seed, difficulty):
    """Only a verified complete execution may seed the cold-start action pool."""
    result = episode(skill, size, seed, difficulty)
    return result if result["success"] else None
