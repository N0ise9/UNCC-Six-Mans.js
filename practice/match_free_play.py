"""Shared direct-control inference and independent offline RocketSim matches."""
from collections import Counter, deque
from dataclasses import replace
from math import hypot
from random import Random

import numpy as np

from arena import Controls
import match_creation
import match_freedom
import league_memory
from match_exchange import Exercise, Exchange, values as _values
from match_forecast import forecast
from match_choices import choices
from match_context import Context
from match_outcomes import Outcomes
from match_openings import Challenger, Opening
from match_policy import BASE_WIDTH, N, goal_lane, read
from match_priorities import Objectives, Verified
from match_regulation import BallDown, FLOOR, MAX_SECONDS, Regulation, SECONDS as REGULATION_SECONDS
from match_rollout import (FINISHES, MOTOR_HZ, STARTS, MatchTeam, _pickup, _potential,
                           finishing_start, reset)
from match_rotation import CONFLICT_COST, Rotation
from neural_kickoff import spawn_role
from simulation import Simulation


def _observation(f, context, role, last, key, opening, previous, reference):
    """Use the direct driver's executed controls for history, never the teacher's."""
    f = forecast(f)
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
    if reference is not None:
        x[-8:] = _values(reference)
    return x


def bootstrap(observation):
    """Pair one assisted pre-action state with its protected command, not the sample."""
    x = observation.copy()
    command = Controls(*map(float, x[-8:-3]), *map(bool, x[-3:]))
    x[-8:] = 0.
    x[BASE_WIDTH-N:BASE_WIDTH] = 0.  # previous tactic, including continuity weighting
    return x, command, 1.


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
    def __init__(self, weights, rng, *, home=None, foundation=None):
        self.weights, self.rng = weights, rng
        self.direct = isinstance(weights, match_freedom.Direct)
        self.design = self.direct and weights.design is not None
        self.pending_motion = self.pending_facts = None
        self.extended = False
        if self.design:
            if not weights.precision or rng is not None:
                raise ValueError("Expected a frozen precision design")
            shape = match_freedom.history_shape(weights.design)
            self.extended = shape == league_memory.SHAPE
            self.weights = replace(weights, motion_history=np.zeros(shape, np.float32))
        self.context = Context()
        self.senses = self.fast_obs = None
        if self.direct and weights.precision:
            from league_senses import Senses
            self.senses = Senses()
        self.sequence = self.move = None
        self.academy = None
        if self.direct and not self.design and weights.moves is not None and home is not None and foundation is not None:
            from match_rollout import Seat
            self.academy = Seat(home, foundation, None)
            self.counts, self.skills = Counter(), Counter()
        self.held = self.previous = Controls()
        self.last = self.key = self.opening = self.delta = None

    def match_summary(self):
        """Carry the completed main tick through a same-seat restart only."""
        if not self.extended:
            return None
        memory = self.weights.motion_history[league_memory.SHORT:]
        if self.pending_facts is not None:
            memory = league_memory.update_memory(memory, self.pending_facts)
        return memory[-1].copy()

    def resume_match(self, previous):
        if self.extended and previous is not None and previous.extended:
            self.weights.motion_history[-1] = previous.match_summary()

    def prepare(self, frame, assignment, proposal):
        if self.design:
            from league_design_cpu import motion
            last, window = self.last, self.weights.motion_history
            if last:
                changed = last.me.id != frame.me.id or last.me.team != frame.me.team or frame.time < last.time
                restart = (last.me.demolished != frame.me.demolished or frame.scores != last.scores
                           or (frame.kickoff and not last.kickoff))
            if last and (changed or restart or frame.time-last.time > .15):
                from league_senses import Senses
                carried = self.match_summary() if restart and not changed else None
                self.context, self.senses = Context(), Senses()
                self.sequence = self.move = self.opening = self.last = self.pending_motion = None
                self.pending_facts = None
                self.previous = Controls()
                window.fill(0.)
                if carried is not None:
                    window[-1] = carried
            elif self.pending_motion is not None:
                if self.extended:
                    prior = window[league_memory.SHORT:]
                    prior[:] = league_memory.update_memory(prior, self.pending_facts)
                    window = window[:league_memory.SHORT]
                window[:-1] = window[1:]
                window[-1] = self.pending_motion
        # The rank describes spawn geometry only. Keep it fixed through
        # the approach, including a team-relative left tie on either color.
        if not frame.kickoff:
            self.opening = None
        elif self.opening is None:
            self.opening = spawn_role(frame)
        x = _observation(frame, self.context, assignment, self.last, self.key,
                         self.opening, self.previous, None if self.direct else proposal)
        if self.senses is not None:
            self.senses.write(x, frame)
        if self.design:
            # Commit this sample at the next main observation. Both halves
            # of this decision use exactly the same prior main ticks.
            self.pending_motion = None if frame.me.demolished else motion(x)
            if self.extended:
                self.pending_facts = None if frame.me.demolished else league_memory.features(x)
        return x

    def step(self, frame, assignment, proposal, *, key=None, prepared=None):
        if self.weights is None:
            return proposal, None
        obs = self.prepare(frame, assignment, proposal) if prepared is None else prepared
        if self.direct:
            if self.weights.moves is not None and (not self.design or frame.kickoff):
                if self.sequence is None:
                    from match_moves import Sequence
                    self.sequence = Sequence()
                plan = key = None
                timed = False
                if self.academy is not None and not frame.kickoff:
                    motor = self.academy.motor
                    # The Academy is advising the same physical car. Its
                    # history must follow the executed controls even when a
                    # different branch won the previous decision.
                    motor.previous = self.previous
                    plan = self.academy.drive(frame, self.counts, self.skills, assignment)
                    key = self.academy.key
                    timed = motor.sequence is not None or motor.leap is not None
                self.held, record, self.move = self.sequence.choose(
                    self.weights, obs, frame, self.opening, self.rng, academy=plan, plan=key, timed=timed)
                if plan is not None:
                    motor.previous = self.held
                    followed = self.move is not None and self.move.taken and self.move.features[-2] < 0
                    # A rejected takeoff must not be followed by the release
                    # or second jump from an imaginary first press.
                    if self.held.jump != plan.jump or (timed and not followed):
                        motor.sequence = motor.leap = motor.second_jump = None
                        self.academy.left = 0
                        if self.sequence.run > 0:
                            self.sequence.run = 0
            else:
                # Designs retain the verified kickoff launches. Once play
                # opens, neither their library nor an old selector can take
                # over the design's controls or suppress a midpoint.
                self.sequence = self.move = None
                self.held, record = match_freedom.sample(self.weights, obs, self.rng)
            if self.senses is not None:
                self.fast_obs = obs if self.move is None or not self.move.taken else None
            self.last, self.previous = frame, self.held
            return self.held, record
        action, record = match_freedom.sample(self.weights, obs, self.rng)
        self.delta = _difference(proposal, action)
        self.last, self.key = frame, key
        # Use the sampled command directly at the decision boundary. Only
        # future packets need the deltas, and an unchanged proposal keeps
        # its original precision instead of round-tripping through float32.
        self.previous = proposal if self.delta is None else action
        return self.previous, record

    def midpoint(self, frame):
        """Refresh raw controls exactly once, without advancing the move clock."""
        obs, self.fast_obs = self.fast_obs, None
        if obs is not None and not frame.me.demolished:
            from league_precision import midpoint
            x = midpoint(obs, frame, self.held)
            self.held, _ = match_freedom.sample(self.weights, x, self.rng)
            self.previous = self.held
        return self.held

    def refine(self, frame, proposal):
        if self.direct:
            # executed() may just have recorded a brake pulse. Hold the
            # intended analog command separately for the rest of this step.
            return self.held
        self.previous = _apply(proposal, self.delta)
        return self.previous

    def executed(self, action):
        """Include any final pulse from the shared fractional-brake implementation."""
        self.previous = action
        if self.academy is not None:
            self.academy.motor.previous = action


def play(home, foundation, weights, size, side, start, seed, seconds, training, *, kickoff_test=False):
    """Return per-seat training paths or a deterministic, record-free comparison."""
    return next(_rollout(home, foundation, weights, size, side, start, seed, seconds, training, kickoff_test, 0))


def stream(home, foundation, weights, size, side, exercise, seed, window_ticks):
    """Suspend real regulation games only between decisions, keeping the arena alive."""
    if (not isinstance(exercise, Exercise) or exercise.source != "regulation"
            or type(window_ticks) is not int or window_ticks < 1):
        raise ValueError("Expected a regulation game and a positive window")
    return _rollout(home, foundation, weights, size, side, exercise, seed,
                    REGULATION_SECONDS, True, False, window_ticks)


def exam(home, foundation, weights, size, side, rival, seed, interval=180):
    """Deterministic regulation assessment. Yield progress without training windows."""
    if rival not in ("protected", "Nexto") or not isinstance(interval, int) or interval < 1:
        raise ValueError("Invalid regulation opponent or exam interval")
    return _rollout(home, foundation, weights, size, side,
                    Exercise("kickoff", "regulation", rival), seed,
                    REGULATION_SECONDS, False, False, 0, exam_interval=interval)


def _rollout(home, foundation, weights, size, side, start, seed, seconds, training, kickoff_test, window,
             *, exam_interval=0, contest=None, league=False, score_only=False, opening_probe=False):
    ticks = round(seconds*MOTOR_HZ)
    if side not in (0, 1) or ticks < 1:
        raise ValueError("A match needs a valid team and at least one decision")
    if kickoff_test and (training or start != "kickoff" or seconds != 6):
        raise ValueError("Kickoff probes require a dedicated six-second test")
    exercise = start if isinstance(start, Exercise) else None
    direct = isinstance(weights, match_freedom.Direct)
    if contest is not None and (not direct or not exercise or exercise.start is not contest
            or exercise.source != "contested" or exercise.rival != "Nexto" or window or kickoff_test
            or (not training and not contest.placement and contest.rival != "Nexto")):
        raise ValueError("Contested Academy requires a separate direct Nexto play")
    self_play = exercise is not None and exercise.rival == "self"
    restored = False
    clock = None
    instructor = bool(exercise and exercise.teacher)
    if instructor and (weights is not None or exercise.source != "retry" or self_play
                       or exercise.bootstrap or not training):
        raise ValueError("Instructor must be an isolated protected retake")
    if exercise:
        if exercise.source == "regulation":
            if (exercise.start != "kickoff" or seconds != REGULATION_SECONDS
                    or (not window and not exam_interval and exercise.rival not in ("protected", "standard")) or exercise.bootstrap
                    or (exercise.rival in ("standard", "self")) != (exercise.weights is not None)):
                raise ValueError("Invalid regulation match")
            clock = Regulation(MOTOR_HZ)
        if (not (training or exam_interval) or (weights is None and not instructor) or (clock is None and seconds > 12)
                or exercise.rival not in ("protected", "standard", "Nexto", "self")
                or self_play and not (direct and isinstance(exercise.weights, match_freedom.Direct)
                                     or (window or exercise.source == "retry") and not direct
                                     and isinstance(exercise.weights, tuple))):
            raise ValueError("Invalid independent training field")
        start = exercise.start
        restored = not isinstance(start, str)
    if league and not (direct and not training and not window and exam_interval and clock
                       and foundation is None and exercise.rival in ("Nexto", "self")):
        raise ValueError("Fast feedback requires an autonomous league exam")
    if score_only and not league:
        raise ValueError("Score-only evaluation requires a league exam")
    if opening_probe and not (league and score_only and self_play):
        raise ValueError("An opening probe requires two frozen drivers")
    if not restored and start not in STARTS and (not training or start not in FINISHES + match_creation.STARTS):
        raise ValueError("Invalid opening for direct play")
    sim = Simulation(seed, size, reference=not training, stable_pickups=not training)
    if not training and not sim.stable_pickups:
        raise RuntimeError("Cannot verify boost pickup order for the matched benchmark")
    teacher = None if direct else MatchTeam(home, foundation)
    native = kickoff_test or (exercise is not None and exercise.rival == "Nexto")
    shadow = None
    if self_play:
        rival_rotation = Rotation()
        if not direct:
            opponent = MatchTeam(home, foundation)
    elif native:
        import match_opponents
        opponent = match_opponents.opponent(contest.rival if contest else "Nexto", home, sim,
                                            range(1-side, 2*size, 2))
    elif exercise and exercise.rival == "standard":
        if exercise.weights is None:
            raise ValueError("Missing Standard policy")
        opponent = MatchTeam(home, exercise.weights)
    else:
        opponent = MatchTeam(home, foundation)
    if exercise and not direct and not clock and not instructor and exercise.rival != "protected":
        shadow = MatchTeam(home, foundation)
    exchange = Exchange(side, shadow) if exercise and not direct and not clock and not instructor else None
    labels = [] if exchange and exercise.bootstrap else None
    slots = range(side, 2*size, 2)
    commands = [Controls()]*(2*size)
    rotation = Rotation()
    rng = np.random.default_rng(seed) if training and weights is not None else None
    paths = [match_freedom.Path() for _ in slots] if rng is not None else []
    # Only successful, causally attributed training movements enter retention.
    # Teacher runs have neither an exploratory actor nor PPO trajectories.
    collect = bool(window or exercise and exercise.source in ("retry", "lan", "replay")
                   or contest and training)
    events = []
    issued_controls = [[] for _ in slots]
    examples = [[] for _ in slots] if instructor else None
    # A full-speed sparring opponent can supply successful alternatives even
    # when Norm fails for an entire game. Never observe an evaluation run.
    mentor = bool(window and direct and native)
    mentor_events, mentor_rows = [], [[] for _ in slots]
    counts = Counter(dict.fromkeys(("games", "wins", "draws", "losses", "goalsFor", "goalsAgainst",
                                    "touches", "shots", "saves", "ownGoalTouches", "decisions",
                                    "changed", "jumps", "boosts", "handbrakes"), 0))
    picked = Counter()
    sim._arena.set_boost_pickup_callback(_pickup, picked)
    score = [0, 0]
    kickoffs = Counter()
    shot_goals = 0
    review = None
    if window:
        from match_self_review import Review
        review = Review(side, exercise.rival)
    observed = deque(maxlen=180) if window and direct and exercise.monitor else None
    previous = Counter()
    first_tick = 0
    retry = exercise and exercise.source == "retry" and hasattr(start, "remaining")
    prior = tuple(start.scores) if retry else (0, 0)
    # A training window's duration isn't the scoreboard. Include both full
    # starts and later kickoffs. Keep time frozen until the first collision.
    window_clock = start.remaining if retry else seconds
    if contest:
        window_clock = contest.remaining
    paused_ticks = 0
    if not clock and start == "kickoff":
        timer = Random(seed ^ (1 << 127))
        window_clock = (timer.randrange(12, REGULATION_SECONDS)
                        if training and timer.randrange(2) else REGULATION_SECONDS)

    def chunk(complete):
        # Counters used by delayed attribution stay cumulative in the arena.
        # Send just this update's new experience and a separate game summary.
        counts["goalsFor"], counts["goalsAgainst"] = score[side], score[1-side]
        delta = counts.copy()
        delta.subtract(previous)
        previous.update(delta)
        trace = {}
        if observed is not None:
            trace["observations"] = list(observed)
            observed.clear()
        if mentor and mentor_events:
            trace["mentor"] = dict(source="regulation", sparring=True, firstTick=first_tick,
                                   examples=mentor_rows, events=mentor_events)
        return dict(paths=paths, counts=delta, complete=complete, source="regulation", **trace,
                    mode=size, side=side, rival=exercise.rival, firstTick=first_tick,
                    regulation=clock.report(), remaining=clock.remaining, overtime=clock.overtime,
                    score=tuple(score), touches=counts["touches"],
                    events=events, commands=issued_controls,
                    reviews=review.finish() if review is not None else [])

    def refine(tick, frames):
        # A fast bounce can leave the ground again before the next 15 Hz
        # decision. Stop physics on that exact frame, before any later goal.
        if clock and clock.live_zero and frames[0].ball[2] <= FLOOR:
            raise BallDown
        # Reference controllers see the physical result, not an imagined
        # trajectory. Nothing filters the learner's final eight channels.
        if teacher is not None:
            teacher.correct(frames, side, commands)
        if not native and (not self_play or not direct):
            opponent.correct(frames, 1-side, commands)
            if self_play:
                for slot, rival in zip(range(1-side, 2*size, 2), rivals):
                    commands[slot] = rival.refine(frames[slot], commands[slot])
            if challenger:
                challenger.apply(frames, commands)
        if exchange:
            exchange.refine(frames)
        if direct and tick == 4:
            for slot, driver in zip(slots, drivers):
                if driver.fast_obs is not None:
                    commands[slot] = driver.midpoint(frames[slot])
            if self_play:
                for slot, rival in zip(range(1-side, 2*size, 2), rivals):
                    if rival.fast_obs is not None:
                        commands[slot] = rival.midpoint(frames[slot])
        if not direct:
            for slot, driver in zip(slots, drivers):
                commands[slot] = driver.refine(frames[slot], commands[slot])
        return commands

    def credit(i, when, amount):
        # Outcomes attributes delayed passes, shots and own goals to the
        # exact 15 Hz decision that made the contact, never a later command.
        if paths:
            if when < first_tick:
                raise RuntimeError("Late credit crossed a completed policy update")
            record, reward, done = paths[i][when-first_tick]
            paths[i][when-first_tick] = record, reward+amount, done
        counts["reward"] += amount/size

    def receive(i, when):
        if (i, when) in outlets:
            credit(i, when, .04)
            counts["preparedReceives"] += 1

    fresh = True
    drivers, rivals = [], []
    for tick in range(MAX_SECONDS*MOTOR_HZ if clock else ticks):
        if exam_interval and tick and tick % exam_interval == 0:
            # Keep the arena, controllers and clock alive while training advances.
            yield dict(remaining=clock.remaining, overtime=clock.overtime)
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
            outcomes = Objectives(side) if direct else Outcomes(side)
            outlets = set()
            last_touch = tick-43
            last_contact, shot_in_flight = None, False
            rotation.clear()
            last_drivers, last_rivals = drivers, rivals
            drivers = [Adapter(weights, rng, home=home, foundation=foundation) for _ in slots]
            for current, old_driver in zip(drivers, last_drivers):
                current.resume_match(old_driver)
            if mentor:
                observers = [Adapter(None, None) for _ in slots]
                mentor_checks, mentor_counts, mentor_roles = Outcomes(1-side), Counter(), Rotation()
            if self_play:
                rival_rotation.clear()
                rivals = [Adapter(exercise.weights, None, home=home, foundation=foundation) for _ in slots]
                for current, old_driver in zip(rivals, last_rivals):
                    current.resume_match(old_driver)

        remaining = clock.remaining if clock else max(0., window_clock-(tick-paused_ticks)/MOTOR_HZ)
        scoreboard = (prior[0]+score[0], prior[1]+score[1])
        frames = [replace(sim.neural_frame(i, remaining), scores=scoreboard)
                  for i in range(2*size)]
        ours = frames[side::2]
        first = ours[0]
        if fresh:
            opening = Opening(frames, side, tick) if first.kickoff else None
            if opening_probe:
                taker = ours[opening.taker].me
                spawn = round(taker.pos[0]*taker.direction)
            challenger = None
            if (opening and exercise and (exercise.source == "varied" or retry)
                    and exercise.rival in ("standard", "protected")):
                challenger = Challenger(frames, 1-side, seed+tick)
        references = teacher(ours, fresh) if teacher is not None else [None]*size
        if exchange:
            exchange.observe(sim, frames, tick, fresh, references)
        theirs = frames[1-side::2]
        if self_play:
            assignments = {}
            if size > 1:
                view = forecast(theirs[0]) if direct else theirs[0]
                assignments, _ = rival_rotation.observe(view, goal_lane(view, side), Counter())
            proposals = [None]*size if direct else opponent(theirs, fresh)
            tactics = [None]*size if direct else [s.key for s in opponent.seats]
            commands[1-side::2] = [r.step(f, assignments.get(f.me.id), p, key=k)[0]
                                   for f, r, p, k in zip(theirs, rivals, proposals, tactics, strict=True)]
        else:
            commands[1-side::2] = opponent(theirs, fresh)
        # The teacher can hold a tactic across several decisions. Read
        # current roles every time and charge the approach *before* this tick.
        roles = {}
        if size > 1:
            view = forecast(first) if direct else first
            roles, extra = rotation.observe(view, goal_lane(view, 1-side), counts)
            if not fresh and not direct:
                for i, f in enumerate(ours):
                    if f.me.id in extra:
                        credit(i, tick-1, -CONFLICT_COST)
        prepared = [None]*size
        # Never split a delayed reward. Outcomes' oldest possible payer is
        # 42 decisions before confirmation. A reset closes every old play.
        if (window and tick-first_tick >= window
                and (fresh or opening is None and tick-last_touch > 42)):
            for i, (driver, f) in enumerate(zip(drivers, ours)):
                if not paths[i][-1][2]:
                    obs = driver.prepare(f, roles.get(f.me.id), references[i])
                    prepared[i] = obs
                    paths[i].next_value = float(match_freedom.output_for(weights, obs)[-1])
            weights = yield chunk(False)
            if weights is None or isinstance(weights, match_freedom.Direct) != direct:
                raise ValueError("Cannot switch driver type during a match")
            for driver in drivers:
                driver.weights = weights
            paths = [match_freedom.Path() for _ in slots]
            events, issued_controls = [], [[] for _ in slots]
            mentor_events, mentor_rows = [], [[] for _ in slots]
            first_tick = tick
        if mentor:
            assignments = {}
            if size > 1:
                view = forecast(theirs[0])
                assignments, _ = mentor_roles.observe(view, goal_lane(view, side), Counter())
            for i, (f, driver, cmd) in enumerate(zip(theirs, observers, commands[1-side::2], strict=True)):
                state = driver.prepare(f, assignments.get(f.me.id), None)
                mentor_rows[i].append((state, cmd, 1.))
                driver.previous, driver.last = cmd, f
        if observed is not None and not (tick-first_tick) % 2:
            # The learner already stores the precise input, action and return.
            # Only retain the matching field geometry for the first seat.
            observed.append((tick, replace(first, pads=(), prediction=())))
        if review is not None:
            review.observe(sim, frames, tick, fresh)
        records = []
        keys = [s.key for s in teacher.seats] if teacher is not None else [None]*size
        for i, slot in enumerate(slots):
            f, ref = ours[i], references[i]
            action, record = drivers[i].step(f, roles.get(f.me.id), ref, key=keys[i], prepared=prepared[i])
            if instructor:
                state = drivers[i].prepare(f, roles.get(f.me.id), None)
                drivers[i].last = f
                examples[i].append((state, action, 1.))
            elif collect:
                issued_controls[i].append(action)
            commands[slot] = action
            records.append(record)
            counts["decisions"] += 1
            if ref is not None:
                counts["changed"] += int(action != ref)
                counts["jumpChanges"] += int(action.jump != ref.jump)
                counts["boostChanges"] += int(action.boost != ref.boost)
                counts["handbrakeChanges"] += int(action.handbrake != ref.handbrake)
                if labels is not None and not f.me.demolished and len(labels) < 540:
                    labels.append(bootstrap(record[0]))
            counts["jumps"] += int(action.jump)
            counts["boosts"] += int(action.boost)
            counts["handbrakes"] += int(action.handbrake)

        if challenger:
            challenger.apply(frames, commands)
        picked.clear()
        if exchange:
            issued = tuple(commands)
            lost = counts["giveaways"]
        try:
            if league and not clock.live_zero:
                # The only mid-window decision is at tick 4. At zero the
                # ball can end the game at any tick, so keep full feedback.
                goal = sim.step_neural(*commands, refine=refine, midpoint_only=True)
            else:
                goal = sim.step_neural(*commands, refine=refine)
        except BallDown:
            goal = False
        after = [sim.frame(i) for i in range(2*size)]
        end = after[side]
        score[0] += end.scores[0]
        score[1] += end.scores[1]
        if clock:
            clock.advance(end, score)
        elif end.kickoff:
            paused_ticks += 1
        finished = clock.done if clock else tick == ticks-1 or bool((retry or contest) and goal)
        restart = clock.restart if clock else goal
        if score_only:
            if opening_probe and opening.step(tick, after, sim.opening_hits, kickoffs, lambda *_: None):
                # Deliberately no regulation score. A calibration can never
                # be accepted as a game by league_exam._score.
                kickoffs["takerContested"] = int(opening.taker_contested(sim.opening_hits))
                yield dict(spawn=spawn, kickoffs=kickoffs)
                return
            # No score-only worker supplies rewards, demonstrations or
            # skill records. Carry the actual inputs across the boundary,
            # including fractional brake pulses, on both teams.
            for i, slot in enumerate(slots):
                drivers[i].executed(Controls(*_values(sim._cars[slot].get_controls())))
                if self_play:
                    rivals[i].executed(Controls(*_values(sim._cars[2*i+1-side].get_controls())))
            if finished:
                break
            fresh = restart
            continue
        if direct:
            # A short rehearsal is never a match win. Every real goal counts,
            # including the last goal of regulation and the overtime winner.
            result = 0
            if clock and finished:
                result = int(score[side] > score[1-side]) - int(score[side] < score[1-side])
            after[side] = sim.neural_frame(side)
            bonuses = outcomes.step(frames, after, tick, counts, credit,
                                    terminal=bool(clock and (restart or finished) or contest and finished),
                                    result=result)
            verified = outcomes.verified
            shared = 0.
        else:
            verified = Verified() if collect or exam_interval else None
            bonuses = outcomes.step(frames, after, keys, tick, counts, original=credit, receive=receive,
                                    verified=verified)
            shared = 4.*(end.scores[side]-end.scores[1-side]) - _potential(first)
            if not goal and not (clock and (restart or finished)):
                shared += _potential(end)
            if finished:
                shared += 1.25*((score[side] > score[1-side]) - (score[side] < score[1-side]))
        if window or exam_interval:
            # Confirmation may arrive after release, even on the frame a
            # defender blocks the shot. Only the uninterrupted flight counts.
            if any(f.touched for f in after):
                last_contact, shot_in_flight = tick, False
            if verified.shot is not None:
                shot_in_flight = last_contact == verified.shot[1]
            if shot_in_flight and end.scores[side]:
                shot_goals += 1
        if mentor:
            witnessed = Verified()
            mentor_checks.step(frames, after, [None]*size, tick, mentor_counts, verified=witnessed)
            witnessed.append_to(mentor_events)
            if end.scores[side]:
                mentor_events.append((tick, 0, "conceded"))
        if collect:
            verified.append_to(events)
            if end.scores[1-side]:
                events.append((tick, 0, "conceded"))
        if self_play:
            for i, rival in enumerate(rivals):
                rival.executed(Controls(*_values(sim._cars[2*i+1-side].get_controls())))
        if exchange:
            executed = tuple(Controls(*_values(car.get_controls())) for car in sim._cars)
            exchange.step(tick, frames, after, issued, end.scores[1-side] or counts["giveaways"] > lost,
                          executed=executed)
        if any(f.touched for f in after[side::2]):
            last_touch = tick
        release = size > 1 and last_touch == tick
        for i, slot in enumerate(slots):
            f, a = ours[i], after[slot]
            seat = teacher.seats[i] if teacher is not None else None
            reward = shared+bonuses[i]
            outlets.discard((i, tick-42))
            if (seat is not None and release and not a.touched and seat.assignment and seat.assignment.rank
                    and not seat.assignment.yielding and not f.me.demolished
                    and seat.key in ("positioning", "joint_pass", "pathing", "defense")):
                outlets.add((i, tick))
            car = sim._cars[slot]
            pickups, large = picked[car.id], picked["large", car.id]
            counts["boostPickups"] += pickups
            counts["largeBoostPickups"] += large
            # A low-boost detour, landing or empty boost press must not
            # outweigh the result of the challenge on the opening approach.
            if (seat is not None and not f.kickoff and f.me.boost < 30.
                    and a.me.boost > f.me.boost and not seat.danger):
                reward += .015*pickups + .04*large
            demo = a.me.demolished and not f.me.demolished
            if demo and not direct:
                reward -= .14
            if (not direct and not f.kickoff and a.me.grounded and not f.me.grounded
                    and f.me.pos[2] > 20 and hypot(*a.me.vel) > 850):
                reward += .015
            if not direct and not f.kickoff and a.me.boost < 1. and commands[slot].boost:
                reward -= .001
            if paths:
                paths[i].append((records[i], reward, restart or (demo and not direct) or finished))
            counts["reward"] += reward/size
            # Fractional braking can have changed the last physical input.
            drivers[i].executed(executed[slot] if exchange else Controls(*_values(car.get_controls())))
        if opening and opening.step(tick, after, sim.opening_hits, kickoffs, credit):
            opening = None
            if kickoff_test:
                break
        if contest:
            contest.observe(tick, frames, after, verified, picked[sim._cars[side].id], commands[side])
        if review is not None:
            review.step(tick, after, counts, kickoffs)
        if finished:
            break
        fresh = restart
    else:
        raise RuntimeError("Match clock exceeded its simulation budget")

    ours, theirs = score[side], score[1-side]
    counts["goalsFor"], counts["goalsAgainst"] = ours, theirs
    counts["games"] = 1
    counts["wins" if ours > theirs else "losses" if ours < theirs else "draws"] = 1
    result = dict(paths=paths, counts=counts)
    if kickoffs:
        result["kickoffs"] = kickoffs
    if exercise:
        result.update(source=exercise.source, rival=exercise.rival, mode=size)
    if clock:
        result["regulation"] = clock.report()
    if exam_interval:
        # The promotion check must verify the team that actually played.
        # Exams finish here, outside the streaming training chunk above.
        result["side"] = side
    if exchange:
        result.update(exchange.finish())
    if instructor:
        result.update(examples=examples, events=events)
    elif collect:
        result.update(commands=issued_controls, events=events)
    if labels is not None:
        result["bootstrap"] = labels
    if window:
        result = chunk(True)
    if window or exam_interval and not score_only:
        # Use cumulative team counters, not the final training window's delta.
        keys = ("openTouches", "shots", "saves", "pressureWins", "ownGoalTouches")
        if direct:
            keys += ("ourPossessions", "theirPossessions")
        stats = {key: int(counts[key]) for key in keys}
        stats.update(kickoffWins=int(kickoffs["wins"]), kickoffAttempts=int(kickoffs["games"]),
                     trackedShots=stats["shots"], shotGoals=shot_goals)
        result["finalStats"] = stats
    yield result
