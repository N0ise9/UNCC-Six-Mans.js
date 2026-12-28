"""Short, uninterrupted RocketSim scrimmages. The policies never receive the start type."""
from collections import Counter
from dataclasses import replace
from math import atan2, cos, dist, hypot, sin
from time import perf_counter

import numpy as np

from academy_suite import ORDER
from arena import Controls
from controller import Controller
from match_context import measure
from match_execution import AIM, LEAD, STEER, TIMING, _PAD, axes, draw, approach
import match_attack
from match_contact import Jump
from match_anticipation import next_play, screen
import match_creation
from match_own_goal import protect
import match_rehearsal
import match_touch
from match_finishing import FinishWindow
import match_opponents
from match_outcomes import EXTRA_COUNTS, Outcomes
from match_choices import choices
from match_demonstrations import Demonstrations
from match_plans import PLAN_WIDTH
from match_routes import ROUTE_WIDTH, quick_route, safe_detour
from match_policy import WIDTH, decide, goal_lane
from match_rotation import CONFLICT_COST, SIGNALS, Rotation
from match_support import support_target
from neural_kickoff import spawn_role
from match_guard import incoming
from simulation import Simulation

MOTOR_HZ, CONTROL_HZ = 15, 120
STARTS = ("kickoff", "attack", "defend", "midfield", "loft", "transition")
COUNTS = ("games", "wins", "draws", "losses", "goalsFor", "goalsAgainst", "touches",
          "shots", "saves", "boostPickups", "largeBoostPickups", "decisions", "actions", "chains", "openTouches",
          "teamPlays", "doubleCommits", "driveGoals", "longDecisions",
          "controlTicks", "brakeRequests", "brakeTicks", "plansConsidered", "plannedDecisions",
          "executionDecisions", "ownGoalInterventions", "creationStarts", "finishingStarts", "finishingTouches", "finishingShots",
          "finishingGoals", "rotationSamples",
          "crowdedTicks", "extraChallengers", "yields", "supportDecisions", "preparedReceives",
          *match_touch.COUNTS, *EXTRA_COUNTS)


FINISHES = ("cutback", "cross")


def _steering_room(dx, dy, vx, vy, angle, speed):
    """Minimum miss distance for coasting or accelerating straight ahead.

    Keep a margin around the hitboxes for drag, ground friction and the
    difference between this quick screen and RocketSim's actual acceleration.
    """
    fx, fy = cos(angle), sin(angle)
    margin = float("inf")
    for i in range(1, 41):
        t = i/15.
        x, y = dx+vx*t, dy+vy*t
        along, across = x*fx+y*fy, y*fx-x*fy
        coast = min(t, speed/525.)
        drift = coast*(speed-262.5*coast)
        burn = min(t, (2300.-speed)/1450.)
        boost = burn*(speed+725.*burn)+2300.*(t-burn)
        margin = min(margin, hypot(along-drift, across), hypot(along-boost, across))
    return margin


def finishing_start(sim, side, start):
    """Live scrimmage after a loose ball or cross. No forced shots or touches."""
    import RocketSim as rs
    sim._begin(False)
    rand = sim._random
    d = 1-2*side
    wing = rand.choice((-1, 1))
    cross = start == "cross"
    # Ball travels across the face of goal or back toward the attacker.
    # It cannot score straight from the initial velocity.
    x = wing*rand.uniform(630 if cross else 50, 1880)
    y = rand.uniform(1880., 3150.)
    vx = -wing*rand.uniform(550., 1260.) if cross else rand.uniform(-275., 275.)
    vy = rand.uniform(-230., 0.)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(d*x, d*y, rs.RLConst.BALL_REST_Z),
                                            vel=rs.Vec(d*vx, d*vy, rand.uniform(0, 510 if cross else 90))))

    def place(slot, px, py, tx, ty, angle, speed):
        yaw = atan2(d*(ty-py), d*(tx-px)) + angle
        sim._cars[slot].set_state(rs.CarState(pos=rs.Vec(d*px, d*py, 17),
                                  vel=rs.Vec(speed*cos(yaw), speed*sin(yaw), 0.),
                                  rot_mat=rs.Angle(yaw=yaw).as_rot_mat(), boost=rand.uniform(5., 90.)))

    # Vary approach angle, speed, space and goal coverage independently.
    # Place additional cars in support and pressure roles clear of the shot.
    gap = rand.uniform(550., 1320.)
    tx = x + vx*gap/1650.
    px = tx + x*gap/(5120.-y) + rand.uniform(-330., 330.)
    speed = rand.uniform(360., 1230.)
    # Choose a randomized heading which requires steering. Keep the best
    # alternative as a bounded fallback on awkward incoming crosses.
    bearing = atan2(gap, tx-px)
    best = -1.
    for _ in range(24):
        angle = rand.choice((-1, 1))*rand.uniform(.12, .62)
        room = _steering_room(x-px, gap, vx, vy, bearing+angle, speed)
        if room > best:
            best, turn = room, angle
        if room > 238.:
            break
    place(side, px, y-gap, tx, y, turn, speed)
    place(1-side, rand.uniform(-1150., 1150.), rand.uniform(4040., 4740.),
          x, y, rand.uniform(-.6, .6), rand.uniform(120., 850.))
    if len(sim._cars) >= 4:
        place(side+2, -wing*rand.uniform(2000., 2800.), rand.uniform(0., 800.),
              x, y, rand.uniform(-.5, .5), rand.uniform(450., 1350.))
        place(3-side, wing*rand.uniform(2400., 3100.), y+rand.uniform(120., 500.),
              x, y, rand.uniform(-.5, .5), rand.uniform(600., 1460.))
    if len(sim._cars) == 6:
        place(side+4, rand.uniform(-600., 600.), rand.uniform(-1620., -1170.),
              x, y, rand.uniform(-.4, .4), rand.uniform(450., 1350.))
        place(5-side, -wing*rand.uniform(1900., 2500.), rand.uniform(3450., 4100.),
              -wing*650., 4650., rand.uniform(-.4, .4), rand.uniform(600., 1600.))
    sim._observe()


def reset(sim, start):
    sim.reset(start if start in STARTS[:4] else "midfield")
    if start in ("loft", "transition"):
        from RocketSim import Vec
        rng = sim._random
        ball = sim._arena.ball.get_state()
        side = rng.choice([-1, 1])
        ball.pos = Vec(rng.uniform(-2700, 2700), rng.uniform(-1800, 1800),
                       rng.uniform(350, 900) if start == "loft" else 115)
        ball.vel = Vec(rng.uniform(-1050, 1050), side*rng.uniform(750, 1750),
                       rng.uniform(100, 650) if start == "loft" else rng.uniform(-60, 240))
        sim._arena.ball.set_state(ball)
        sim._observe()


class Seat:
    def __init__(self, root, weights, rng):
        from match_skills import Skills
        self.motor = Skills(root/"academy", export=root/"match"/"skills")
        self.weights, self.rng = weights, rng
        self.lanes = len(weights) >= 11
        self.routing = len(weights) >= 12
        self.precise = len(weights) >= 13
        self.preview = len(weights) >= 14
        self.rows = []
        self.clear()

    def clear(self):
        self.motor.reset(same_game=True)
        self.proposal = self.opportunity = None
        self.previous = self.key = self.opening = None
        self.adjustment = self.destination = self.assignment = None
        self.left = 0
        self.danger = self.was_kickoff = self.emergency = self.screening = False

    def charge_approach(self):
        # Geometry at this instant was produced by the PREVIOUS command.
        # Do not charge an action that is about to redirect the car.
        if self.rows and self.rows[-1][6]:
            row = self.rows[-1]
            row[5] -= CONFLICT_COST * .992**(row[6]-1)

    def drive(self, f, counts, skills, assignment=None):
        prior = self.proposal
        self.proposal = None
        if f.me.demolished:
            self.clear()
            return Controls()
        # Keep the observation stream running even while a tactic is held.
        context = self.motor.observe(f)
        if self.motor.history.fresh:
            self.play_start = f.time
        if not f.kickoff:
            self.opening = None
        elif self.opening is None:
            self.opening = spawn_role(f)
        shot = incoming(f) if self.preview else ()
        danger = bool(shot) or goal_lane(f, 1-f.me.team)
        emergency = bool(shot) and (assignment is None or not assignment.rank)
        if emergency and not self.emergency:
            self.motor.sequence = self.motor.leap = None
        play = next_play(f) if self.preview and not danger else None
        screening = bool(play and play.team != f.me.team and play.shot)
        switched = self.emergency != emergency or self.screening != screening
        self.screening = screening
        self.emergency = emergency
        initiative = self.lanes and match_attack.initiative(f)
        locked = self.motor.leap and 0 <= f.time-self.motor.leap[0] < .28
        if self.precise and self.motor.sequence is not None and self.key is not None:
            locked = self.motor.sequence.active(f)
            if not locked:
                self.left = 0
        last = self.assignment
        handoff = assignment is not None and (last is None or last.rank != assignment.rank
                   or last.leader != assignment.leader or assignment.yielding and not last.yielding)
        # End a pad run on collection or when another car takes the pad.
        pad_done = (self.routing and self.key in _PAD and self.destination is not None
                    and (f.me.boost > self.previous.me.boost+4 or
                         not any((px, py) == self.destination[:2] and
                                 wait <= hypot(px-f.me.pos[0], py-f.me.pos[1])/2300.
                                 for px, py, _, wait in f.pads)))
        # Reopen a held travel or strike when the contact changes before
        # the next scheduled decision. Never interrupt a committed motor.
        opportunity = match_attack.opportunity(f, assignment) if self.preview and not locked and not danger else None
        changed = opportunity is not None and opportunity != self.opportunity
        if not locked and (handoff or pad_done or changed or switched or self.left <= 0
                           or self.was_kickoff != f.kickoff or danger and not self.danger
                           or f.touched or (self.previous and dist(f.velocity, self.previous.velocity) > 1250)):
            self.assignment = assignment
            self.opportunity = opportunity
            obs, choice, interval = choices(f, context=context, previous=self.key, opening=self.opening,
                                            last=self.previous, assignment=assignment, layout=len(self.weights))
            if len(self.weights) >= 10:
                counts["rotationInputs"] += 1
            if self.lanes:
                counts["laneInputs"] += 1
            if len(self.weights) >= 12:
                counts["routeInputs"] += 1
            supporting = assignment is not None and assignment.rank > 0
            if supporting:
                counts["supportDecisions"] += 1
                if (last and (not last.rank or assignment.yielding and not last.yielding)):
                    counts["yields"] += 1
            if choice is not None:
                counts["plansConsidered"] += choice.count
                counts["plannedDecisions"] += int(choice.count > 0)
            i, lp, v, hidden = decide(self.weights, obs, self.rng)
            self.key = ORDER[i]
            move = None
            if choice is not None:
                self.destination = choice.target(self.key)
                valid = axes(f, self.key)
                if emergency and f.me.grounded and f.me.pos[2] <= 55:
                    # The keeper motor only consumes steering and jump timing.
                    # Do not train unused controls against the save outcome.
                    valid.fill(0.)
                    valid[STEER] = valid[TIMING] = 1.
                if supporting:
                    valid[AIM] = valid[LEAD] = 0.
                if (self.precise and not supporting and f.me.grounded and not f.kickoff
                        and self.key not in _PAD and not danger and dist(f.me.pos, f.ball) < 2400):
                    valid[TIMING] = 1.
                self.adjustment, move = draw(self.weights, hidden, choice.features, i, valid, self.rng, obs.state)
                counts["executionDecisions"] += int(valid.any())
            if self.rng is not None:
                row = [obs.state, obs.bias, i, lp, v, 0., 0]
                if move is not None:
                    row.append(move)
                self.rows.append(row)
                measure(counts, context, f.time-self.play_start)
            self.left = min(3, interval) if danger or f.touched else interval
            self.previous = f
            counts["decisions"] += 1
            skills[self.key] += 1
        self.left -= 1
        self.was_kickoff, self.danger = f.kickoff, danger
        off_ball = assignment is not None and assignment.rank > 0 and not locked
        target = None
        if off_ball and self.key not in _PAD and self.key not in ("recovery", "avoid_demo"):
            target = support_target(f, assignment.rank, assignment.leader, assignment.point,
                                    yielding=assignment.yielding, danger=assignment.danger, outlet=self.preview,
                                    receiving=assignment.advantage > .15 and self.key in ("positioning", "joint_pass"))
        elif (screening and not off_ball and not locked and self.key not in ("recovery", "avoid_demo")):
            target = screen(f, play)
        elif (not off_ball and not locked and not danger
              and (initiative or self.preview and opportunity == "low"
                   and self.key in (*match_attack.STRIKE, "pass_play"))):
            target = match_attack.route(f, self.key, self.destination)
            if target is not None and self.adjustment is not None:
                target = approach(f, target, self.adjustment)
        previous = self.motor.preview
        # Pick up a reachable pad along this drive without changing the
        # policy's underlying assignment. Drop it the instant the race changes.
        pickup = None
        if (self.preview and not locked and not (danger or screening or emergency)
                and self.key not in _PAD and self.key not in ("recovery", "avoid_demo")
                and f.me.boost < 20. and (off_ball or target is None)):
            pickup = quick_route(f, target, assignment)
        motor_key = self.key
        if pickup is not None:
            motor_key = "boost" if any(big and (x, y) == pickup[:2] for x, y, big, _ in f.pads) else "small_pads"
        action = self.motor.act(f, motor_key, target=pickup or target, observed=context,
                                adjustment=self.adjustment if pickup is None else None,
                                opening=self.opening, danger=danger or screening,
                                destination=pickup or self.destination, support=off_ball,
                                attack=initiative, routing=self.routing, precise=self.precise, possession=self.preview,
                                yielding=off_ball and assignment.yielding)
        sequence = self.motor.sequence
        if locked and prior is not None:
            self.proposal = prior.pending(sequence, f)
        if (self.preview and pickup is None and not off_ball and not danger and not screening and not locked
                and (sequence is None or isinstance(sequence, Jump)) and self.motor.leap is None):
            self.proposal = match_touch.choose(f, self.key, action, self.destination,
                                               self.adjustment, self.weights[13], counts, jump=sequence,
                                               previous=previous)
            if self.proposal is not None:
                action = self.motor.previous = self.proposal.command
                self.motor.sequence = self.proposal.jump
                if self.motor.sequence is None:
                    self.motor.preview = action
        if self.preview and not locked and not shot:
            safer = protect(f, action, self.motor.sequence)
            if safer is not None:
                # Cancel the abandoned forecast and all pending inputs. The
                # 120 Hz loop must hold the replacement until we look again.
                counts["ownGoalInterventions"] += 1
                self.proposal = self.motor.sequence = self.motor.leap = None
                self.motor.preview = self.motor.previous = action = safer
                self.left = 0
        if self.precise and self.motor.sequence is not None:
            self.left = 0  # Replan on the first unlocked frame, even after an early exit.
        return action

    def credit(self, value):
        if self.rows:
            row = self.rows[-1]
            row[5] += (.992 ** row[6])*value
            row[6] += 1


class MatchTeam:
    """Also implements the team factory protocol for neural_match_probe.benchmark."""
    def __init__(self, home, weights, rng=None):
        self.home, self.weights, self.rng = home, weights, rng
        self.seats = []
        self.rotation = Rotation()
        self.counts, self.skills = Counter(), Counter()

    def __call__(self, frames, reset):
        if not self.seats:
            self.seats = [Seat(self.home, self.weights, self.rng) for _ in frames]
        if reset:
            for seat in self.seats:
                seat.clear()
        commands = []
        start = perf_counter()
        assignments = {}
        if len(frames) > 1:
            if reset:
                self.rotation.clear()
            first = frames[0]
            assignments, extra = self.rotation.observe(first, goal_lane(first, 1-first.me.team), self.counts)
            if not reset:
                for seat, f in zip(self.seats, frames, strict=True):
                    if f.me.id in extra:
                        seat.charge_approach()
                        self.counts["reward"] -= CONFLICT_COST/len(frames)
        for seat, f in zip(self.seats, frames, strict=True):
            role = assignments.get(f.me.id) if len(self.weights) >= 10 else None
            commands.append(seat.drive(f, self.counts, self.skills, role))
            elapsed = perf_counter()-start
            self.counts["actions"] += 1
            self.counts["inference"] += elapsed
            seat.slow = elapsed > 1/CONTROL_HZ
            self.counts["longDecisions"] += int(seat.slow)
            start = perf_counter()
        return commands

    def correct(self, frames, side, commands):
        for i, seat in enumerate(self.seats):
            slot = 2*i+side
            start = perf_counter()
            commands[slot] = seat.motor.refine(frames[slot])
            if not seat.slow and perf_counter()-start > 1/CONTROL_HZ:
                self.counts["longDecisions"] += 1
                seat.slow = True


class Opponent:
    def __init__(self, style):
        self.style = style

    def __call__(self, frames, reset):
        if reset:
            self.drivers = [Controller() for f in frames]
        result = []
        for driver, f in zip(self.drivers, frames, strict=True):
            first = min(frames, key=lambda other: dist(other.me.pos, f.ball)).me.id
            tactic = "challenge" if f.kickoff or self.style == "rush" else "strike"
            if f.me.id != first and self.style != "rush":
                tactic = "cover"
            elif not f.kickoff and self.style == "patient" and f.ball[1]*f.me.direction < 0:
                tactic = "shadow"
            result.append(driver.drive(f, tactic))
        return result


def _pickup(arena, car, boost_pad, data):
    data[car.id] += 1
    if boost_pad.is_big:
        data['large', car.id] += 1


def _potential(f):
    d = f.me.direction
    # Reward territorial progress and controlling the next race. Use a
    # difference so parking near a goal cannot earn a stream of rewards.
    ours, theirs = dist(f.me.pos, f.ball), 13000.
    for c in f.others:
        if c.demolished:
            continue
        if c.team == f.me.team:
            ours = min(ours, dist(c.pos, f.ball))
        else:
            theirs = min(theirs, dist(c.pos, f.ball))
    return (.40*d*f.ball[1]/5200 + .14*d*f.velocity[1]/4500
            + .17*max(-1., min(1., (theirs-ours)/1700)))


def play(home, weights, opponent, size, side, start, seed, seconds, training):
    """One regulation window. Both policies see the same clock, score and cars."""
    if not training and start in match_creation.STARTS:
        raise ValueError("Attacking possessions are for practice only")
    rehearsal = isinstance(start, match_rehearsal.Situation)
    if rehearsal:
        paired = isinstance(opponent, str) and opponent == "Nexto"
        if (not training or len(start.cars) != size*2 or seconds != 4 or side not in (0, 1)
                or not paired and (side != start.side or match_opponents.is_nexto(opponent))):
            raise ValueError("Invalid rehearsal outside ordinary practice")
    sim = Simulation(seed, size, reference=not training, stable_pickups=not training)
    if not training and not sim.stable_pickups:
        raise RuntimeError("Cannot verify boost pickup order for the matched benchmark")
    rng = np.random.default_rng(seed) if training else None
    team = MatchTeam(home, weights, rng)
    if isinstance(opponent, str):
        if match_opponents.is_nexto(opponent):
            if not training and opponent != "Nexto":
                raise ValueError("Evaluation requires full-strength Nexto")
            them = match_opponents.opponent(opponent, home, sim, range(1-side, size*2, 2))
        else:
            them = Opponent(opponent)
    else:
        them = MatchTeam(home, opponent)
    # Every Norm, including a frozen opponent, gets identical physics and
    # control timing. Non-Norm opponents keep their native inputs.
    frozen = isinstance(them, MatchTeam)
    slots = range(side, size*2, 2)
    controlled = tuple(range(2*size)) if frozen else tuple(slots)
    commands = [None]*(2*size)

    def refine(tick, frames):
        team.correct(frames, side, commands)
        if frozen:
            them.correct(frames, 1-side, commands)
        return commands

    counts = team.counts
    picked = Counter()
    sim._arena.set_boost_pickup_callback(_pickup, picked)
    fresh = True
    contacts, outlets = {}, {}

    def original(slot, tick, bonus):
        # Assign delayed touch outcomes directly to the action at impact.
        # The current action must not get the same bonus a second time.
        if training:
            row, elapsed = contacts[slot, tick]
            row[5] += .992**elapsed * bonus
        counts["reward"] += bonus/size

    def receive(slot, release):
        # Credit the supporting lane at release only after a teammate's
        # actual pass reaches this player and leads to a useful touch.
        if (slot, release) in outlets:
            if training:
                row, elapsed = outlets[slot, release]
                row[5] += .992**elapsed * .04
            counts["reward"] += .04/size
            counts["preparedReceives"] += 1

    # Delayed commands no longer correspond to the decision frame.
    # Never use benchmarks, older policies or scripted teams as teachers.
    observer = Demonstrations(1-side) if training and not rehearsal and opponent == "Nexto" else None
    if observer is not None:
        observer.capture = match_rehearsal.Capture(1-side)
    score = [0, 0]
    chance = FinishWindow(side) if start in FINISHES else None
    feedback = match_touch.Feedback(counts) if len(weights) >= 14 else None
    ticks = seconds*MOTOR_HZ
    for tick in range(ticks):
        if fresh:
            if rehearsal:
                start.restore(sim)
            elif tick == 0 and start in FINISHES:
                if not training:
                    raise ValueError("Finishing starts are for practice only")
                finishing_start(sim, side, start)
                counts["finishingStarts"] += 1
            elif tick == 0 and start in match_creation.STARTS:
                match_creation.start(sim, side, start)
                counts["creationStarts"] += 1
            else:
                reset(sim, start if tick == 0 else "kickoff")
            sim.brake_slots = controlled
            outcomes = Outcomes(side)
            contacts.clear()
            outlets.clear()
        frames = [replace(sim.neural_frame(i, seconds-tick/MOTOR_HZ), scores=tuple(score))
                  for i in range(size*2)]
        ours = frames[side::2]
        first = ours[0]
        if observer is not None:
            observer.capture.observe(sim, frames, tick)
        commands[side::2] = team(ours, fresh)
        commands[1-side::2] = them(frames[1-side::2], fresh)
        picked.clear()
        before = sim._arena.tick_count
        goal = sim.step_neural(*commands, refine=refine)
        counts["controlTicks"] += size*(sim._arena.tick_count-before)
        counts["brakeRequests"] += sum(sim.brake_requests[i] for i in slots)
        counts["brakeTicks"] += sum(sim.brake_ticks[i] for i in slots)
        after = [sim.frame(i) for i in range(size*2)]
        if observer is not None:
            observer.step(tick, frames, after, commands)
        end = after[side]
        net = end.scores[side]-end.scores[1-side]
        score[0] += end.scores[0]
        score[1] += end.scores[1]
        bonus = outcomes.step(frames, after, [seat.key for seat in team.seats], tick,
                              counts, original=original, receive=receive, feedback=feedback, seats=team.seats)
        if chance and not chance.closed:
            chance.step(tick, frames, after, counts)
        if feedback is not None:
            feedback.expire(tick, goal)
        release = size > 1 and any(a.touched for a in after[side::2])
        shared = net*4. + (_potential(end) if not goal else 0.) - _potential(first)
        if tick == ticks-1 and not rehearsal:
            shared += 1.25*((score[side] > score[1-side]) - (score[side] < score[1-side]))
        for i, (seat, f, a) in enumerate(zip(team.seats, ours, after[side::2], strict=True)):
            delta = shared + bonus[i]
            contacts.pop((i, tick-42), None)
            outlets.pop((i, tick-42), None)
            if (release and not a.touched and seat.assignment and seat.assignment.rank
                    and not seat.assignment.yielding and not f.me.demolished
                    and seat.key in ("positioning", "joint_pass", "pathing", "defense")):
                outlets[i, tick] = (seat.rows[-1], seat.rows[-1][6]) if training else None
            if training and a.touched and seat.rows:
                row = seat.rows[-1]
                contacts[i, tick] = (row, row[6])
            if picked:
                car = sim._cars[2*i+side].id
                pickups = picked.get(car, 0)
                large = picked.get(("large", car), 0)
                counts["boostPickups"] += pickups
                counts["largeBoostPickups"] += large
                # Distinguish a useful refill from burning fuel to farm pads.
                # A full tank is worth more, but never as much as a save.
                if not seat.danger and f.me.boost < 30. and a.me.boost > f.me.boost:
                    delta += .015*pickups + .04*large
            if a.me.demolished and not f.me.demolished:
                delta -= .14
            if a.me.grounded and not f.me.grounded and f.me.pos[2] > 20 and hypot(*a.me.vel)>850:
                delta += .015
            if a.me.boost < 1. and commands[side+2*i].boost:
                delta -= .001
            seat.credit(delta)
            counts["reward"] += delta/size
        if rehearsal and goal:
            break
        fresh = goal
    ours, theirs = score[side], score[1-side]
    counts["goalsFor"], counts["goalsAgainst"] = ours, theirs
    counts["games"] = 1
    counts["wins" if ours > theirs else "losses" if ours < theirs else "draws"] = 1
    result = dict(counts=dict(counts), skills=dict(team.skills),
                  trajectories=[s.rows for s in team.seats if s.rows])
    if observer is not None:
        result["demonstrations"] = observer.finish()
        result["situations"] = list(observer.capture.pending)
    if feedback is not None and training:
        result["contactRows"] = feedback.rows
    return result


def summarize(results):
    counts, skills = Counter(), Counter()
    longest = 0.
    for result in results:
        longest = max(longest, result["counts"].get("historySeconds", 0.))
        counts.update(result["counts"])
        skills.update(result["skills"])
    stats = dict(**{k: int(counts[k]) for k in COUNTS},
                controlHz=CONTROL_HZ, motorHz=MOTOR_HZ,
                decisionMs=round(1000*counts["inference"]/max(1, counts["actions"]), 3),
                reward=round(counts["reward"]/max(1, counts["games"]), 5),
                skills=dict(skills.most_common()))
    if counts["fieldDecisions"]:
        inputs = WIDTH+(SIGNALS if counts["rotationInputs"] else 0)+(PLAN_WIDTH if counts["laneInputs"] else 0)
        if counts["routeInputs"]:
            inputs += ROUTE_WIDTH
        stats["observations"] = dict(inputs=inputs,
                                     decisions=counts["fieldDecisions"],
                                     allPads=counts["allPads"], projected=counts["projected"],
                                     playerHistory=counts["playerHistory"],
                                     longestHistorySeconds=round(longest, 3))
    return stats
