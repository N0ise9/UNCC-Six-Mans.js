"""Mechanics practice and independent, paired tests for frozen team policies."""
from dataclasses import dataclass, replace
from functools import cache
from math import atan2, comb, cos, dist, hypot, isfinite, pi, sin, sqrt, tanh
from random import Random
from typing import Callable
from warnings import warn

import RocketSim as rs

from arena import Controls, Frame
from neural_air import controlled_exit
from neural_kickoff import kickoff_priority
from simulation import Simulation, _init_field


SKILLS = ("ground", "aerial", "wall", "recovery", "defense", "kickoff")
MIN_SEEDS = 16
MIN_OPPONENTS = 2
MIN_SKILL_TRIALS = 32
TeamPolicy = Callable[[list[Frame], bool], list[Controls]]


def _car(x, y, z, yaw, speed, boost, *, pitch=0, roll=0, airborne=False):
    return rs.CarState(pos=rs.Vec(x, y, z),
                       vel=rs.Vec(speed * cos(yaw) * cos(pitch), speed * sin(yaw) * cos(pitch),
                                  speed * sin(pitch)),
                       rot_mat=rs.Angle(yaw=yaw, pitch=pitch, roll=roll).as_rot_mat(),
                       boost=boost, is_on_ground=not airborne, wheels_with_contact=(not airborne,) * 4,
                       has_jumped=airborne, has_double_jumped=airborne)


def _outlet_start(x, depth, pace, vz, target, cx, side):
    """Leave space to get inside a goal-bound shot and turn it out to the wing."""
    # The lateral run is relative to the moving intercept, not the goal-line
    # target. Budget a fraction of a boosted approach (initial 200 uu/s,
    # roughly 1800 uu/s²), reserving the rest for closing and countersteering.
    share = .36 + .10 * (abs(cx-target)-410.) / 430.
    # Preserve the spread of launch depths. Slow rolling shots need to
    # remain close enough to be a real scoring threat at interception.
    extra = min(570.+.5*(depth-1650.), max(0., 2.5*(pace-1500.)))
    earliest = depth-extra
    while True:
        vx = (target-x) * pace / (5120.-depth)
        gap = 4550.-depth-140.
        t = 2*gap / (200.+pace+sqrt((200.+pace)**2 + 3600.*gap))
        intercept = x+vx*t
        reach = share*(200.*t+900.*t*t)
        # Launch a long cross earlier rather than slowing the incoming
        # shot. Give a rising ball time to descend to bumper height.
        if depth <= earliest or (side*(cx-intercept) <= reach and (vz < 255. or t >= .86)):
            break
        depth = max(earliest, depth-60.)
    offset = max(260., min(side*(cx-intercept), reach))
    return depth, vx, intercept + side*offset


def reset_skill(sim: Simulation, size: int, slot: int, skill: str, rng: Random, difficulty: float, *,
                legacy=False, approaches=False, outlet=False, flight_entry=False):
    """Place the drill and return True for a full approach from the floor."""
    if (type(size) is not int or size not in (1, 2, 3) or len(sim._cars) != size * 2
            or type(slot) is not int or not 0 <= slot < size * 2
            or skill not in SKILLS or not 0 <= difficulty <= 1):
        raise ValueError("Invalid mechanics drill")
    d = 1 if slot % 2 == 0 else -1
    if approaches and skill in ("wall", "aerial") and rng.random() < .40:
        # Include reading the developing play, steering through the ramp or
        # choosing a takeoff point. Retain isolated in-flight practice too.
        from neural_entries import reset
        reset(sim, size, slot, rng, difficulty, kind=skill)
        return True
    if skill == "kickoff":
        sim.reset("kickoff")
        # Assign the nearest spawn (left wins a tie) to the learner. Move
        # the mirrored opponents too so teams keep matching start positions.
        def priority(index):
            frame = sim.frame(index)
            return kickoff_priority(frame.me, frame.ball)

        first = min(range(slot % 2, 2 * size, 2), key=priority)
        if first != slot:
            for a, b in ((first, slot), (first ^ 1, slot ^ 1)):
                left, right = sim._cars[a], sim._cars[b]
                x, y = left.get_state(), right.get_state()
                left.set_state(y)
                right.set_state(x)
            sim._observe()
        return

    sim._begin(False)
    level = difficulty
    side = rng.choice((-1, 1))
    uniform = rng.uniform
    x = uniform(-1, 1) * (450 + 1050 * level)
    y = d * uniform(-650, 900)
    z = rs.RLConst.BALL_REST_Z
    vx, vy, vz = uniform(-420, 420) * level, d * uniform(0, 400) * level, 0
    gap = uniform(550, 800) + 850 * level
    if skill == "ground" and approaches and not legacy:
        # A short start facing away from a crossing ball may leave no
        # room to turn AND build enough power for a midfield finish.
        # Keep the same spread and longest approach at full pressure.
        gap += 300 * (1.-level)
    shift = uniform(-1, 1) * (65 + 650 * level)
    yaw = atan2(d * gap, -shift) + uniform(-.37, .37) * level
    boost = uniform(80 - 60 * level, 100)
    # A useful first exercise still needs an interception. Do not point the
    # car straight through a stationary ball or park it in the shot's path.
    if not legacy and skill in ("ground", "aerial"):
        yaw += side * uniform(.21, .3) * (1. - .5 * level)
        vx += side * uniform(80, 165)
    if skill == "aerial":
        # First learn to steer an existing flight, then launch from the floor.
        z = uniform(410, 510) + 600 * level
        vz = uniform(140, 300)
        airborne = level < .5
        height = z - 165 - 320 * level if airborne else 17
        if flight_entry and airborne:
            # Already double-jumped, with little time to yaw before contact.
            # Reserve most of the boost acceleration for climbing and closing.
            # Bound only the lateral offset from the projected flight line.
            # Keep the original heading, inertia and crossing ball velocity.
            forward = 500.*cos(.25)
            closing = d * (forward*sin(yaw) - vy)
            t = (sqrt(closing**2 + 1800.*(gap-110.)) - closing) / 900.
            line = (vx - forward*cos(yaw))*t - 500.*cos(yaw)*t*t
            reach = (130.+155.*level)*t*t
            shift = line + reach*tanh((shift-line)/reach)
        learner = _car(x + shift, y - d * gap, height, yaw, 500 if airborne else 850, 100,
                       pitch=.25 if airborne else 0, airborne=airborne)
    elif skill == "wall":
        x = side * 3990
        z = uniform(470, 630) + 520 * level
        vx, vz = -side * uniform(0, 130) * level, uniform(130, 330)
        pitch = uniform(.15, .4) if legacy else uniform(-.19, -.08)
        if approaches:
            # Start outside the ascent line. A steering pulse followed by
            # a straight boost used to thread the same gap on both walls.
            pitch = uniform(-.60, -.38)
        learner = _car(side * 4079, y - d * gap, z - 95 - 160 * level,
                       d * pi / 2, 500, boost, pitch=pitch, roll=side * d * pi / 2)
    elif skill == "recovery":
        height = uniform(530, 750) + level * 490
        learner = _car(x, y - d * 1500, height, yaw, uniform(650, 1100), boost,
                       roll=side * (2.35 + .7 * level), pitch=uniform(-.45, .45), airborne=True)
        learner.ang_vel = rs.Vec(*(uniform(-2.3, 2.3) * level for _ in range(3)))
    elif skill == "defense":
        # Without a save this shot crosses the goal mouth.
        x, y = uniform(-850, 850), -d * uniform(1650, 2300)
        vy = -d * (1375 + 1125 * level)
        target = side * uniform(100, 650) * level
        vx = (target - x) * abs(vy) / (5120 - abs(y))
        vz = uniform(0, 350) * level
        cx = target + (shift if legacy else side * uniform(410, 590 + 250 * level))
        if outlet and not legacy:
            depth, vx, cx = _outlet_start(x, abs(y), abs(vy), vz, target, cx, side)
            y = -d * depth
        facing = atan2(y + d * 4550, x - cx) if legacy else d * pi / 2
        learner = _car(cx, -d * 4550, 17, facing, 200, boost)
    else:
        learner = _car(x + shift, y - d * gap, 17, yaw, uniform(450, 850), boost)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y, z), vel=rs.Vec(vx, vy, vz)))
    sim._cars[slot].set_state(learner)

    # Reserve the central approach lane while keeping all partners and
    # opponents in play. Increase the opposing team's initial pressure.
    lanes = iter((side, -side))
    rivals = iter((0, side, -side))
    for i, car in enumerate(sim._cars):
        if i == slot:
            continue
        ally = i % 2 == slot % 2
        lane = next(lanes if ally else rivals)
        cx = lane * 2500 + uniform(-250, 250)
        cy = -d * uniform(3550, 4100) if ally else d * (uniform(3150, 3600) - 1050 * level)
        car.set_state(_car(cx, cy, 17, atan2(y - cy, x - cx), 300 + 500 * level, uniform(25, 80)))
    sim._observe()


def skill_success(skill: str, start: Frame, end: Frame, touched: bool) -> bool:
    """Use the learner's touch in this decision interval, not another car's play."""
    if skill not in SKILLS:
        raise ValueError("Unknown skill")
    car = end.me
    if (car.demolished or car.id != start.me.id or car.team != start.me.team
            or end.time < start.time or end.scores[1 - car.team] > start.scores[1 - car.team]):
        return False
    if skill == "recovery":
        forward = car.vel[0] * cos(car.yaw) + car.vel[1] * sin(car.yaw)
        return (end.time - start.time <= 3 and car.grounded and car.pos[2] < 45
                and abs(car.pitch) < .2 and abs(car.roll) < .2
                and forward > max(350, .7 * hypot(*car.vel[:2])))
    if not touched:
        return False
    x, y, z = end.ball
    vx, vy, _ = end.velocity
    forward = vy * car.direction
    if skill == "aerial":
        return not car.grounded and car.pos[2] > 220 and z > 320
    if skill == "wall":
        return abs(car.pos[0]) > 3700 and car.pos[2] > 240 and z > 230 and forward > 650
    if skill == "kickoff":
        return not end.kickoff and (forward > 300 or y * car.direction > 350)
    if skill == "defense":
        goal_time = (5120 + y * car.direction) / max(1, -forward)
        return forward > 350 or (abs(vx) > 700 and abs(x + vx * min(1, goal_time)) > 1100)
    # Ground shooting needs a shot on target, not just a forward nudge.
    return (end.scores[car.team] > start.scores[car.team] or
            (forward > 700 and z < 560 and abs(x + vx * (5120 - y * car.direction) / forward) < 850))


@cache
def _shot_arena():
    _init_field()
    return rs.Arena(rs.GameMode.SOCCAR)


def _on_target(frame):
    """Follow the struck ball without further touches, including spin and bounces."""
    arena = _shot_arena()
    arena.reset_kickoff(0)
    arena.ball.set_state(rs.BallState(pos=rs.Vec(*frame.ball), vel=rs.Vec(*frame.velocity),
                                     ang_vel=rs.Vec(*(frame.spin or (0, 0, 0)))))
    # Stop after the expected direct flight plus a small allowance for
    # drag. A later ricochet from the opposite end is not a shot on target.
    d = frame.me.direction
    flight = max(0, (5120 - d * frame.ball[1]) / max(1, d * frame.velocity[1]))
    blue, orange = arena.blue_score, arena.orange_score
    arena.step(round(120 * min(6., flight * 1.2 + .25)))
    return arena.blue_score > blue if d == 1 else arena.orange_score > orange


@dataclass(frozen=True, slots=True)
class GroundFlight:
    """The unopposed flight of one hit. A ricochet can score without qualifying."""
    scored: bool
    direct: bool
    reason: str
    path: tuple
    crossing: tuple | None
    seconds: float


def ground_flight(frame, *, record=False, scored=False):
    """Follow the struck ball in a separate native arena, without a second touch.

    A shot must clear the goal opening on its own and fully cross the line.
    Rolling and floor bounces are part of ground shooting. Wall, post and
    crossbar deflections cannot turn a miss into a qualifying direct shot.
    """
    arena = _shot_arena()
    arena.reset_kickoff(0)
    arena.ball.set_state(rs.BallState(pos=rs.Vec(*frame.ball), vel=rs.Vec(*frame.velocity),
                                     ang_vel=rs.Vec(*(frame.spin or (0, 0, 0)))))
    # Same goal geometry as simulation._init_field. Check the whole sphere,
    # including the brief interval before its center reaches the line.
    line, post, bar = 5120., 892.755, 642.775
    # RocketSim places the resting center above its nominal collision
    # radius. Include this mesh contact margin at the posts and crossbar.
    radius = max(arena.ball.get_radius(), rs.RLConst.BALL_REST_Z)
    d = frame.me.direction
    start_score = arena.blue_score if d == 1 else arena.orange_score
    x, y, z = frame.ball
    depth = d*y
    forward = d*frame.velocity[1]
    path = []
    crossing = frame.ball if depth >= line else None
    reason = "" if forward > 0 else "The ball went away from the attacking goal"

    # Resolve the finish at 120 Hz to catch glancing collisions between
    # decisions. Sample only the display path at the normal 15 Hz cadence.
    ticks = 0
    while not scored and ticks < 720:
        step = 1 if depth > line-500 else min(8, 720-ticks)
        arena.step(step)
        ticks += step
        state = arena.ball.get_state()
        prev, old = (x, y, z), depth
        x, y, z = point = state.pos.as_tuple()
        depth = d*y
        scored = (arena.blue_score if d == 1 else arena.orange_score) > start_score
        if crossing is None and old < line <= depth:
            fraction = (line-old)/(depth-old)
            crossing = tuple(a + fraction*(b-a) for a, b in zip(prev, point))
        if not reason:
            # A midfield shot venturing into the side ramp or ceiling
            # cannot return to goal on its original line.
            if abs(x) >= 3750 or z >= 2048-radius:
                reason = "The ball went into the side wall or ceiling"
            elif depth >= line-radius:
                reach = max(0., line-depth)
                if hypot(reach, max(0., post-abs(x))) <= radius:
                    reason = "The shot was wide or hit a post"
                elif hypot(reach, max(0., bar-z)) <= radius:
                    reason = "The shot was high or hit the crossbar"
            if not reason and state.vel.y*d <= 0:
                reason = ("The shot was wide" if abs(x) >= post-radius else
                          "The shot was high" if z >= bar-radius else "The ball stopped or rebounded short")
        done = scored or state.vel.y*d <= 0 or abs(x) >= 3750 or z >= 2048-radius
        if record and (ticks % 8 == 0 or done):
            path.append(point)
        if done:
            break
    if not reason:
        if not scored or crossing is None:
            reason = "The full ball did not cross the goal line within 6 seconds"
        elif abs(crossing[0])+radius > post or crossing[2]+radius > bar:
            reason = "The ball did not clear the posts and crossbar"
    return GroundFlight(scored, scored and not reason, reason, tuple(path), crossing, ticks/120)


class CoreAttempt:
    """Attribute a core result to the driving that preceded it, on either team."""
    def __init__(self, skill, start, *, strict=True, record_shot=False):
        self.skill = skill
        self.start = self.before = start
        self.adjusted = self.launched = self.accelerated = False
        self.landing = self.contact = None
        self.beaten = False
        self.righted = 0.
        self.strict = strict
        self.record_shot = record_shot
        self.flight = None
        self.shot_failure = ""
        self.driven = self.ground_hit = False
        self.steered = self.steer_max = 0.
        self.steer_min = 1.
        self.stable = self.aimed = False
        self._wheel_contact = self._ground_contact = False
        self.recovery_failure = None
        self.contacted_ball = False
        self.peak_turn = self.peak_pitch = 0.
        self.closed = self.success = False

    def observe(self, sim, slot, command):
        others = [i for i, f in enumerate(sim._frames) if i != slot and f.touched]
        if (self.strict and self.skill == "kickoff" and self.contact is None
                and others and sim.frame(slot).touched):
            # A genuine tied impact is legal. A later hit in the same
            # 15 Hz decision is a response to the rival's kickoff.
            self.beaten = any(sim.opening_hits[i] < sim.opening_hits[slot] for i in others)
        return self.step(sim.neural_frame(slot), command, bool(others), any(i % 2 == slot % 2 for i in others))

    @staticmethod
    def _stable_flight(car, command):
        return (cos(car.pitch) * cos(car.roll) > .92 and
                hypot(*car.angular[:2]) < 3. and controlled_exit(car, command))

    def _check_landing(self, car):
        # Catch a bounce or roof strike even between policy decisions.
        if car.grounded:
            self._ground_contact = True
        elif self._ground_contact:
            self.recovery_failure = "bounce"
            self.closed = True
        elif self.strict and car.pos[2] < 95 and cos(car.pitch) * cos(car.roll) < .65:
            # A roof impact can arrest an uncontrolled spin before wheels touch.
            self.recovery_failure = "roof"
            self.closed = True

    def recovery_tick(self, car, command, wheel_contact):
        """Observe the landing without giving the policy extra decisions."""
        if self.closed:
            return
        # RocketSim's grounded flag can still be false when one or two
        # wheels have already hit. Suspension impulses at that point cannot
        # establish or invalidate control of the preceding free flight.
        # RocketSim also reports individual wheels brushing the ball or
        # another car above the floor. Keep measuring the flight then.
        self._wheel_contact |= car.grounded or (wheel_contact and car.pos[2] < 95)
        if not self._wheel_contact:
            self.stable = self._stable_flight(car, command)
        self._check_landing(car)

    def step(self, frame, command, other_touch=False, teammate_touch=False):
        # A native tick can end the attempt before this decision's ball
        # contacts arrive. Keep that last interval visible in diagnostics.
        if self.skill == "recovery" and frame.touched:
            self.contacted_ball = True
        if self.closed:
            return self.success
        prior, self.before = self.before, frame
        car, old, skill = frame.me, prior.me, self.skill
        t = frame.time - self.start.time
        if car.demolished or frame.scores[1 - car.team] > self.start.scores[1 - car.team]:
            self.closed = True
            return False
        # A steering signal in mid-air or an air-roll command on the
        # ground is not an adjustment. Check motion on the relevant axis.
        turn = abs(sin(car.yaw - old.yaw))
        pitch = abs(car.pitch - old.pitch)
        roll = abs(sin(car.roll - old.roll))
        if skill == "recovery":
            self._check_landing(car)
            if self.closed:
                return False
            if not car.grounded and not self._wheel_contact:
                self.stable = self._stable_flight(car, command)
            if (not old.grounded and not car.grounded and not self._wheel_contact and
                    ((abs(command.roll) > .25 and roll > .02) or
                     (abs(command.pitch) > .25 and pitch > .02))):
                self.righted += max(0., cos(car.pitch) * cos(car.roll) - cos(old.pitch) * cos(old.roll))
                self.adjusted = self.righted >= .5
            if self.landing is None and car.grounded:
                self.landing = t
                if (not self.adjusted or abs(car.pitch) > .35 or abs(car.roll) > .4
                        or (self.strict and not self.stable)):
                    self.closed = True
                    return False
            if self.landing is not None and t - self.landing >= .13:
                self.closed = True
                self.success = skill_success(skill, self.start, frame, False)
            return self.success

        if skill == "kickoff" and self.strict and (teammate_touch or self.beaten):
            # An opponent's immediate reply tests the kickoff. A teammate
            # taking over the ball cannot complete the taker's exercise.
            self.closed = True
            return False
        if skill == "kickoff" and self.contact is not None:
            if t - self.contact >= .39 or any(frame.scores):
                self.closed = True
                self.success = frame.ball[1] * car.direction > 0 or frame.scores[car.team] > 0
            return self.success
        self.accelerated |= bool(command.boost and old.boost > 0 and car.boost < old.boost)
        self.launched |= bool(old.grounded and command.jump and not car.grounded)
        if skill == "ground" and self.strict:
            # Contact can rotate the car. Credit only controlled changes
            # made on the ground before the impact decision, including
            # small analog corrections on an already well-aligned approach.
            if old.grounded:
                self.steer_min = min(self.steer_min, abs(command.steer))
                self.steer_max = max(self.steer_max, abs(command.steer))
            if not frame.touched and old.grounded and car.grounded:
                self.driven |= abs(command.throttle) > .1 or self.accelerated
                yaw = sin(car.yaw-old.yaw)
                if abs(command.steer) >= .01 and command.steer*yaw > 0:
                    self.steered += abs(yaw)
                self.peak_turn = max(self.peak_turn, abs(sin(car.yaw-self.start.me.yaw)))
            # Require an adjustment in steering magnitude. A timed release
            # is valid. A constant arc or a blind full-lock wiggle is not.
            self.adjusted = (self.steered >= .003 and self.peak_turn >= .003
                             and self.steer_max-self.steer_min >= .01)
        elif old.grounded:
            self.adjusted |= abs(command.steer) > .25 and (pitch if skill == "wall" else turn) > .006
        elif skill in ("aerial", "wall"):
            self.adjusted |= ((abs(command.pitch) > .25 and pitch > .01) or
                              (abs(command.yaw) > .25 and turn > .01))
        if other_touch and not (skill == "kickoff" and frame.touched):
            # A teammate or opponent has already changed this test ball.
            self.closed = True
            return False
        if not frame.touched:
            # Measure approach changes before impact. The collision itself
            # can rotate a car and cannot establish a steering correction.
            self.peak_turn = max(self.peak_turn, abs(sin(car.yaw - self.start.me.yaw)))
            self.peak_pitch = max(self.peak_pitch, abs(car.pitch - self.start.me.pitch))
            if skill == "aerial" and not old.grounded and t > .2:
                self.aimed |= ((abs(command.yaw) > .25 and turn > .01) or
                               (abs(command.pitch) > .25 and pitch > .01))
            return False
        self.closed = True
        if skill == "ground" and self.strict:
            self.ground_hit = (old.grounded and old.pos[2] < 45 and not self.launched and not command.jump
                               and car.pos[2] < 160 and frame.ball[2] < 320)
            self.flight = ground_flight(frame, record=self.record_shot,
                                        scored=frame.scores[car.team] > self.start.scores[car.team])
            # A ball can go in on a jump or a lucky deflection. Use the
            # same checks for the replay explanation and the actual grade.
            if not self.flight.direct:
                self.shot_failure = self.flight.reason
            elif self.launched or command.jump:
                self.shot_failure = "Norm jumped before finishing the ground shot"
            elif not self.ground_hit:
                self.shot_failure = "The car or ball was too high for a ground shot"
            elif not self.driven:
                self.shot_failure = "Norm coasted into the ball without driving"
            elif not self.adjusted:
                self.shot_failure = "Norm did not adjust his steering enough before contact"
            elif self.start.me.id != car.id or self.start.me.team != car.team:
                self.shot_failure = "The original driver did not finish the shot"
            elif not .2 <= t <= 3.5:
                self.shot_failure = "Contact fell outside the 0.2 to 3.5 second window"
            elif dist(prior.velocity, frame.velocity) < 250:
                self.shot_failure = "Contact changed ball velocity by less than 250 uu/s"
            elif frame.velocity[1]*car.direction <= 700:
                self.shot_failure = "The shot needed more than 700 uu/s toward goal"
            self.success = self.flight.direct and not self.shot_failure
            return self.success
        if not skill_success(skill, self.start, frame, True):
            return False
        if skill == "kickoff":
            if self.accelerated and (self.adjusted or self.launched) and t <= 2.8:
                self.contact, self.closed = t, False
            return False
        if (not self.adjusted or dist(prior.velocity, frame.velocity) < 250
                or t > 3.5 or t < .2):
            return False
        if skill == "aerial":
            self.success = (self.accelerated and (not self.start.me.grounded or self.launched)
                            and (not self.strict or self.aimed or self.peak_turn > .12)
                            and frame.velocity[1] * car.direction > 300)
        elif skill == "defense":
            self.success = (prior.velocity[1] * car.direction < -600 and
                            abs(car.pos[0] - self.start.me.pos[0]) > 130)
        elif skill == "wall":
            facing = ((old.vel[0] * cos(old.yaw) + old.vel[1] * sin(old.yaw)) * cos(old.pitch)
                      + old.vel[2] * sin(old.pitch))
            # A sliding side impact can move the ball upfield while the car
            # spins away. Check control on the surface before that impact.
            aligned = not old.grounded or facing > .6 * hypot(*old.vel)
            self.success = (abs(old.pos[0]) > 3650 and old.pos[2] > 210 and
                            (not self.strict or (aligned and (self.peak_pitch > .10 or self.peak_turn > .12))))
        else:
            self.success = car.pos[2] < 160 and frame.ball[2] < 320
        return self.success


def _check_stop(stop):
    if stop is not None and stop():
        raise InterruptedError("Evaluation stopped before completion")


def _play(sim, size, teams, stop, steps, elapsed=0, scores=(0, 0), regulation=300, *, trial=None, slot=None):
    """Hold one decision for four 60 Hz steps.

    Trials observe each outcome. Whole matches pass teams=None and supply
    controls via send(), so several clocks can share inference at a decision.
    """
    touched = [False] * (2 * size)
    for offset in range(0, steps, 4):
        _check_stop(stop)
        actions = [None] * (2 * size)
        remaining = max(0, regulation - elapsed - offset) / 60
        frames = [[replace(sim.neural_frame(i, remaining), time=(elapsed + offset) / 60, scores=scores,
                           touched=touched[i]) for i in range(team, 2 * size, 2)] for team in (0, 1)]
        if teams is None:
            choices = yield frames, offset == 0
        else:
            choices = [policy(view, offset == 0) for policy, view in zip(teams, frames, strict=True)]
        for team, controls in zip((0, 1), choices, strict=True):
            if len(controls) != size or any(not isinstance(c, Controls) for c in controls):
                raise ValueError("Each team policy must supply one Controls per car")
            actions[team::2] = controls
        left = steps - offset
        if left >= 4:
            before = sim.frame(0).time
            goal = sim.step_neural(*actions)
            count = round(60 * (sim.frame(0).time - before)) if goal else 4
            touched = [sim.frame(i).touched for i in range(2 * size)]
        else:
            # The regulation or overtime clock may end between decisions.
            touched = [False] * (2 * size)
            for count in range(1, left + 1):
                goal = sim.step(*actions)
                for i in range(2 * size):
                    touched[i] |= sim.frame(i).touched
                if goal:
                    break
        if trial is not None:
            trial.observe(sim, slot, actions[slot])
        if teams is not None:
            yield count, goal, touched
        if goal:
            return offset + count, True
    return steps, False


def play_match(size: int, seed: int, blue: TeamPolicy, orange: TeamPolicy, *,
               stop=None, seconds=300, overtime=60, scene=None, stable_pickups=False) -> tuple[int, int]:
    """Play opposite teams on a fresh clock. Tied overtime ends in a draw.

    Time counts active simulation including kickoff drives. There is no
    end-of-clock extension. A held-out scene can replace the first kickoff.
    """
    game = match_requests(size, seed, stop=stop, seconds=seconds, overtime=overtime, scene=scene,
                          stable_pickups=stable_pickups)
    frames, reset = next(game)
    while True:
        controls = blue(frames[0], reset), orange(frames[1], reset)
        try:
            frames, reset = game.send(controls)
        except StopIteration as end:
            return end.value


def match_requests(size, seed, *, stop=None, seconds=300, overtime=60, scene=None, stable_pickups=False):
    """One reference field. Yield both views and receive two sets of controls."""
    if not (isfinite(seconds) and isfinite(overtime) and seconds >= 1 / 60 and overtime >= 0):
        raise ValueError("Invalid match clock")
    _check_stop(stop)
    sim = Simulation(seed, size, reference=True, stable_pickups=stable_pickups)
    if stable_pickups and not sim.stable_pickups:
        warn("Could not verify tied boost priority. Using native reference physics.", RuntimeWarning)
    elapsed, scores = 0, (0, 0)
    regulation = round(seconds * 60)
    for limit in (regulation, regulation + round(overtime * 60)):
        while elapsed < limit:
            if elapsed == 0 and scene is not None:
                sim.reset_scene(scene)
            else:
                sim.reset("kickoff")
            count, goal = yield from _play(sim, size, None, stop, limit - elapsed, elapsed, scores, regulation)
            elapsed += count
            if goal:
                blue_goal, orange_goal = sim.frame(0).scores
                scores = scores[0] + blue_goal, scores[1] + orange_goal
                if elapsed > regulation:
                    return scores
        if scores[0] != scores[1]:
            break
    return scores


def play_pair(size, seed, challenger, opponent, *, stop=None, scene=None):
    """Return the challenger's goal differential once on each side."""
    blue, orange = play_match(size, seed, challenger, opponent, stop=stop, scene=scene)
    away_blue, away_orange = play_match(size, seed, opponent, challenger, stop=stop, scene=scene)
    return blue - orange, away_orange - away_blue


def run_skill(size, seed, slot, skill, team, opponent, *, stop=None, difficulty=.75, legacy=False, strict=True):
    """One held-out five-second start. The measured learner may be on either side."""
    _check_stop(stop)
    sim = Simulation(seed, size, reference=True)
    reset_skill(sim, size, slot, skill, Random(seed), difficulty, legacy=legacy, approaches=strict and not legacy)
    start = sim.frame(slot)
    teams = (opponent, team) if slot % 2 else (team, opponent)
    # Match the training observation cadence, including brief touches
    # between consecutive policy calls.
    trial = None if legacy else CoreAttempt(skill, start, strict=strict)
    for _, _, touched in _play(sim, size, teams, stop, 5 * 60, trial=trial, slot=slot):
        if trial is not None and trial.closed:
            return trial.success
        if legacy and skill_success(skill, start, sim.frame(slot), touched[slot]):
            return True
    return False


def _points(pair):
    if len(pair) != 2 or any(type(d) is not int for d in pair):
        raise ValueError("Expected two integer goal differences, one per side")
    return sum(1 if d > 0 else .5 if d == 0 else 0 for d in pair)


def paired_matches(matches):
    """Compare both policies on each start, grouping colors and opponents together."""
    opponents = {}
    n = min((len(rows) for rows in matches.values()), default=0)
    # Collapse correlated side swaps and repeated opponents to one sign
    # per independent seed. A blowout can't outweigh many narrow losses.
    deltas = [0] * n
    for name, rows in matches.items():
        before = after = before_goals = after_goals = 0
        for i, (old, new) in enumerate(rows):
            previous, current = _points(old), _points(new)
            before += previous
            after += current
            before_goals += sum(old)
            after_goals += sum(new)
            if i < n:
                deltas[i] += current - previous
        opponents[name] = {"pairs": len(rows), "pointsBefore": before, "pointsAfter": after,
                           "goalDiffBefore": before_goals, "goalDiffAfter": after_goals}
    better = sum(d > 0 for d in deltas)
    worse = sum(d < 0 for d in deltas)
    differences = better + worse
    # Exact one-sided paired sign test, excluding tied seed groups.
    p = sum(comb(differences, i) for i in range(better, differences + 1)) / (1 << differences)
    return dict(better=better, worse=worse, tied=n - differences, p=p, opponents=opponents)


def paired_skills(skills):
    drills = {}
    for skill in SKILLS:
        rows = skills.get(skill, ())
        before = after = 0
        for old, new in rows:
            if type(old) is not bool or type(new) is not bool:
                raise ValueError("Expected two boolean skill outcomes")
            before += old
            after += new
        drills[skill] = {"trials": len(rows), "before": before, "after": after}
    return drills


def promotion_gate(matches, skills, *, legacy=False):
    """Preserve the original rules for resumed v1–3 assessments."""
    reasons = []
    if len(matches) < MIN_OPPONENTS:
        reasons.append("Too few opponents")
    n = min((len(rows) for rows in matches.values()), default=0)
    if n < (8 if legacy else MIN_SEEDS) or any(len(rows) != n for rows in matches.values()):
        reasons.append("Incomplete paired matches")
    stats = paired_matches(matches)
    for name, row in stats["opponents"].items():
        if row["pointsAfter"] < row["pointsBefore"] or row["goalDiffAfter"] < row["goalDiffBefore"]:
            reasons.append(f"Regression against {name}")
    # Require a full scheduled batch, not a different result on every
    # start. Ties still carry no evidence. The exact test needs at least
    # seven positive differences even when there are no losses.
    if ((legacy and stats["better"] + stats["worse"] < 8) or stats["p"] > .01
            or sum(r["pointsAfter"] - r["pointsBefore"] for r in stats["opponents"].values()) <= 0):
        reasons.append("Insufficient evidence of improvement")
    drills = paired_skills(skills)
    for skill, row in drills.items():
        if row["trials"] < MIN_SKILL_TRIALS:
            reasons.append(f"Too few {skill} trials")
        elif row["after"] < row["before"]:
            reasons.append(f"Regression in {skill}")
    return dict(stats, accepted=not reasons, reasons=reasons, skills=drills)
