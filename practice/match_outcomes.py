"""Per-game touch outcomes. Only the scorekeeper sees what followed an action."""
from dataclasses import dataclass
from math import dist, hypot

from match_guard import incoming
from match_policy import goal_lane

EXTRA_COUNTS = ("kickoffShots", "contestedTouches", "retained", "giveaways", "completedPasses",
                "createdShots", "pressureWins", "followUps", "delayedGiveaways",
                "buildupShots", "defendersBeaten", "sustainedAttacks", "ownGoalTouches")

PRESSURE_BONUS = .04


@dataclass(slots=True)
class Setup:
    """One preceding touch, never an unbounded list of possession history."""
    slot: int
    release: int
    retained: bool
    linked: bool
    directed: bool
    paid: bool = False
    advance: float = 0.
    origin: int | None = None


@dataclass(slots=True)
class Attack:
    """One initiating action, carried forward only through verified links."""
    slot: int
    tick: int
    y: float
    to_goal: float
    defender: int | None


@dataclass(slots=True)
class Recovery:
    """An opponent touched a loose ball but has not yet secured it."""
    owner: int
    release: int
    receiver: int
    tick: int
    settled: int = 0


@dataclass(slots=True)
class Contact:
    slot: int
    key: str
    tick: int
    point: tuple
    velocity: tuple
    last: int
    launched: bool
    shot: bool
    save: bool
    resolved: bool = False
    retained: bool = False
    setup: Setup | None = None
    last_point: tuple | None = None
    pressured: bool = False
    follow: bool = False
    advance: float = 0.
    buildup: Setup | None = None
    attack: Attack | None = None
    held: int = 0

    @property
    def release_point(self):
        return self.last_point or self.point


def controlled(frame):
    return (not frame.me.demolished and dist(frame.me.pos, frame.ball) <= 290
            and dist(frame.me.vel, frame.velocity) <= 750)


def _racing(car, ball, speed):
    """Use the car's own approach, not an incoming ball closing the gap."""
    if car.demolished:
        return False
    dx, dy, dz = (b-p for b, p in zip(ball, car.pos))
    vx, vy, vz = car.vel
    return dx*vx+dy*vy+dz*vz > speed*hypot(dx, dy, dz)


def _pressure(before, us, slot, d):
    f = before[2*slot+us]
    if not _racing(f.me, f.ball, 250.):
        return False, None
    pressured, nearest, defender = False, 1350., None
    for index in range(1-us, len(before), 2):
        rival = before[index].me
        gap = dist(rival.pos, f.ball)
        if rival.demolished or gap >= nearest:
            continue
        closing = _racing(rival, f.ball, 250.)
        pressured |= gap < 350 or closing
        # A trailing car or stationary blocker may apply pressure but
        # cannot count as a defender we beat on the way to goal.
        if closing and d*(rival.pos[1]-f.ball[1]) > 120:
            nearest, defender = gap, index
    return pressured, defender


def directed(prev, point):
    """At least 500 units of separation along the release direction."""
    vx, vy, _ = prev.velocity
    px, py, _ = prev.release_point
    x, y = point[0]-px, point[1]-py
    return vx*x + vy*y >= max(500., .8*hypot(x, y)) * max(400., hypot(vx, vy))


def on_target(frame, side):
    # RocketSim records the goal when the entire ball crosses. Its center
    # can already be inside the net, past the plane used by goal_lane.
    x, y, z = frame.ball
    d = 1 if side == 0 else -1
    return goal_lane(frame, side) or (
        d*y >= 5120 and abs(x) <= 810 and z < 565 and d*frame.velocity[1] > 0)


def _direct_own_path(frame):
    """Reject paths needing a bank or a rebound to reach our net."""
    x, y, _ = frame.ball
    vx, vy, _ = frame.velocity
    d = frame.me.direction
    if d*vy >= 0:
        return False
    crossing = max(0., (-5120.*d-y)/vy)
    return (abs(x+vx*crossing) <= 810. and
            (on_target(frame, 1-frame.me.team) or bool(incoming(frame))))


class Outcomes:
    """One touch can earn each outcome once. Windows are in 15 Hz motor ticks."""
    def __init__(self, side):
        self.side = side
        self.d = 1 if side == 0 else -1
        self.prev = None
        self.opening = None
        self.kickoff_flight = None
        self.own_goal = None
        self.recovery = None
        self.attack_paid = False
        self.can_save = True

    def step(self, before, after, keys, tick, counts, original=None, receive=None, *, feedback=None, seats=None, verified=None):
        """Return rewards in learner order. With original(slot, tick, bonus),
        delayed rewards go directly to the initiating action instead.
        receive(slot, release_tick) identifies the off-ball decision leading to a verified reception.
        """
        us, them, d = self.side, 1-self.side, self.d
        rewards = [0.] * len(keys)
        f, a = before[us], after[us]
        # Simulation returns the goal delta here. The input frames instead
        # carry the running scoreboard, which can already be non-zero.
        net = a.scores[us]-a.scores[them]
        ours = [i for i, car in enumerate(after[us::2]) if car.touched]
        theirs = [car for car in after[them::2] if car.touched]
        # Do this before creating a contact, so statistics, instructor labels
        # and both learners agree. Putting the ball on our own net cannot set
        # up a verified save, even when a different teammate clears it.
        if theirs:
            self.can_save = True
        elif ours and not on_target(f, them) and on_target(a, them):
            self.can_save = False
        # A kickoff 50 can span two adjacent action windows. RocketSim's
        # kickoff flag drops at the first collision, even for the loser.
        if f.kickoff:
            self.opening = tick if ours or theirs else None
        kickoff = f.kickoff or (self.opening is not None and tick-self.opening <= 2
                                and hypot(*f.ball[:2]) < 350)
        if ours:
            counts["touches"] += len(ours)
            counts["openTouches"] += len(ours) * (not kickoff)
            if theirs:
                counts["contestedTouches"] += len(ours)
        # The first bumper can briefly send the ball straight at the net
        # before the other kickoff car blocks it. Wait three clean 15 Hz
        # intervals and require the ball to clear the midfield challenge.
        if self.kickoff_flight is not None:
            release, y, aimed = self.kickoff_flight
            if ours or theirs or f.kickoff or net < 0:
                self.kickoff_flight = None
            elif net > 0 or (aimed and tick-release >= 3 and
                             d*(a.ball[1]-y) >= 1000 and on_target(a, us)):
                # A slow direct goal can exceed the initial forecast horizon.
                counts["kickoffShots"] += 1
                self.kickoff_flight = None
            elif aimed and not on_target(a, us):
                # A rebound can still yield a goal, but no projected shot.
                self.kickoff_flight = (release, y, False)
        if kickoff:
            self.prev = None
            self.own_goal = None
            self.recovery = None
            self.attack_paid = False
            if len(ours) == 1 and not theirs:
                if net > 0:
                    counts["kickoffShots"] += 1
                elif not net:
                    self.kickoff_flight = (tick, a.ball[1], on_target(a, us))
            return rewards

        self.opening = None
        prev = self.prev
        if prev and tick-prev.last >= 90:
            self.prev = prev = None
            self.attack_paid = False
        if not (ours or prev or self.recovery):
            return rewards

        def pay(slot, when, value):
            # The action at this tick is stored by the rollout after step().
            # The oldest stored action is 42 motor ticks back, including
            # any time between a pass, a strike and its confirmation.
            if tick-when > 42:
                return
            if when == tick or original is None:
                rewards[slot] += value
            else:
                original(slot, when, value)

        # Keep the final touch separate from a carry's earlier reward anchor.
        # Any new contact cancels attribution, even a teammate's failed save.
        if ours or theirs:
            self.own_goal = None
            if (len(ours) == 1 and not theirs and
                    dist(f.velocity[:2], a.velocity[:2]) >= 180. and _direct_own_path(a)
                    and not on_target(f, them) and not incoming(f)):
                self.own_goal = ours[0], tick
        if self.own_goal is not None:
            slot, when = self.own_goal
            if tick-when > 42 or net > 0 or (tick != when and not _direct_own_path(a)):
                self.own_goal = None
            elif net < 0:
                counts["ownGoalTouches"] += 1
                if verified is not None:
                    verified.own_goal = slot, when
                pay(slot, when, -.32)
                self.own_goal = None

        # A defender's first deflection alone is not proof of a turnover.
        # Allow the same opponent half a second to settle or take a second
        # touch on target. Never attribute another player's play to this loss.
        lost = self.recovery
        if lost is not None:
            rival = after[lost.receiver]
            if (ours or tick-lost.tick > 8 or rival.me.demolished or
                    any(other is not rival for other in theirs)):
                self.recovery = None
            else:
                lost.settled = lost.settled+1 if controlled(rival) else 0
                counter = rival.touched and on_target(a, them) and not on_target(f, them)
                if net <= 0 and (counter or lost.settled >= 3):
                    self.recovery = None
                    counts["giveaways"] += 1
                    counts["delayedGiveaways"] += 1
                    if verified is not None:
                        verified.giveaway = lost.owner, lost.release
                    pay(lost.owner, lost.release, -.12 if counter else -.06)
                if net:
                    self.recovery = None
        if not (ours or prev):
            return rewards

        def link(hit):
            setup = hit.setup
            if not setup or setup.paid or tick-setup.release > 42:
                return
            setup.paid = True
            if feedback is not None and setup.directed and setup.origin is not None:
                feedback.confirm(setup.origin)
            if not setup.retained:
                counts["retained"] += 1
                pay(setup.slot, setup.release, .055-setup.advance)
            if setup.linked:
                counts["chains"] += 1
                if setup.slot != hit.slot:
                    pay(hit.slot, hit.tick, .045)
            if setup.slot != hit.slot:
                counts["teamPlays"] += 1
                if setup.directed:
                    counts["completedPasses"] += 1
                    if verified is not None:
                        verified.passed = setup.slot, setup.release, hit.slot
                    pay(setup.slot, setup.release, .065)
                    if receive is not None:
                        receive(hit.slot, setup.release)

        def advance(hit, frames, shot=False):
            # Breaking a challenge and sustaining a deep attack share one
            # budget. No reward for a clearance or just entering a zone.
            run = hit.attack
            if self.attack_paid or run is None or tick-run.tick > 42:
                return
            x, y, z = frames[us].ball
            gain = d*(y-run.y)
            if gain < 400 or d*y < 0:
                return
            if run.defender is not None:
                defender = frames[run.defender].me
                if (defender.demolished or d*(y-defender.pos[1]) < 320
                        or dist(defender.pos, frames[us].ball) < 450):
                    return
                counts["defendersBeaten"] += 1
                pay(run.slot, run.tick, .045)
            elif (not shot and tick-run.tick >= 8 and gain >= 650
                  and hypot(x, 5120-d*y, z) < min(2900, run.to_goal-250)):
                counts["sustainedAttacks"] += 1
                pay(run.slot, run.tick, .03)
            else:
                return
            self.attack_paid = True

        def confirm_shot(hit, frames):
            counts["shots"] += 1
            if verified is not None:
                verified.shot = hit.slot, hit.tick
            hit.resolved = True
            if feedback is not None:
                feedback.confirm(hit.tick, shot=True)
            pay(hit.slot, hit.tick, .24)
            link(hit)
            setup = hit.setup
            if setup and setup.directed and tick-setup.release <= 42:
                # Reward the pass or setup touch, not the shooter's current
                # action. A wide rebound or a contested touch cannot earn it.
                counts["createdShots"] += 1
                pay(setup.slot, setup.release, .12)
            # Pay at most one earlier link, even for a long passing move.
            earlier = hit.buildup
            if earlier and tick-earlier.release <= 42:
                counts["buildupShots"] += 1
                pay(earlier.slot, earlier.release, .05)
                if (feedback is not None and not earlier.paid and earlier.origin is not None
                        and tick-earlier.origin <= 42):
                    feedback.confirm(earlier.origin)
            advance(hit, frames, shot=True)

        # Check the result *before* a subsequent hit changes the flight.
        # No credit for a predicted shot which immediately goes wide, or
        # for a momentary deflection that rebounds into our own goal lane.
        if prev and tick-prev.tick <= 42 and not prev.resolved and (prev.shot or prev.save):
            observation = before if ours or theirs else after
            end = observation[us]
            if prev.shot:
                progress = d*(end.ball[1]-prev.point[1])
                scored = net > 0 and not theirs and (not ours or on_target(f, us))
                headed_in = on_target(end, us)
                if scored or (progress >= 300 and headed_in):
                    confirm_shot(prev, observation)
                elif not headed_in:
                    prev.shot = False
            elif prev.save:
                if net < 0 or on_target(end, them):
                    prev.save = False
                elif tick-prev.tick >= 4 and (dist(end.ball, prev.point) >= 200
                                               or controlled(observation[2*prev.slot+us])):
                    counts["saves"] += 1
                    self.can_save = bool(theirs)
                    if verified is not None:
                        verified.save = prev.slot, prev.tick
                    prev.resolved = True
                    pay(prev.slot, prev.tick, .32)
                    link(prev)

        # Collision order inside a single control interval is unknown.
        if theirs or len(ours) > 1:
            if theirs:
                self.attack_paid = False
            if (prev and not ours and len(theirs) == 1 and prev.launched
                    and not (prev.resolved or prev.shot or prev.save)
                    and 3 <= tick-prev.last <= 32 and dist(prev.release_point, f.ball) >= 280):
                counter = net < 0 or (on_target(a, them) and not on_target(f, them))
                if controlled(theirs[0]) or counter:
                    counts["giveaways"] += 1
                    if verified is not None:
                        verified.giveaway = prev.slot, prev.last
                    pay(prev.slot, prev.last, -.18 if counter else -.12)
                elif not net and not on_target(f, them):
                    self.recovery = Recovery(prev.slot, prev.last, after.index(theirs[0]), tick)
            self.prev = None
            return rewards

        if ours and net >= 0:
            i = ours[0]
            # A graze on a ball already headed in is not a new shot.
            impact = dist(f.velocity, a.velocity) >= 180
            launched = impact and (not on_target(f, us) or (
                not (prev and prev.shot) and d*(a.velocity[1]-f.velocity[1]) >= 300))
            shot = launched and (net > 0 or on_target(a, us))
            save = self.can_save and impact and on_target(f, them) and not on_target(a, them)
            repeat = prev and prev.slot == i and tick-prev.last < 3
            if repeat and not (shot or save) and (prev.launched or not launched):
                # Keep the carry anchor, but measure a pass or turnover
                # from where the ball actually left, including a final cut.
                prev.last, prev.last_point, prev.velocity = tick, a.ball, a.velocity
            else:
                self.prev = Contact(i, keys[i], tick, a.ball, a.velocity, tick, launched, shot, save)
                if feedback is not None and launched and not on_target(f, us):
                    feedback.contact(tick, seats[i].proposal)
                # Only a new forward impulse can initiate an attack. Shots
                # require confirmation before any challenge credit.
                if (launched and not (save or net) and d*(a.velocity[1]-f.velocity[1]) >= 180
                        and d*a.velocity[1] > 0 and not on_target(f, them)):
                    pressed, rival = _pressure(before, us, i, d)
                    self.prev.pressured = pressed and not shot
                    if not self.attack_paid:
                        x, y, z = a.ball
                        self.prev.attack = Attack(i, tick, y, hypot(x, 5120-d*y, z), rival)
                if repeat and prev.setup and prev.setup.paid and not prev.resolved and tick-prev.tick <= 2:
                    # A receiver may take a settling touch before the strike.
                    self.prev.setup = prev.setup
                elif prev and prev.launched and not prev.resolved:
                    if (prev.slot == i and prev.retained and tick-prev.tick <= 42
                            and controlled(before[us+2*i])):
                        # An established carry can end in a flick immediately
                        # after a dribble contact. Pay the start of the carry.
                        self.prev.setup = Setup(i, prev.tick, True, False, True, paid=True)
                    elif 3 <= tick-prev.last <= 42 and dist(prev.release_point, f.ball) >= 350:
                        self.prev.setup = Setup(prev.slot, prev.last, prev.retained,
                                                i != prev.slot or prev.key != keys[i],
                                                directed(prev, f.ball), advance=prev.advance,
                                                origin=prev.tick)
                    # A receiver has to control the ball or produce an
                    # observed shot/save. A hard loose touch proves neither.
                    if controlled(after[us+2*i]):
                        link(self.prev)
                        if (prev.slot == i and not net and not (shot or save)
                                and 3 <= tick-prev.last <= 36
                                and d*(f.ball[1]-prev.release_point[1]) >= 350):
                            self.prev.follow = True
                if prev and not prev.resolved:
                    setup = self.prev.setup
                    if setup and setup.directed:
                        # A rapid settle then strike reuses the immediate
                        # pass. Never count that release a second time.
                        if setup is prev.setup:
                            self.prev.buildup = prev.buildup
                        elif prev.setup and prev.setup.directed:
                            self.prev.buildup = prev.setup
                        if prev.attack and tick-prev.attack.tick <= 42 and (
                                not self.prev.attack or self.prev.attack.defender is None):
                            self.prev.attack = prev.attack
                    elif (shot and not setup and i == prev.slot and tick-prev.last <= 6
                          and prev.setup and prev.setup.directed and prev.setup.paid
                          and controlled(before[us+2*i])):
                        # A soft reception may not launch the ball again.
                        # Keep its passer if the same receiver shoots in control.
                        self.prev.buildup = prev.setup
                        if prev.attack and not self.prev.attack:
                            self.prev.attack = prev.attack
            if net > 0 and shot:
                confirm_shot(self.prev, after)
        if net:
            if net > 0:
                counts["driveGoals"] += 1
                if not ours and prev.launched and not prev.resolved:
                    # Direct long goals may exceed the goal_lane horizon.
                    confirm_shot(prev, after)
            self.prev = None
            self.attack_paid = False
            return rewards

        if (not self.attack_paid and prev and self.prev is prev and prev.attack
                and not (prev.resolved or prev.shot or prev.save)):
            # A single frame of proximity on the receiving end isn't control.
            prev.held = prev.held+1 if controlled(after[2*prev.slot+us]) else 0
            if prev.held >= 4 and d*a.velocity[1] > 0:
                advance(prev, after)

        # A skill switch is not itself a useful second touch. Pay the action
        # that caught the ball once the player has continued to control it.
        # This shares a .055 budget with pressure and possession credit.
        if prev and self.prev is prev and prev.follow:
            if tick-prev.tick > 6 or not controlled(after[2*prev.slot+us]):
                prev.follow = False
            elif tick-prev.tick >= 3 and d*(a.ball[1]-prev.point[1]) >= 120:
                counts["followUps"] += 1
                pay(prev.slot, prev.tick, .045-prev.advance)
                prev.advance, prev.follow = .045, False

        # Five clear intervals must follow the impact. Another car touching,
        # a repeated dribble contact or a goal invalidates this window.
        if (prev and self.prev is prev and prev.pressured and prev.tick == prev.last
                and tick-prev.tick == 5
                and not after[2*prev.slot+us].me.demolished
                and d*(a.ball[1]-prev.point[1]) > 250 and d*a.velocity[1] > 500):
            counts["pressureWins"] += 1
            if verified is not None:
                verified.pressure = prev.slot, prev.tick
            if prev.advance < PRESSURE_BONUS:
                pay(prev.slot, prev.tick, PRESSURE_BONUS-prev.advance)
                prev.advance = PRESSURE_BONUS

        # A sustained carry requires matched speed, proximity and real
        # attacking progress, even if RocketSim keeps reporting touches.
        if (prev and self.prev is prev and prev.launched and not prev.retained
                and 6 <= tick-prev.tick <= 42 and d*(a.ball[1]-prev.point[1]) >= 250
                and controlled(after[2*prev.slot+us])):
            prev.retained = True
            if feedback is not None:
                feedback.confirm(prev.tick)
            counts["retained"] += 1
            if verified is not None:
                verified.control = prev.slot, prev.tick
            # A pressure win is an advance on possession credit. A later
            # carry or controlled reception only pays the remaining amount.
            pay(prev.slot, prev.tick, .055-prev.advance)
        return rewards
