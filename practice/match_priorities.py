"""Autonomous learning uses observed team results, never prescribed controls."""
from dataclasses import dataclass

from match_forecast import forecast
from match_guard import incoming
from match_outcomes import Outcomes, controlled, on_target
from neural_intercept import HORIZON, intercepts

GOAL = 4.5
CONCEDE = 5.
RESULT = 2.
# Keep each side's actual goals more valuable than collecting intermediate
# rewards. A steal alone cannot repay voluntarily handing over the ball.
OPPONENT = .18
DENIAL = .12
SAVE = .65
SHOT = .24
PASS = .09
FINISH = .55

METRICS = ("decisions", "goalsFor", "goalsAgainst", "saves", "assists",
           "ourPossessions", "theirPossessions", "denials", "shots")


@dataclass(slots=True)
class Verified:
    """Source seats and decision ticks from the shared physical outcome checks."""
    passed: tuple | None = None
    shot: tuple | None = None
    save: tuple | None = None
    pressure: tuple | None = None
    control: tuple | None = None
    giveaway: tuple | None = None
    own_goal: tuple | None = None

    def append_to(self, events):
        for label, hit in (("shot", self.shot), ("save", self.save), ("pass", self.passed),
                           ("pressure", self.pressure), ("control", self.control),
                           ("giveaway", self.giveaway), ("ownGoal", self.own_goal)):
            if hit is not None:
                events.append((hit[1], hit[0], label))


def potential(frame):
    """A lead in the race matters most to the team that can still stop a shot."""
    if frame.kickoff:
        return 0.
    frame = forecast(frame)
    side = frame.me.team
    times = [HORIZON, HORIZON]
    for hit in intercepts(frame).values():
        times[hit.car.team] = min(times[hit.car.team], hit.time)
    ours, theirs = times[side], times[1-side]
    # Use the best intercept on each team. Sending a second teammate toward
    # the same ball adds nothing unless it actually improves the team race.
    race = .22*max(-1., min(1., (theirs-ours)/.8))
    field = .24*frame.me.direction*frame.ball[1]/5200.
    threat = incoming(frame)
    if threat:
        deadline = threat[-1][0]
        late = min(1., max(0., (ours-deadline+.2)/.6))
        return field - .45 - .25*max(0., 1.-deadline/3.) - .35*late
    return field + race + (.28 if on_target(frame, side) else 0.)


class Objectives:
    """One side, from a restart to the next goal, across any PPO boundaries."""
    def __init__(self, side):
        self.side = side
        self.outcomes = Outcomes(side)
        self.owner = self.lost = self.recovery = None
        self.passer = self.strike = None
        self.progress = None
        self.denied = self.shot_paid = self.pass_paid = False
        self.can_save = True
        self.hold = 0

    def step(self, before, after, tick, counts, credit, *, terminal=False, result=0):
        us, them = self.side, 1-self.side
        f, end = before[us], after[us]
        # Only the post-physics frame contains this interval's score delta.
        scored, conceded = end.scores[us], end.scores[them]
        ours = [i for i, a in enumerate(after[us::2]) if a.touched]
        theirs = any(a.touched for a in after[them::2])
        bonus = [0.] * (len(after)//2)

        def pay(i, when, value):
            if tick-when > 42:
                return
            if when == tick:
                bonus[i] += value
            else:
                credit(i, when, value)

        # Retain verified giveaway and own-goal costs. Use the events below
        # instead of stacking every carry, repeated shot and tactical bonus.
        def cost(i, when, amount):
            if amount < 0:
                pay(i, when, amount)

        self.verified = events = Verified()
        raw = self.outcomes.step(before, after, [None]*len(bonus), tick, counts,
                                 original=cost, verified=events)
        for i, value in enumerate(raw):
            cost(i, tick, value)

        previous = self.progress if self.progress is not None else potential(f)
        self.progress = 0. if scored or conceded or terminal else potential(end)
        shared = GOAL*scored - CONCEDE*conceded + RESULT*result + self.progress-previous

        # Count separate spells of exclusive contact. A simultaneous 50/50
        # has no known winner. A string of dribble taps is one spell.
        if theirs or len(ours) > 1:
            self.passer = self.strike = self.recovery = None
            self.hold = 0
        if theirs:
            self.can_save = True
        if theirs and not ours and self.owner != them and self.lost is None:
            self.lost = tick
        if ours:
            self.lost = None
        # Until the block window closes the possession is provisional. Quick
        # blocks cannot reset payout limits or create repeated recovery awards.
        if self.lost is not None and tick-self.lost >= 2 and not scored:
            counts["theirPossessions"] += 1
            self.owner, self.lost = them, None
            shared -= OPPONENT
        if ours and not theirs and self.owner != us:
            counts["ourPossessions"] += 1
            if self.owner == them and len(ours) == 1:
                self.recovery = ours[0], tick
            self.owner = us
            self.denied = self.shot_paid = self.pass_paid = False

        if events.save and self.can_save and not conceded:
            pay(*events.save, SAVE)
            self.can_save = False
        if events.shot and not self.shot_paid and not conceded:
            pay(*events.shot, SHOT)
            self.shot_paid = True

        if not theirs and len(ours) <= 1:
            if ours:
                if self.passer and self.passer[2] != ours[0]:
                    self.passer = None
                self.strike = None
                # Steer a clearance toward our own net and then stop it:
                # the apparent save should not create a training opportunity.
                if not on_target(f, them) and on_target(end, them):
                    self.can_save = False
            if events.passed and (not ours or events.passed[2] == ours[0]):
                self.passer = events.passed
                if not self.pass_paid and not conceded:
                    pay(*self.passer[:2], PASS)
                    self.pass_paid = True
            if events.shot and (not ours or events.shot == (ours[0], tick)):
                self.strike = events.shot
            if scored and self.strike:
                shooter, hit = self.strike
                pay(shooter, hit, FINISH)
                if self.passer:
                    giver, when, receiver = self.passer
                    if giver != shooter == receiver and when < hit and tick-when <= 42:
                        counts["assists"] += 1
                        pay(giver, when, FINISH)

        # A graze does not prove a recovery. Require a won challenge,
        # actual control or a verified result before paying the original hit.
        win = events.pressure
        if self.recovery:
            slot, when = self.recovery
            if tick-when > 12 or (ours and slot not in ours):
                self.recovery = None
            else:
                secure = controlled(after[2*slot+us]) and not any(map(controlled, after[them::2]))
                self.hold = self.hold+1 if secure else 0
                if self.hold >= 3 or events.shot or events.save or events.passed:
                    win = self.recovery
        if (win and self.owner == us and not self.denied and not theirs and not conceded
                and not on_target(end, them)):
            pay(*win, DENIAL)
            counts["denials"] += 1
            self.denied = True
            self.recovery = None
        return [shared + personal for personal in bonus]
