"""Per-game touch outcomes. Only the scorekeeper sees what followed an action."""
from dataclasses import dataclass
from math import dist, hypot

from match_policy import goal_lane

EXTRA_COUNTS = ("kickoffShots", "contestedTouches", "retained", "giveaways", "completedPasses")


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


def controlled(frame):
    return (not frame.me.demolished and dist(frame.me.pos, frame.ball) <= 290
            and dist(frame.me.vel, frame.velocity) <= 750)


def directed(prev, point):
    """At least 500 units of separation along the original pass direction."""
    vx, vy, _ = prev.velocity
    x, y = point[0]-prev.point[0], point[1]-prev.point[1]
    return vx*x + vy*y >= max(500., .8*hypot(x, y)) * max(400., hypot(vx, vy))


def on_target(frame, side):
    # RocketSim records the goal when the entire ball crosses. Its center
    # can already be inside the net, past the plane used by goal_lane.
    x, y, z = frame.ball
    d = 1 if side == 0 else -1
    return goal_lane(frame, side) or (
        d*y >= 5120 and abs(x) <= 810 and z < 565 and d*frame.velocity[1] > 0)


class Outcomes:
    """One touch can earn each outcome once. Windows are in 15 Hz motor ticks."""
    def __init__(self, side):
        self.side = side
        self.d = 1 if side == 0 else -1
        self.prev = None
        self.opening = None
        self.kickoff_flight = False

    def step(self, before, after, keys, tick, counts, original=None, receive=None):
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
        if self.kickoff_flight and (ours or theirs or net):
            # A slow untouched kickoff goal can exceed the prediction horizon.
            if net > 0 and not (ours or theirs):
                counts["kickoffShots"] += 1
            self.kickoff_flight = False
        if kickoff:
            self.prev = None
            if ours and not theirs:
                if net > 0 or goal_lane(a, us):
                    counts["kickoffShots"] += 1
                else:
                    self.kickoff_flight = not net
            return rewards

        self.opening = None
        prev = self.prev
        if prev and tick-prev.last >= 90:
            self.prev = prev = None
        if not (ours or prev):
            return rewards

        def pay(value, when=None):
            if original is None:
                rewards[prev.slot] += value
            else:
                original(prev.slot, prev.tick if when is None else when, value)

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
                    counts["shots"] += 1
                    prev.resolved = True
                    pay(.24)
                elif not headed_in:
                    prev.shot = False
            elif prev.save:
                if net < 0 or on_target(end, them):
                    prev.save = False
                elif tick-prev.tick >= 4 and (dist(end.ball, prev.point) >= 200
                                               or controlled(observation[2*prev.slot+us])):
                    counts["saves"] += 1
                    prev.resolved = True
                    pay(.32)

        # Collision order inside a single control interval is unknown.
        if theirs or len(ours) > 1:
            if (prev and not ours and len(theirs) == 1 and not prev.resolved
                    and 3 <= tick-prev.last <= 23 and dist(prev.point, f.ball) >= 280
                    and (controlled(theirs[0]) or goal_lane(a, them) or net < 0)):
                counts["giveaways"] += 1
                pay(-.12, prev.last)
            self.prev = None
            return rewards

        if ours and net >= 0:
            i = ours[0]
            # A graze on a ball already headed in is not a new shot.
            impact = dist(f.velocity, a.velocity) >= 180
            launched = impact and (not on_target(f, us) or (
                not (prev and prev.shot) and d*(a.velocity[1]-f.velocity[1]) >= 300))
            shot = launched and (net > 0 or on_target(a, us))
            save = impact and on_target(f, them) and not on_target(a, them)
            if prev and prev.slot == i and tick-prev.last < 3 and not (shot or save):
                # Keep the original anchor through repeated dribble contacts.
                prev.last = tick
            else:
                if prev and 3 <= tick-prev.last <= 42 and dist(prev.point, f.ball) >= 350:
                    teammate = i != prev.slot
                    useful = (controlled(after[us+2*i]) or shot or save
                              or (impact and d*a.velocity[1] >= 600 and d*(a.ball[1]-prev.point[1]) > 200))
                    if useful:
                        if not prev.retained:
                            counts["retained"] += 1
                            pay(.055, prev.last)
                        if teammate or prev.key != keys[i]:
                            counts["chains"] += 1
                            rewards[i] += .045
                        if teammate:
                            counts["teamPlays"] += 1
                            if prev.launched and directed(prev, f.ball):
                                counts["completedPasses"] += 1
                                pay(.065, prev.last)
                                if receive is not None:
                                    receive(i, prev.last)
                self.prev = Contact(i, keys[i], tick, a.ball, a.velocity, tick, launched, shot, save)
            if net > 0 and shot:
                counts["shots"] += 1
                rewards[i] += .24
        if net:
            if net > 0:
                counts["driveGoals"] += 1
                if not ours and prev.launched and not prev.resolved:
                    # Direct long goals may exceed the goal_lane horizon.
                    counts["shots"] += 1
                    if tick-prev.tick <= 42:
                        pay(.24)
            self.prev = None
            return rewards

        # A sustained carry requires matched speed, proximity and real
        # attacking progress, even if RocketSim keeps reporting touches.
        if (prev and self.prev is prev and not prev.retained
                and 6 <= tick-prev.tick <= 42 and d*(a.ball[1]-prev.point[1]) >= 250
                and controlled(after[2*prev.slot+us])):
            prev.retained = True
            counts["retained"] += 1
            pay(.055)
        return rewards
