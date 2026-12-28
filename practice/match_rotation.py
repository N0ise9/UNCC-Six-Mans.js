"""Coordination and physical challenge scoring from public, pre-action motion."""
from dataclasses import dataclass
from math import cos, dist, hypot, sin

from arena import Car
from neural_intercept import HORIZON, intercepts
from match_guard import incoming, intercept
from policy import arrival

SIGNALS = 16
CONFLICT_COST = .024


@dataclass(frozen=True, slots=True)
class Assignment:
    rank: int
    leader: int
    point: tuple
    yielding: bool
    danger: bool
    advantage: float
    features: tuple


@dataclass(frozen=True, slots=True)
class Approach:
    car: Car
    eta: float
    point: tuple
    gap: float
    closing: float
    carry: bool
    committed: bool


def _approach(f, hit):
    car = hit.car
    x, y, z = car.pos
    vx, vy, vz = car.vel
    bx, by, bz = f.ball
    gap = dist(car.pos, f.ball)
    eta = hit.time
    if eta >= HORIZON:
        eta = HORIZON + arrival(car, f)
    # No seat-private touch flag. A nearby car controlling a moving ball
    # keeps the play even if the next car is faster in a straight line.
    carry = (car.grounded and bz < 245 and gap < 230 and hypot(*f.velocity[:2]) > 150
             and (by-y)*car.direction > -65 and dist(car.vel, f.velocity) < 470)
    # Check motion toward the forecast contact, not ball velocity toward a
    # stationary car. A post-touch car already travelling away has released.
    dx, dy, dz = (hit.point[0]-x, hit.point[1]-y, hit.point[2]-z)
    length = max(1., hypot(dx, dy, dz))
    closing = (vx*dx+vy*dy+vz*dz)/length
    toward = (vx*(bx-x)+vy*(by-y)+vz*(bz-z))/max(1., gap)
    facing = ((cos(car.yaw)*dx+sin(car.yaw)*dy)*cos(car.pitch)+sin(car.pitch)*dz)/length
    speed = hypot(vx, vy, vz)
    # The forecast must be reachable on the current line. Reject crossing
    # traffic, turning out, and cars merely underneath an aerial.
    chasing = (eta <= .60 and closing > max(200., .66*speed) and toward > -80.
               and (facing > .3 or not car.grounded or closing > .94*speed))
    return Approach(car, eta, hit.point, gap, closing, carry, chasing or carry)


def _conflicts(approaches, leader):
    """One owner per overlapping challenge. Separate a receiver downfield."""
    near = [a for a in approaches if a.gap < 730.]
    collisions = [a for a in near if a.committed]
    collisions.sort(key=lambda a: (a.car.id != leader, not a.carry, a.eta, a.gap, a.car.id))
    extra = []
    for i, a in enumerate(collisions):
        if any((abs(a.eta-b.eta) <= .35 or a.carry or b.carry)
               and dist(a.point, b.point) <= 530. for b in collisions[:i]):
            extra.append(a.car.id)
    return len(near) > 1, tuple(extra)


class Rotation:
    """Single shared read per side at 15 Hz. Never look at the other team's controls."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.leader = self.cover = self.previous_velocity = None
        self.exits = {}

    def observe(self, f, danger, counts):
        if f.kickoff:
            self.clear()
            return {}, ()
        counts["rotationSamples"] += 1
        shot = incoming(f)
        danger = danger or bool(shot)
        hits = intercepts(f)
        us = f.me.team
        cars = [_approach(f, h) for h in hits.values() if h.car.team == us]
        if not cars:
            self.clear()
            return {}, ()
        # Keep a credible claim through small ETA fluctuations, but release
        # on a deflection, demolition, turn-out or a faster emergency save.
        changed = self.previous_velocity is not None and dist(f.velocity, self.previous_velocity) > 600.
        self.previous_velocity = f.velocity
        previous = self.leader

        def priority(a):
            continuing = a.car.id == previous and not changed and a.closing > 70
            if shot:
                cost, miss, _ = intercept(a.car, shot)
                # Keep a reachable keeper on the job. Hand off quickly
                # if momentum, a demolition or a deflection beats them.
                return cost-14.*(a.car.id == previous and not changed and miss < 160.), a.car.id
            cost = a.eta
            if not danger:
                cost += min(.36, max(0., -a.closing)/2700.)
                cost -= .13*a.committed + .14*continuing
            return not a.carry or danger, cost, a.eta, a.gap, a.car.id

        first = min(cars, key=priority)
        self.leader = first.car.id
        crowded, extra = _conflicts(cars, self.leader)
        counts["crowdedTicks"] += int(crowded)
        counts["doubleCommits"] += int(bool(extra))
        counts["extraChallengers"] += len(extra)

        d = f.me.direction
        remaining = [a for a in cars if a is not first]
        # The deeper car normally covers. Project its run and retain the
        # assignment on close calls so two cars don't keep trading lanes.
        def depth(a):
            x, y, _ = a.car.pos
            return (d*(y+.34*a.car.vel[1])+.19*abs(x)-370.*(a.car.id == self.cover),
                    a.car.id)
        if len(remaining) == 2:
            cover = min(remaining, key=depth)
            self.cover = cover.car.id
            remaining.sort(key=lambda a: a is cover)
        else:
            self.cover = None

        opponent = min((h.time for h in hits.values() if h.car.team != us), default=HORIZON)
        roles = {}
        for rank, a in enumerate([first]+remaining):
            car = a.car
            if not rank:
                self.exits.pop(car.id, None)
            elif (a.gap < 1550 and a.closing > 170 and
                  (a.committed or car.id == previous or a.eta < .85)):
                self.exits[car.id] = f.time+.32
            yielding = bool(rank and self.exits.get(car.id, -1.) > f.time)
            features = (rank == 0, rank == 1, rank == 2, yielding, first.carry,
                        first.committed, a.committed, first.car.id == previous and not changed,
                        min(1., first.eta/3.), max(-1., min(1., a.eta-first.eta)),
                        max(-1., min(1., opponent-first.eta)), first.closing/2300.,
                        a.closing/2300., (first.point[0]-car.pos[0])*d/8200.,
                        (first.point[1]-car.pos[1])*d/10400., len(cars)/3.)
            roles[car.id] = Assignment(rank, self.leader, first.point, yielding, danger,
                                            opponent-first.eta, features)
        return roles, extra
