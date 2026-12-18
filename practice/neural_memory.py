"""Causal, per-seat play history and anonymous, match-local car tendencies."""
from bisect import bisect_left
from math import dist, hypot

from arena import Frame


# Oldest first. Each step is a time-weighted summary, never a future label.
_AGES = (15., 10., 6., 3., 1.5, .5)
BINS, EVENTS, TRAITS = len(_AGES), 12, 8
SIZE = BINS * EVENTS + 5 * TRAITS
_NO_CAR = (0.,) * TRAITS
_NO_EVENT = (0.,) * EVENTS
_ZERO = (0.,) * (EVENTS - 1)


class _Player:
    """Time averages survive goals. Motion and unfinished challenges do not."""
    __slots__ = ("age", "pursuit", "retreat", "behind", "spend", "air", "presses",
                 "backs", "until", "run", "recent", "boost")

    def __init__(self):
        self.age = self.pursuit = self.retreat = self.behind = self.spend = self.air = 0.
        self.presses = self.backs = 0
        self.break_play()

    def break_play(self):
        self.until = self.recent = 0.
        self.run = None
        self.boost = None

    def update(self, car, now, dt, gap, approach, depth):
        # Use this car's motion, not a ball flying at a stationary defender.
        # Turning away before reaching the ball is evidence of a withdrawal,
        # not proof that a player deliberately faked a challenge.
        if self.boost is not None:
            self.age += dt
            self.recent += dt / (2. + dt) * (approach / 2300 - self.recent)
            self.pursuit += dt * (approach > 450)
            self.retreat += dt * (approach < -450)
            self.behind += dt * (depth > 300)
            self.air += dt * (not car.grounded)
            self.spend += max(0., min(dt, (self.boost - car.boost) / 33.3))
            if gap < 240 or gap > 1800:
                self.until = 0.
            elif approach > 600 and gap < 1400:
                if self.until <= now:
                    self.presses += 1
                    self.run = car.vel
                self.until = now + .7
            elif self.run is not None and self.until > now and approach < -450:
                # A ball passing the car also reverses the approach sign.
                # Require a turn back against the original run as well.
                vx, vy, vz = self.run
                if vx * car.vel[0] + vy * car.vel[1] + vz * car.vel[2] < 0:
                    self.backs += 1
                self.until = 0.
        self.boost = car.boost
        if not self.age:
            return _NO_CAR
        scale = 1. / self.age
        return (self.age / (self.age + 2), self.recent, self.pursuit * scale,
                self.retreat * scale, self.backs / (self.presses + 2),
                self.behind * scale, self.spend * scale, self.air * scale)


class Memory:
    """Observe at decision frequency. Never persist individual profiles to disk."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.players = {}
        self.clear_play()

    def clear_play(self):
        for player in self.players.values():
            player.break_play()
        self.timeline = []
        self.owner = None
        self.exchange = self.until = 0.

    def _sequence(self, now, dt, event):
        # Prefix integrals avoid rescanning 225 observations for every decision.
        # Snap bin edges to observed times, with no invented pre-clip history.
        rows = self.timeline
        total = tuple(a + dt * b for a, b in zip(rows[-1][1], event)) if rows else _ZERO
        rows.append((now, total))
        cuts = [bisect_left(rows, (now - age - 1e-6,)) for age in _AGES]
        start, left = rows[cuts[0]]
        result = []
        for cut in (*cuts[1:], -1):
            end, right = rows[cut]
            if end > start:
                scale = 1. / (end - start)
                result.append(1.)
                result.extend((b - a) * scale for a, b in zip(left, right))
            else:
                result.extend(_NO_EVENT)
            start, left = end, right
        if cuts[0] >= 64 or len(rows) > 2048:
            del rows[:max(cuts[0], len(rows) - 2048)]
        return result

    def observe(self, frame: Frame):
        now, me = frame.time, frame.me
        dt = now - self.timeline[-1][0] if self.timeline else 0.
        if self.timeline and dt <= 0:
            self.clear()
            dt = 0.
        elif dt > .2:
            self.clear_play()
            dt = 0.
        x, y, z = frame.ball
        d = me.direction
        mates, rivals = [], []
        current = {}
        support = threat = 0.
        own = frame.touched or (dist(me.pos, frame.ball) < 225 and dist(me.vel, frame.velocity) < 800)
        carrier = me.id if own else None
        contested = False
        for car in frame.others:
            ally = car.team == me.team
            key = (car.team, car.id)
            player = current[key] = self.players.get(key) or _Player()
            dx, dy, dz = x - car.pos[0], y - car.pos[1], z - car.pos[2]
            if car.demolished:
                player.break_play()
                traits = _NO_CAR
            else:
                gap = max(1., hypot(dx, dy, dz))
                vx, vy, vz = car.vel
                approach = (vx * dx + vy * dy + vz * dz) / gap
                traits = player.update(car, now, dt, gap, approach, dy * car.direction)
                pressure = min(1., (1. + approach / 2300) * 650 / (650 + gap))
                if ally:
                    support = max(support, pressure)
                    if gap < 225 and dist(car.vel, frame.velocity) < 800:
                        contested |= carrier is not None
                        carrier = car.id
                else:
                    threat = max(threat, pressure)
                    contested |= gap < 225
            distance = sum((a - b) ** 2 for a, b in zip(car.pos, me.pos))
            (mates if ally else rivals).append((distance, traits))
        self.players = current

        # A plausible transfer between controlled touches. Break the chain
        # on a contested ball. Positive for sending, negative for receiving.
        if contested:
            self.owner = None
            self.exchange = 0.
        elif carrier is not None:
            if self.owner and self.owner[0] != carrier and now - self.owner[1] <= 2.:
                if me.id in (self.owner[0], carrier):
                    self.exchange = -1. if carrier == me.id else 1.
                    self.until = now + .33
            self.owner = carrier, now
        # Team-relative ball position, ball and own travel, control,
        # strongest teammate and opponent approaches, and transfer evidence.
        event = (d * x / 4200, d * y / 5300, z / 2100,
                 d * frame.velocity[0] / 6000, d * frame.velocity[1] / 6000,
                 d * me.vel[0] / 2300, d * me.vel[1] / 2300, float(own),
                 support, threat, self.exchange if now < self.until else 0.)
        row = self._sequence(now, dt, event)
        # Match the actor's current distance order, including masked demos.
        for cars, count in ((mates, 2), (rivals, 3)):
            cars.sort(key=lambda pair: pair[0])
            for _, traits in cars[:count]:
                row.extend(traits)
            row.extend(_NO_CAR * max(0, count - len(cars)))
        return row
