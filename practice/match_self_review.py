"""Short-lived retries from each learner's own regulation games.

Only physical starts and their clock/score cross the worker boundary. Never
reuse an old action, value estimate or PPO trajectory in a new attempt.
"""
from collections import deque
from dataclasses import dataclass, replace
from math import dist, hypot

from match_outcomes import controlled, on_target
from match_rehearsal import Situation
from match_rollout import MOTOR_HZ

LIMIT = 32
LIFETIME = 64  # learner updates
MAX_TRIES = 3
KINDS = ("conceded", "ownGoal", "giveaway", "kickoff", "unfamiliar", "attack")
ATTACK_INTERVAL = 3
ATTACK_WINDOW = 3*MOTOR_HZ


@dataclass(frozen=True, slots=True)
class Scene:
    state: Situation
    scores: tuple
    remaining: float
    kickoff: bool

    @classmethod
    def capture(cls, sim, frame):
        state = Situation(frame.me.team, tuple((car.id, car.get_state()) for car in sim._cars),
                          sim._arena.ball.get_state(),
                          tuple(p.get_state() for p in sim._arena.get_boost_pads()))
        return cls(state, tuple(frame.scores), 300. if frame.remaining is None else frame.remaining,
                   frame.kickoff)

    @property
    def side(self):
        return self.state.side

    @property
    def cars(self):
        return self.state.cars

    def restore(self, sim):
        if len(self.cars) != len(sim._cars):
            raise ValueError("Mismatched self-review roster")
        if (type(self.remaining) not in (int, float) or not 0 <= self.remaining <= 300
                or len(self.scores) != 2 or any(type(n) is not int or n < 0 for n in self.scores)):
            raise ValueError("Invalid self-review clock or score")
        self.state.restore(sim)
        if self.kickoff:
            # Use the exact spawn arrangement, even on a different RNG seed.
            # Situation.restore has already cleared old contact records.
            sim._kickoff = True
            sim.opening_hits = {}
            sim._observe()

    def signature(self):
        # Group mirrored repeats and minor variations. Distinguish a new
        # attacking direction or speed from another visit to the same zone.
        d = 1-2*self.side
        if self.kickoff:
            return tuple(sorted(round(d*c.pos.x) for _, c in self.cars[self.side::2]))
        p, v = self.state.ball.pos, self.state.ball.vel
        return (round(d*p.x/1000), round(d*p.y/1000), round(p.z/500),
                round(d*v.x/900), round(d*v.y/900), round(v.z/900))


@dataclass(frozen=True, slots=True)
class Attempt:
    kind: str
    scene: Scene
    rival: str = "protected"
    tries: int = 0
    created: int = 0
    available: int = 0

    def key(self):
        return self.kind, len(self.scene.cars), self.rival, self.scene.signature()


@dataclass(slots=True)
class _Chance:
    """Keep the approach while waiting to find out whether an attack failed."""
    scene: Scene
    tick: int
    slot: int
    touched: bool
    missed: int | None = None
    rival_hold: int = 0


def _open_run(frames, side):
    """A near, closing approach in front of an undefended goal."""
    f = frames[side]
    x, y, z = f.ball
    d = f.me.direction
    if d*y < 2100 or abs(x) > 1600 or z > 240:
        return None
    for rival in frames[1-side::2]:
        car = rival.me
        if not car.demolished and d*(car.pos[1]-y) > -300 and abs(car.pos[0]) < 2300:
            return None
    for i in range(side, len(frames), 2):
        car = frames[i].me
        gap = dist(car.pos, f.ball)
        if car.demolished or not 0 < gap <= 430 or d*(y-car.pos[1]) <= 0:
            continue
        closing = sum((b-p)*v for b, p, v in zip(f.ball, car.pos, car.vel))/gap
        if closing > 450 and d*car.vel[1] > 400:
            return i
    return None


class Review:
    """One game's history, maintained across policy updates and drained in chunks."""
    def __init__(self, side, rival="protected"):
        self.side = side
        self.rival = rival
        self.history = deque(maxlen=32)
        self.pending = deque(maxlen=8)
        self.spawn = self.touch = None
        self.before = self.surprise = None
        self.giveaways = self.own_goals = self.losses = self.stalled = 0
        self.chance = None
        self.shots = 0

    def observe(self, sim, frames, tick, fresh):
        f = frames[self.side]
        self.before = f
        self.frames = frames
        if fresh:
            self.history.clear()
            self.touch = None
            self.chance = None
            self.spawn = Scene.capture(sim, f) if f.kickoff else None
        if not f.kickoff and tick % 3 == 0 and not any(a.me.demolished for a in frames):
            self.history.append((tick, Scene.capture(sim, f)))

    def _failed_attack(self, tick, after, giveaway, shot):
        """No clips from proximity alone. Require an observed loss or miss."""
        us, f, end = self.side, self.before, after[self.side]
        d = f.me.direction
        if shot or f.kickoff or any(end.scores):
            self.chance = None
            return False
        ours = [i for i in range(us, len(after), 2) if after[i].touched]
        rivals = after[1-us::2]
        theirs = any(a.touched for a in rivals)
        c = self.chance
        if c and tick-c.tick > ATTACK_WINDOW:
            self.chance = c = None
        if ours:
            # A teammate taking over or continuing a backboard play gets a
            # fresh opportunity. A contested pinch is not a clean possession.
            self.chance = c = None
        if (c is None and not theirs and not giveaway and len(ours) <= 1
                and d*f.ball[1] >= 1700 and abs(f.ball[0]) <= 3200
                and not on_target(f, us) and not on_target(f, 1-us)):
            slot = ours[0] if ours else _open_run(self.frames, us)
            if slot is not None and (not ours or controlled(after[slot])
                                     or dist(f.velocity, end.velocity) >= 180):
                # About one second before the hit or whiff. Keep the real
                # clock, boost pads and all cars, even across worker windows.
                scene = next((s for when, s in reversed(self.history)
                              if MOTOR_HZ <= tick-when <= 2*MOTOR_HZ), None)
                if scene is not None:
                    self.chance = c = _Chance(scene, tick, slot, bool(ours))
        if c is None:
            return False
        if not c.touched:
            if theirs:
                self.chance = None
                return False
            # The approaching car has actually driven past the ball.
            car = after[c.slot].me
            if not car.demolished and d*(car.pos[1]-end.ball[1]) > 200:
                if c.missed is None:
                    c.missed = tick
        elif theirs or c.rival_hold:
            c.rival_hold = c.rival_hold+1 if any(map(controlled, rivals)) else 0
        elif (d*f.velocity[1] > 650 and d*end.velocity[1] < 0 and d*f.ball[1] > 4750
              and (abs(f.ball[0]) > 900 or f.ball[2] > 645)):
            # A real wide/high rebound, not a predicted miss. Give the
            # team time to take its follow-up before declaring failure.
            c.missed = tick
        missed = c.missed is not None and tick-c.missed >= MOTOR_HZ//2
        if not (giveaway or c.rival_hold >= 3 or missed):
            return False
        self.chance = None
        if on_target(end, us) or any(map(controlled, after[us::2])):
            return False
        self.pending.append(Attempt("attack", c.scene, self.rival))
        return True

    def step(self, tick, after, counts, kickoffs):
        us = self.side
        if any(f.touched for f in after[us::2]):
            self.touch = tick
        lost = kickoffs.get("losses", 0) > self.losses
        stalled = kickoffs.get("stalled", 0) > self.stalled
        giveaway = counts.get("giveaways", 0) > self.giveaways
        own_goal = counts.get("ownGoalTouches", 0) > self.own_goals
        shot = counts.get("shots", 0) > self.shots
        self.shots = counts.get("shots", 0)
        self.losses = kickoffs.get("losses", 0)
        self.stalled = kickoffs.get("stalled", 0)
        self.giveaways = counts.get("giveaways", 0)
        self.own_goals = counts.get("ownGoalTouches", 0)
        if stalled:
            counts["stalledKickoffs"] = counts.get("stalledKickoffs", 0)+1
        if (lost or stalled) and self.spawn is not None:
            self.pending.append(Attempt("kickoff", self.spawn, self.rival))
            self.spawn = None
            self.chance = None
            self.history.clear()
            return
        if self._failed_attack(tick, after, giveaway, shot):
            self.history.clear()
            return
        # 'after' reports only this play's change, not the running scoreboard.
        conceded = after[us].scores[1-us]
        if not (conceded or giveaway):
            # Flag a hard change of direction near our team, even if it
            # didn't lead to a goal. Propose at most one such play per
            # window; the parent checks familiarity across both fields.
            f = self.before
            if (self.surprise is None and f and not f.kickoff and not any(after[us].scores)
                    and any(a.touched for a in after[1-us::2])
                    and not any(a.touched for a in after[us::2])
                    and dist(f.velocity, after[us].velocity) >= 1550
                    and (1-2*us)*after[us].velocity[1] < -850
                    and any(not a.me.demolished and dist(a.me.pos, f.ball) <= 1300 for a in after[us::2])):
                choices = [scene for when, scene in self.history if MOTOR_HZ <= tick-when <= 2*MOTOR_HZ]
                if choices:
                    self.surprise = Attempt("unfamiliar", choices[0], self.rival)
            return
        kind = "ownGoal" if own_goal else "conceded" if conceded else "giveaway"
        # A turnover can be confirmed seconds after release. Rewind before
        # Norm's own contact rather than before the opponent controlled it.
        release = self.touch if giveaway or own_goal else tick
        if release is None:
            return
        choices = [(when, scene) for when, scene in self.history
                   if MOTOR_HZ <= release-when <= 3*MOTOR_HZ]
        if choices:
            _, scene = min(choices, key=lambda item: abs(release-item[0]-2*MOTOR_HZ))
            self.pending.append(Attempt(kind, scene, self.rival))
            self.history.clear()  # don't queue several copies of the same breakdown

    def finish(self):
        batch = list(self.pending)
        if self.surprise is not None and len(batch) < self.pending.maxlen:
            batch.append(self.surprise)
        self.surprise = None
        self.pending.clear()
        return batch


def _improved(kind, game):
    c = game["counts"]
    if c.get("goalsAgainst") or c.get("ownGoalTouches") or c.get("giveaways"):
        return False
    if kind == "kickoff":
        k = game.get("kickoffs", {})
        return bool(k.get("games") == 1 and k.get("wins") and c.get("touches"))
    if kind == "attack":
        # A clean on-target strike from this approach is the minimum.
        # A later unrelated goal or an opponent own-goal is insufficient.
        return bool(c.get("openTouches") and c.get("shots") and any(
            label == "shot" and 0 <= tick <= ATTACK_WINDOW
            for tick, _, label in game.get("events", ())))
    # Simply waiting out a retry or watching a rival miss cannot retire it.
    return bool(c.get("saves") or c.get("pressureWins") or c.get("retained")
                or c.get("completedPasses") or c.get("shots")
                or (c.get("goalsFor") and c.get("openTouches")))


def verified_alternative(kind, game):
    """Stricter than a successful retry. Only teach an actual, timely play."""
    if not _improved(kind, game) or not any(game.get("examples", ())):
        return False
    if kind == "kickoff":
        # A later touch after an uncontested opponent kickoff cannot teach
        # the original approach, even if the opponent gave away possession.
        return not game["kickoffs"].get("unanswered")
    return bool(game["counts"].get("openTouches"))


class Bank:
    """Bounded parent-side queue. A successful recovery retires the position."""
    def __init__(self):
        self.entries = {}
        self.recent = {}
        self.last = None
        self.turn = 0

    def __len__(self):
        return len(self.entries)

    def _expire(self, generation):
        for key, item in list(self.entries.items()):
            if generation-item.created >= LIFETIME:
                del self.entries[key]

    def add(self, reviews, generation, report=None):
        self._expire(generation)
        added = 0
        for item in reviews:
            key = item.key()
            if item.kind == "unfamiliar":
                # Compare coarse, team-relative situations across opponents.
                # The same deflection is not novel just because the car ID changed.
                scene = item.scene
                p, v = scene.state.ball.pos, scene.state.ball.vel
                d = 1-2*scene.side
                context = (len(scene.cars), round(abs(p.x)/1800), round(d*p.y/2200),
                           round(p.z/800), round(d*v.y/1500), round(hypot(v.x, v.y)/1500))
                seen = self.recent.pop(context, None)
                self.recent[context] = generation
                if len(self.recent) > 256:
                    del self.recent[next(iter(self.recent))]
                if seen is not None and generation-seen < LIFETIME:
                    continue
            if key not in self.entries:
                self.entries[key] = replace(item, created=generation, available=generation)
                added += 1
                if item.kind == "attack" and report is not None:
                    report["attacksFound"] += 1
                if len(self.entries) > LIMIT:
                    del self.entries[next(iter(self.entries))]
        return added

    def take(self, generation):
        self._expire(generation)
        # Rotate modes and problems where possible. Dict order retains FIFO
        # within a group and puts failed attempts behind newer experiences.
        # One in three existing retries prioritizes offense. If one kind is
        # unavailable, use the other without increasing the rehearsal budget.
        attack = self.turn % ATTACK_INTERVAL == 0
        ready = (key for key, item in self.entries.items() if generation >= item.available)
        selected = min(ready, key=lambda k: ((k[0] == "attack") != attack, k[:2] == self.last), default=None)
        if selected is not None:
            self.turn += 1
            self.last = selected[:2]
            return self.entries.pop(selected)

    def resolve(self, attempt, game, generation):
        if _improved(attempt.kind, game):
            return True
        tries = attempt.tries+1
        if tries < MAX_TRIES and generation-attempt.created < LIFETIME and len(self.entries) < LIMIT:
            self.entries.setdefault(attempt.key(), replace(attempt, tries=tries,
                                                           available=generation+tries))
        return False
