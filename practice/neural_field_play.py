"""Reward an efficient approach only when it creates a useful play at 15 Hz."""
from collections import deque
from math import cos, dist, sin

from neural_coordination import owns_ball


METRICS = ("approaches", "controlled", "advanced", "shots", "goals", "recoveries")


def report(counts):
    return [dict(size=n, **{k: counts.get(f"field_{n}_{k}", 0) for k in METRICS})
            for n in (1, 2, 3)]


def _covered(frames, i):
    """Avoid paying two challengers or a last car abandoning the net."""
    if len(frames) == 1:
        return True
    x, y, _ = frames[i].ball
    safe = False
    for j, f in enumerate(frames):
        car = f.me
        if j == i or car.demolished:
            continue
        if dist(car.pos, f.ball) < 420:
            return False
        depth = (y - car.pos[1] - .35 * car.vel[1]) * car.direction
        if depth > 400 and car.grounded and abs(car.pos[0] - .35*x) < 2100:
            safe = True
    return safe


def _approach(history, i, frame):
    """Measure motion to the actual point of contact, never ball motion toward a car."""
    if len(history) < 5:
        return None
    last = frame.me
    road = active = 0
    recovery = airborne = False
    start = history[0][0][i].me
    prev = start
    for before, commands in history:
        car, cmd = before[i].me, commands[i]
        if car.demolished:
            return None
        road += dist(prev.pos, car.pos)
        prev = car
        burn = cmd.boost and car.boost > 0
        if car.grounded:
            active += int(bool(cmd.throttle or cmd.jump or burn or cmd.steer))
            if airborne and car.pos[2] < 50 and abs(car.roll) < .45:
                # Driving out in the direction of the wheels, not skidding sideways.
                recovery |= cos(car.yaw)*car.vel[0] + sin(car.yaw)*car.vel[1] > 800
        else:
            adjusted = bool(cmd.pitch or cmd.yaw or cmd.roll or burn)
            active += int(adjusted)
            airborne |= adjusted and car.pos[2] > 100
    road += dist(prev.pos, last.pos)
    dt = len(history) / 15
    coast = tuple(x + dt*v for x, v in zip(start.pos, start.vel))
    progress = dist(start.pos, frame.ball) - dist(last.pos, frame.ball)
    # A straight passive path or a run in circles gets no credit. Use
    # pre-contact velocity so the collision itself cannot earn acceleration.
    if (active < 3 or progress < max(350, .66*road) or dist(coast, frame.ball) < 245
            or dist(start.vel, prev.vel) < 110):
        return None
    return progress / dt >= 1150, recovery


class Sequence:
    """Track the approach through a carry, intentional pass or first-time shot.

    This sees only the training side. Every payout goes on the confirming
    transition so discounted returns credit earlier decisions naturally.
    """
    def __init__(self, size):
        self.prefix = f"field_{size}_"
        self.history = deque(maxlen=21)
        self.budget = .24
        self.owner = None

    def _pay(self, rewards, amount):
        amount = min(self.budget, amount)
        self.budget -= amount
        rewards[self.runner] += amount * .5
        rewards[self.owner] += amount * .5

    def step(self, tick, before, after, commands, roles, rival, goal, attack, shot, rewards, stats, threat):
        key = self.prefix
        f = after[0]
        hits = [i for i, frame in enumerate(after) if frame.touched]
        if (before[0].kickoff or f.kickoff or rival or len(hits) > 1 or goal < 0
                or threat(f, -f.me.direction) > .08):
            self.history.clear()
            self.owner = None
            return
        self.history.append((before, commands))
        if self.owner is not None and (tick - self.start > 60 or tick - self.last > 18 and not self.shot
                                       or after[self.owner].me.demolished or after[self.runner].me.demolished):
            self.owner = None
        passed = False
        if hits:
            i = hits[0]
            if self.owner is not None and self.owner != i:
                # Attack verifies the initial release and intended receiver.
                passed = (self.owner == self.runner and attack.owner == i
                          and attack.helper == (self.runner, self.touch))
                if passed:
                    self.owner = i
                else:
                    self.owner = None
            if self.owner is None:
                earned = None
                if (roles[i] == "first" and not after[i].me.demolished and _covered(before, i)
                        and _covered(after, i) and threat(before[i], f.me.direction) <= .08
                        and dist(before[i].velocity, f.velocity) > 105):
                    earned = _approach(self.history, i, after[i])
                if earned is not None:
                    self.runner = self.owner = i
                    self.start = tick
                    self.origin = f.ball
                    self.quick, self.recovered = earned
                    self.streak = 0
                    self.controlled = self.advanced = self.shot = self.useful = False
                    stats[key + "approaches"] += 1
            self.touch = self.last = tick
            self.history.clear()
        if self.owner is None:
            return
        i = self.owner
        frame = after[i]
        if not _covered(after, i):
            self.owner = None
            return
        # Conversion independently checks the active controls, fresh impact,
        # scoring trajectory and a no-touch alternative in RocketSim.
        if shot and shot[0] == i:
            if not self.shot and shot[1] == tick and hits:
                self.shot = True
                stats[key + "shots"] += 1
                self._pay(rewards, .085)
            if goal > 0 and self.shot:
                stats[key + "goals"] += 1
                self._pay(rewards, .08)
        elif self.shot:
            self.owner = None
            return
        elif not goal:
            self.streak = self.streak + 1 if owns_ball(frame) else 0
            if self.streak >= 5 or passed:
                self.last = tick
                if not self.controlled:
                    self.controlled = True
                    stats[key + "controlled"] += 1
                net = (0, 5120*frame.me.direction)
                if not self.advanced and dist(self.origin[:2], net) - dist(frame.ball[:2], net) > 420:
                    self.advanced = True
                    stats[key + "advanced"] += 1
                    self._pay(rewards, .055)
        if not self.useful and (self.advanced or self.shot):
            self.useful = True
            if self.recovered:
                stats[key + "recoveries"] += 1
            self._pay(rewards, .018 * self.quick + .022 * self.recovered)
        if goal:
            self.owner = None
