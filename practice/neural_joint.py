"""Coordinated passing practice. All controls come from the learning team."""
from math import dist, hypot

from neural_coordination import clear_lane, owns_ball


def levels(counts):
    return {f"joint_{n}": counts.get(f"level_joint_{n}", 0) / 10000 for n in (2, 3)}


def difficulty(size, current, rng):
    level = current.get(f"joint_{size}", 0.)
    # Include both easier rehearsals and challenging probes at every level.
    if rng.random() < .15:
        return rng.random()
    return max(0., min(1., level + rng.uniform(-.1, .1)))


def adapt(counts, stats):
    """Independent recent results by mode. A release alone can't unlock hard starts."""
    for size in (2, 3):
        key = f"joint_{size}"
        attempts = stats.get(key + "_tracked", 0)
        if not attempts:
            continue
        score = (.1 * stats.get(key + "_released", 0) + .7 * stats.get(key + "_completed", 0)
                 + .2 * stats.get(key + "_retained", 0))
        old = counts.get("level_" + key, 0)
        counts["level_" + key] = min(10000, round(old + (1 - .975 ** attempts) * (16000 * score / attempts - old)))


def report(counts):
    rows = []
    current = levels(counts)
    for size in (2, 3):
        key = f"joint_{size}"
        # Previous checkpoints record only attempts and receptions. Don't
        # fold them into the denominators for the new breakdown.
        row = dict(size=size, level=current[key], attempts=counts.get(key, 0), received=counts.get(key + "_won", 0))
        for name in ("tracked", "released", "intercepted", "completed", "followed", "retained", "pressured", "lowBoost"):
            row[name] = counts.get(key + "_" + name, 0)
        rows.append(row)
    return rows


def _open(frame):
    """Estimate where player and ball paths converge, excluding blocked lanes."""
    car = frame.me
    if car.demolished or not car.grounded or dist(car.pos, frame.ball) < 620:
        return False
    rx, ry = car.pos[0] - frame.ball[0], car.pos[1] - frame.ball[1]
    vx, vy = frame.velocity[0] - car.vel[0], frame.velocity[1] - car.vel[1]
    t = (rx * vx + ry * vy) / max(1., vx * vx + vy * vy)
    if not .20 < t < 1.25 or hypot(rx - t * vx, ry - t * vy) > 320:
        return False
    x, y, z = (p + t * v for p, v in zip(frame.ball, frame.velocity))
    return abs(x) < 4000 and abs(y) < 5000 and z - 325 * t * t < 300 and clear_lane(frame, (x, y), t)


class Pass:
    """Observe a legal launch, the next touch and up to 0.8 s of possession."""
    def __init__(self, drill):
        self.drill = drill
        self.receiver = None
        self.released = self.intercepted = False
        self.followed = self.retained = False
        self.ticks = self.control = 0
        self.outlets = {}
        self.paid = False
        self.actions = [0] * drill.size

    def _follow(self, frames, blocked, rewards, done):
        self.ticks += 1
        if any(frames[0].scores):
            # Goals already pay the entire team. A goal alone proves no carry.
            return True
        if blocked:
            if any(frame.touched for frame in frames):
                return True  # A simultaneous challenge has no clear winner.
            self.followed = True
            rewards[self.receiver] -= .1
            return True
        self.control = self.control + 1 if owns_ball(frames[self.receiver]) else 0
        if self.ticks < 12:
            return done
        self.followed = True
        self.retained = self.control >= 3
        if self.retained:
            rewards[self.receiver] += .18
            rewards[self.drill.slot // 2] += .08
        return True

    def step(self, sim, before, frames, commands, done):
        drill = self.drill
        sender = drill.slot // 2
        rewards = [0.] * drill.size
        blocked = any(sim.frame(i).touched for i in range(1 - drill.slot % 2, 2 * drill.size, 2))
        if self.receiver is not None:
            return rewards, self._follow(frames, blocked, rewards, done)
        # A parked receiver in a straight passing lane used to earn full
        # credit. Require a controlled run, turn or brake during the pass.
        for i, (origin, _) in self.outlets.items():
            car = frames[i].me
            if car.demolished:
                drill.responded.discard(car.id)
                continue
            command = commands[i]
            if (abs(command.throttle) > .2 or abs(command.steer) > .2 or command.jump or command.boost):
                self.actions[i] += 1
            if (self.actions[i] >= 2 and dist(car.pos, origin.pos) > 55
                    and dist(before[i].me.vel, origin.vel) > 120):
                drill.responded.add(car.id)
        rewards[sender], received = drill.step(sim, before[sender], frames[sender], commands[sender], done)
        if drill.failed:
            # Ambiguous simultaneous contacts do not prove an interception.
            self.intercepted = self.released and blocked and not any(frame.touched for frame in frames)
            return rewards, True
        if received:
            self.receiver = next(i for i, f in enumerate(frames) if i != sender and f.touched)
            rewards[self.receiver] += .85
            # Only follow a pass when we observed its release.
            follow = self.released
            self.released = True
            return rewards, done or not follow
        if not self.released and drill.first is not None:
            self.released = True
            self.outlets = {i: (f.me, _open(f)) for i, f in enumerate(frames) if f.me.id in drill.receivers}
        if not self.paid:
            # No reward for spawning in the lane. Pay once when a teammate
            # actually starts moving to receive a clean release.
            for i, (_, available) in self.outlets.items():
                if available and frames[i].me.id in drill.responded:
                    rewards[i] += .07
                    self.paid = True
                    break
        return rewards, done

    def record(self, stats):
        key = f"joint_{self.drill.size}"
        stats[key] += 1
        stats[key + "_won"] += int(self.drill.success)
        stats[key + "_tracked"] += 1
        stats[key + "_released"] += int(self.released)
        stats[key + "_intercepted"] += int(self.intercepted)
        stats[key + "_completed"] += int(self.drill.success)
        stats[key + "_followed"] += int(self.followed)
        stats[key + "_retained"] += int(self.retained)
        stats[key + "_pressured"] += int(self.drill.pressured)
        stats[key + "_lowBoost"] += int(self.drill.low_boost)
