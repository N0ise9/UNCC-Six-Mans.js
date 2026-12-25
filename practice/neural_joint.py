"""Coordinated passing practice. All controls come from the learning team."""
from math import cos, dist, hypot, sin

from neural_coordination import clear_lane, owns_ball
from neural_pressure import plan


FOLLOW_TICKS = 45  # Three seconds of active play at 15 Hz.
_NEXT = ("continued", "cushioned", "carried", "shot", "onward", "converted")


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
        score = (.05 * stats.get(key + "_released", 0) + .15 * stats.get(key + "_completed", 0)
                 + .55 * stats.get(key + "_retained", 0) + .25 * stats.get(key + "_built", 0))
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
        for name in _NEXT:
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


def _shooting(frame):
    x, y, z = frame.ball
    vx, vy, vz = frame.velocity
    d = frame.me.direction
    if d * vy < 800:
        return False
    t = (5120 - d * y) / (d * vy)
    return 0 <= t <= 2.3 and abs(x + vx * t) < 780 and z + t * (vz - 325 * t) < 540


def _active(command, before):
    # Grade usable commands. Empty boost and a held jump with no dodge
    # left cannot make a coasting receiver's run an active one.
    car = before.me
    return not car.demolished and (abs(command.throttle) > .2
                                   or (car.grounded and abs(command.steer) > .2)
                                   or (command.jump and (car.grounded or bool(before.flip_available)))
                                   or (command.boost and car.boost > 0))


class Pass:
    """Separate receiving the pass, the original 0.8s check and the next play."""
    def __init__(self, drill):
        self.drill = drill
        self.receiver = None
        self.released = self.intercepted = False
        self.followed = self.retained = False
        self.ticks = self.control = self.active_control = 0
        self.outlets = {}
        self.paid = False
        self.actions = [0] * drill.size
        self.inactive = [4] * drill.size
        self.continued = self.cushioned = self.carried = False
        self.shot = self.onward = self.converted = False
        self.shooter = self.delivery = None
        self.broken = False
        self.failure = ""
        self.control_y = None

    def guidance(self, frames):
        """Sparse labels from the observed arrival. Never supply the actual action."""
        if not self.released or self.broken or self.shooter is not None:
            return
        i = self.drill.outlet // 2 if self.receiver is None else self.receiver
        frame = frames[i]
        car = frame.me
        if car.demolished or not car.grounded or frame.ball[2] > 225:
            return
        if self.receiver is not None:
            if owns_ball(frame):
                escape = plan(frame)
                if escape and escape.safe and escape.gain >= .1:
                    yield i, dict(steer=escape.steer, throttle=escape.throttle, boost=escape.boost)
            return
        if i not in self.outlets:
            return
        # Start matching a pass from behind when it is about to arrive.
        # A player checking back toward the ball should slow down instead.
        dx, dy = car.pos[0] - frame.ball[0], car.pos[1] - frame.ball[1]
        vx, vy = frame.velocity[0] - car.vel[0], frame.velocity[1] - car.vel[1]
        eta = (dx * vx + dy * vy) / max(1., vx * vx + vy * vy)
        if not .06 < eta < .33 or hypot(dx - eta * vx, dy - eta * vy) > 180:
            return
        c, s = cos(car.yaw), sin(car.yaw)
        speed = c * car.vel[0] + s * car.vel[1]
        closing = c * vx + s * vy
        if closing > .85 * hypot(vx, vy) and closing > 400:
            yield i, dict(throttle=1., boost=False)
        elif closing < -.85 * hypot(vx, vy) and speed > 400:
            yield i, dict(throttle=-1., boost=False)

    def _contact(self, i, before, frames, rewards):
        """Require a new direction or speed from the touch, never inherit a shot."""
        frame, old = frames[i], before[i]
        self.delivery = self.shooter = None
        if frame.me.demolished or dist(frame.velocity[:2], old.velocity[:2]) < 220:
            return
        if _shooting(frame) and (not _shooting(old) or
                                 (frame.velocity[1] - old.velocity[1]) * frame.me.direction > 240):
            self.shooter = i
            if not self.shot:
                rewards[i] += .26
                self.shot = True
        elif i == self.receiver and hypot(*frame.velocity[:2]) >= 700:
            self.delivery = self.ticks, frame.ball, frame.velocity, [f.me for f in frames]
            self.runs = self.actions.copy()

    def _relay(self, i, before, frames, rewards):
        if self.delivery is None:
            return
        start, origin, velocity, players = self.delivery
        age = self.ticks - start
        frame, car = frames[i], before[i].me
        dx, dy = frame.ball[0] - origin[0], frame.ball[1] - origin[1]
        toward = dx * velocity[0] + dy * velocity[1]
        if (not 3 <= age <= 30 or hypot(dx, dy) < 600 or dy * car.direction < 120
                or toward < .75 * hypot(dx, dy) * hypot(*velocity[:2])
                or self.actions[i] - self.runs[i] < 2 or self.inactive[i] > 3
                or car.demolished or frame.me.demolished
                or dist(car.pos, players[i].pos) < 75 or dist(car.vel, players[i].vel) < 100):
            return
        self._contact(i, before, frames, rewards)
        if self.shooter == i or (owns_ball(frame) and frame.velocity[1] * car.direction > 0):
            self.onward = True
            rewards[self.receiver] += .3
            rewards[i] += .2

    def _follow(self, before, frames, commands, blocked, rewards, done):
        self.ticks += 1
        i = self.receiver
        frame = frames[i]
        hits = [j for j, f in enumerate(frames) if f.touched]
        goal = any(frame.scores)
        if blocked or len(hits) > 1:
            self.failure = ("An opponent broke up the play after reception." if blocked else
                            "Multiple teammates touched the ball together after reception.")
            if blocked and not hits and not goal:
                self.followed = True
                if not self.broken and self.shooter is None:
                    rewards[i] -= .1
            return True
        active = (self.actions[i] >= 2 and self.inactive[i] <= 3
                  and dist(frame.me.pos, self.start.pos) > 60
                  and dist(before[i].me.vel, self.start.vel) > 65)
        if hits:
            # The next contact owns the ball. No goal credit after a
            # different player deflects it or a scramble breaks the chain.
            self.shooter = None
            if not self.broken and hits[0] != i:
                self._relay(hits[0], before, frames, rewards)
                self.broken = True
                if not self.onward:
                    self.failure = "Another teammate took the ball without completing a controlled relay."
            elif not self.broken and active:
                self._contact(i, before, frames, rewards)
            else:
                self.delivery = None
        if goal:
            if self.shooter is not None and frame.scores[frame.me.team]:
                self.converted = True
                rewards[self.shooter] += .48
                rewards[self.drill.slot // 2] += .12
            return True
        if not self.broken and owns_ball(frame):
            # A loose ball can travel a long way before the receiver catches
            # up. Count only distance covered in this continuous possession.
            if not self.control:
                self.control_y = self.origin[1] if self.ticks == 1 else frame.ball[1]
            self.control += 1
            self.active_control += int(_active(commands[i], before[i]))
        else:
            self.control = self.active_control = 0
        d = frame.me.direction
        progress = (frame.ball[1] - self.origin[1]) * d
        advancing = progress > 0 and frame.velocity[1] * d > 0
        controlled = self.control >= 3 and self.active_control >= 2 and active
        if self.ticks == 12:
            self.followed = True
            # The curriculum uses this same flag. A passive rebound or
            # another player's touch cannot advance the possession level.
            self.retained = controlled and advancing
            if self.retained:
                # Complete the reward only after consecutive controlled play.
                rewards[i] += .45
                rewards[self.drill.slot // 2] += .36
            elif controlled:
                self.failure = "At 0.8 s the ball had not advanced or was moving back toward the defending goal."
            elif not self.failure:
                self.failure = ("The receiver lost close control before the 0.8 s check." if self.control < 3 else
                                "The receiver needed active driving during the controlled run.")
        if controlled:
            if not self.cushioned and self.ticks <= 8 and progress > -50:
                self.cushioned = True
                rewards[i] += .14
            if (not self.carried and self.control >= 8 and advancing and progress > 350
                    and (frame.ball[1] - self.control_y) * d > 350):
                self.carried = True
                rewards[i] += .25
        return done or self.ticks >= FOLLOW_TICKS or (self.broken and self.followed and self.shooter is None)

    def step(self, sim, before, frames, commands, done):
        drill = self.drill
        sender = drill.slot // 2
        rewards = [0.] * drill.size
        blocked = any(sim.frame(i).touched for i in range(1 - drill.slot % 2, 2 * drill.size, 2))
        if self.released:
            for i, command in enumerate(commands):
                if _active(command, before[i]):
                    self.actions[i] += 1
                    self.inactive[i] = 0
                else:
                    self.inactive[i] += 1
        if self.receiver is not None:
            return rewards, self._follow(before, frames, commands, blocked, rewards, done)
        if not self.released and drill.first is not None:
            # A rollout starting in the middle of somebody else's pass has
            # no evidence for who released it or who ran into the lane.
            drill.success, drill.failed = False, True
            return rewards, True
        # A parked receiver in a straight passing lane used to earn full
        # credit. Require a controlled run, turn or brake during the pass.
        for i, (origin, _) in self.outlets.items():
            car = frames[i].me
            # Recheck through reception. A short launch pulse followed by
            # a parked car used to leave its ID eligible indefinitely.
            if (not car.demolished and self.actions[i] >= 2 and self.inactive[i] <= 3
                    and dist(car.pos, origin.pos) > 55
                    and dist(before[i].me.vel, origin.vel) > 120):
                drill.responded.add(car.id)
            else:
                drill.responded.discard(car.id)
        rewards[sender], received = drill.step(sim, before[sender], frames[sender], commands[sender], done)
        if drill.failed:
            # Ambiguous simultaneous contacts do not prove an interception.
            self.intercepted = self.released and blocked and not any(frame.touched for frame in frames)
            self.failure = drill.pass_failure
            if self.intercepted:
                self.failure = "An opponent intercepted the pass before reception."
            elif self.released and not self.failure:
                target = frames[drill.outlet // 2]
                if target.touched:
                    self.failure = ("The receiver knocked the ball back faster than 250 uu/s."
                                    if target.velocity[1] * target.me.direction < -250 else
                                    "The receiver did not sustain an active run into the pass.")
                else:
                    self.failure = "The passing window closed before the intended teammate made contact."
            return rewards, True
        if received:
            hits = [i for i, f in enumerate(frames) if f.touched]
            if not self.released or blocked or len(hits) != 1 or hits[0] not in self.outlets:
                drill.success, drill.failed = False, True
                return [0.] * drill.size, True
            # Reserve most of the return for what the two players do next.
            # A single redirected touch is a milestone, not a useful pass.
            rewards[sender] = .10
            rewards[hits[0]] += .10
            if any(frames[sender].scores):
                # The ball may have crossed before the reported contact.
                # Do not infer a shot, assist or subsequent possession.
                return rewards, True
            self.receiver = hits[0]
            self.continued = True
            self.start, self.origin = frames[self.receiver].me, frames[self.receiver].ball
            self.actions[self.receiver] = 0
            if self.inactive[self.receiver] <= 3:
                self._contact(self.receiver, before, frames, rewards)
            return rewards, done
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
        for name in _NEXT:
            stats[key + "_" + name] += int(getattr(self, name))
        stats[key + "_built"] += int(self.carried or self.onward or self.converted)
