"""Follow a team's play through actual RocketSim contacts, at 15 decisions/s."""
from collections import deque
from math import dist, hypot

from controller import _ground
from neural_coordination import clear_lane, owns_ball


STAGES = ("controlled", "advanced", "assisted", "shots", "goals")


def levels(counts):
    return {f"build_{n}": counts.get(f"level_build_{n}", 0) / 10000 for n in (1, 2, 3)}


def adapt(counts, stats):
    # Advancement has to lead somewhere to unlock sustained heavy pressure.
    for n in (1, 2, 3):
        key = f"build_{n}_"
        starts = stats.get(key + "starts", 0)
        if starts:
            score = sum(w * stats.get(key + k, 0) for k, w in (
                ("controlled", .2), ("advanced", .45), ("shots", .8), ("goals", 1.5)))
            old = counts.get(f"level_build_{n}", 0)
            target = min(10000., 10000 * score / starts)
            counts[f"level_build_{n}"] = round(old + (1 - .97 ** starts) * (target - old))


def report(counts):
    return [dict(size=n, level=levels(counts)[f"build_{n}"],
                 **{k: counts.get(f"build_{n}_{k}", 0) for k in ("starts", *STAGES)})
            for n in (1, 2, 3)]


def guidance(frame, role):
    """Sparse ground instruction for a front player with an uncontested approach.

    Prefer an open shooting lane, then an unmarked teammate in a better
    position. Never prescribe jumping, sliding or an airborne maneuver.
    """
    me, d = frame.me, frame.me.direction
    x, y, z = frame.ball
    gap = dist(frame.ball, me.pos)
    if (role != "first" or me.demolished or not me.grounded or me.pos[2] > 55
            or not 120 < gap < 1450 or frame.kickoff or z > 185 or abs(frame.velocity[2]) > 400
            or (y - me.pos[1]) * d < -30 or y * d < -1400 or abs(x) > 3550):
        return None
    rivals = [r for r in frame.others if r.team != me.team and not r.demolished]
    if any(dist(c.pos, frame.ball) < gap + 260 for c in rivals):
        return None
    goal = (0., 5120. * d)
    net = dist(frame.ball[:2], goal)
    # Aim away from the closest goalkeeper, accounting for their momentum.
    target = None
    if net < 3900 and (5120 - d*y) > .35 * net:
        def space(p):
            return min((hypot(p[0] - c.pos[0] - .35*c.vel[0], p[1] - c.pos[1] - .35*c.vel[1])
                        for c in rivals), default=6000) - .1 * abs(p[0])
        for p in sorted(((0., goal[1]), (-590., goal[1]), (590., goal[1])), key=space, reverse=True):
            if clear_lane(frame, p, dist(frame.ball[:2], p) / 2400):
                target = p
                break
    if target is None and owns_ball(frame):
        for ally in frame.others:
            if ally.team != me.team or ally.demolished or not ally.grounded:
                continue
            p = tuple(a + .65 * v for a, v in zip(ally.pos[:2], ally.vel[:2]))
            length = dist(frame.ball[:2], p)
            if (750 < length < 1950 and abs(p[0]) < 3600 and abs(p[1]) < 4450
                    and (p[1] - y) * d > 200 and dist(p, goal) < net - 450
                    and clear_lane(frame, p, length / 1650)):
                target = p
                break
    if target is None:
        return None
    # Lead the ball, then approach from the side opposite the target.
    t = min(.50, max(0., gap - 150) / max(1050., hypot(*me.vel[:2])))
    bx, by = x + t * frame.velocity[0], y + t * frame.velocity[1]
    dx, dy = target[0] - bx, target[1] - by
    if dy * d <= 0:
        return None
    offset = min(.35 * gap, 245.) / max(1., hypot(dx, dy))
    shot = target[1] == goal[1]
    command = _ground(me, (bx - dx * offset, by - dy * offset, 17.),
                      "strike" if shot else "control", 2200 if shot else 1450)
    return dict(throttle=command.throttle, steer=command.steer, boost=command.boost)


def outlet_run(frame, role):
    """Stay available across the field when the carrier has space and cover."""
    me, d = frame.me, frame.me.direction
    if (role not in ("second", "last") or frame.kickoff or me.demolished
            or not me.grounded or me.pos[2] > 50 or frame.ball[2] > 195):
        return None
    x, y, _ = frame.ball
    if not -200 < d*y < 3300 or not 450 < d*(me.pos[1] - y) < 1600:
        return None
    allies = [c for c in frame.others if c.team == me.team and not c.demolished]
    if not allies or (role == "last" and len(allies) > 1):
        return None
    carrier = min(allies, key=lambda c: dist(c.pos, frame.ball))
    if (not carrier.grounded or dist(carrier.pos, frame.ball) > 340
            or (y - carrier.pos[1])*d < 0 or d*frame.velocity[1] < -100
            or any(r.team != me.team and not r.demolished and dist(r.pos, frame.ball) < 1050
                   for r in frame.others)):
        return None
    wing = 1 if me.pos[0] > x else -1
    p = (x + wing * 1150, y + d * 950)
    if abs(p[0]) > 3300 or not clear_lane(frame, p, .9):
        return None
    command = _ground(me, (*p, 17.), "support", 1300)
    return dict(throttle=command.throttle, steer=command.steer, boost=False)


def reinforce(history, seat, age):
    """Keep successful approach inputs in the auxiliary imitation targets only.

    A completion often arrives long after the passer acted. Look back at
    most four ground decisions before that contact in this rollout. Never
    change sampled actions, probabilities, rewards or terminal flags.
    """
    touch = len(history) - age
    if touch < 1 or age < 0 or any(row[-2][seat] for row in history[touch:]):
        return
    for j in range(touch - 1, max(-1, touch - 5), -1):
        row = history[j]
        x, action = row[0][seat], row[1][seat]
        if row[-2][seat] or x[3] or not x[35] or x[36] or action[5]:
            break
        # Replace only the ground channels. Don't teach an accidental flip,
        # air roll or brake just because it coincided with a team goal.
        for channel in (0, 1, 6):
            row[-1][seat][channel] = int(action[channel])


def _directed(release, receiver, prior):
    """A teammate in the original ball path who actively moved into the play."""
    _, ball, velocity, cars = release
    car = receiver.me
    old = cars[car.id]
    dx, dy = receiver.ball[0] - ball[0], receiver.ball[1] - ball[1]
    length = hypot(dx, dy)
    speed = hypot(*velocity[:2])
    t = length / max(speed, 1.)
    return (length >= 600 and speed > 650 and dy * car.direction > -250
            and dx * velocity[0] + dy * velocity[1] > .83 * length * speed
            and not old.demolished and dist(old.pos, car.pos) > 90
            and dist(old.vel, prior.me.vel) > 110
            and hypot(old.pos[0] + t * old.vel[0] - receiver.ball[0],
                      old.pos[1] + t * old.vel[1] - receiver.ball[1]) < 420 + 700 * t)


class Attack:
    """One bonus per stage per kickoff or situation. No future observation is an input."""
    def __init__(self, size):
        self.size = size
        self.stages = set()
        self.actions = [deque(maxlen=10) for _ in range(size)]
        self.confirmed = []
        self.break_chain()

    def break_chain(self):
        self.owner = self.release = self.helper = self.shot = None
        self.streak = 0
        self.progress = False

    def _award(self, name, rewards, seat, amount, tick, start):
        if name in self.stages:
            return
        self.stages.add(name)
        rewards[seat] += amount
        self.confirmed.append((seat, tick - start))
        if self.helper is not None:
            passer, sent = self.helper
            rewards[passer] += amount * .5
            self.confirmed.append((passer, tick - sent))

    def step(self, tick, before, frames, commands, rival_hit, goal, rewards, threat):
        self.confirmed.clear()
        hits = []
        for i, (frame, command) in enumerate(zip(frames, commands, strict=True)):
            actions = self.actions[i]
            if frame.me.demolished or frame.kickoff:
                actions.clear()
            else:
                actions.append((command.throttle, command.steer, command.boost, command.jump))
            if frame.touched:
                hits.append(i)
        if (rival_hit or len(hits) > 1 or frames[0].kickoff or goal < 0
                or (self.owner is not None and frames[self.owner].me.demolished)):
            self.break_chain()
            return
        if self.owner is not None and tick - self.last > 36 and self.shot is None:
            self.break_chain()
        if hits:
            i = hits[0]
            frame, prior = frames[i], before[i]
            car, d = frame.me, frame.me.direction
            inputs = self.actions[i]
            active = len(inputs) >= 3 and any(any(a) for a in inputs)
            adjusted = active and (any(a[1] or a[3] for a in inputs) or len(set(inputs)) > 1)
            if car.demolished or prior.kickoff or not active or threat(frame, -d) > .08:
                self.break_chain()
                return
            impulse = dist(prior.velocity, frame.velocity)
            if self.owner != i:
                passed = (self.release and adjusted and 3 <= tick - self.release[0] <= 36
                          and impulse > 95 and _directed(self.release, frame, prior)
                          and (owns_ball(frame) or frame.velocity[1] * d > 250))
                helper = (self.owner, self.release[0]) if passed else None
                self.break_chain()
                if passed:
                    self.helper = helper
                    self.progress = True
                    self.stages.add("assisted")
                    self._award("advanced", rewards, i, .13, tick, tick)
                if impulse < 70:
                    return
                self.owner, self.start, self.origin = i, tick, frame.ball
                self.adjusted = False
            self.adjusted |= adjusted
            self.last = tick
            # Keep the original shooter and time for a follow-through
            # that stays on target. A deflection away breaks that shot.
            on_target = frame.velocity[1] * d > 850 and threat(frame, d) > .17
            if not on_target:
                self.shot = None
            if impulse > 80:
                self.release = None
                if self.adjusted and impulse > 160:
                    self.release = (tick, frame.ball, frame.velocity, {f.me.id: f.me for f in frames})
            if (self.shot is None and self.progress and adjusted and impulse > 160 and on_target
                    and threat(frame, d) > threat(prior, d) + .04):
                self.shot = tick
                self._award("shots", rewards, i, .21, tick, tick)

        if self.owner is None:
            return
        i = self.owner
        frame = frames[i]
        if self.shot is not None:
            if tick - self.shot > 60:
                self.break_chain()
            elif goal > 0:
                self._award("goals", rewards, i, .32, tick, self.shot)
            return
        if goal or not owns_ball(frame):
            self.streak = 0
            return
        self.streak += 1
        self.last = tick
        if self.streak < 5 or not self.adjusted:
            return
        self._award("controlled", rewards, i, .07, tick, self.start)
        net = (0, 5120 * frame.me.direction)
        if not self.progress and dist(self.origin[:2], net) - dist(frame.ball[:2], net) > 420:
            self.progress = True
            self._award("advanced", rewards, i, .13, tick, self.start)

    def record(self, stats):
        key = f"build_{self.size}_"
        stats[key + "starts"] += 1
        for stage in self.stages:
            stats[key + stage] += 1
