"""Follow a team's play through actual RocketSim contacts, at 15 decisions/s."""
from collections import deque
from dataclasses import replace
from math import dist, hypot

from controller import _ground
from neural_coordination import clear_lane, owns_ball
from neural_passing import covering, launch, options, outlet_run


STAGES = ("controlled", "advanced", "assisted", "shots", "goals")
TEAM = ("teamStarts", "possession", "available", "supported", "attempted", "received",
        "short", "long", "back", "wall")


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
    rows = []
    for n in (1, 2, 3):
        metrics = ("starts", *STAGES)
        if n > 1:
            metrics += TEAM
        if n == 3:
            metrics += ("covered",)
        rows.append(dict(size=n, level=levels(counts)[f"build_{n}"],
                         **{k: counts.get(f"build_{n}_{k}", 0) for k in metrics}))
    return rows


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
            or y * d < -1400 or abs(x) > 3550):
        return None
    rivals = [r for r in frame.others if r.team != me.team and not r.demolished]
    if any(dist(c.pos, frame.ball) < gap + 260 for c in rivals):
        return None
    goal = (0., 5120. * d)
    net = dist(frame.ball[:2], goal)
    # Aim away from the closest goalkeeper, accounting for their momentum.
    target = None
    if (y - me.pos[1]) * d >= -30 and net < 3900 and (5120 - d*y) > .35 * net:
        def space(p):
            return min((hypot(p[0] - c.pos[0] - .35*c.vel[0], p[1] - c.pos[1] - .35*c.vel[1])
                        for c in rivals), default=6000) - .1 * abs(p[0])
        for p in sorted(((0., goal[1]), (-590., goal[1]), (590., goal[1])), key=space, reverse=True):
            if clear_lane(frame, p, dist(frame.ball[:2], p) / 2400):
                target = p
                break
    # Pick a lane early enough to approach the right side of the ball.
    # Preserve an open shot. A reset needs pressure or an approach that
    # already favours recycling the ball over turning towards goal.
    t = min(.50, max(0., gap - 150) / max(1050., hypot(*me.vel[:2])))
    bx, by = x + t * frame.velocity[0], y + t * frame.velocity[1]
    shot = target is not None
    if not shot:
        for route in options(frame, delay=t):
            dx, dy = route.aim[0] - bx, route.aim[1] - by
            alignment = ((bx - me.pos[0]) * dx + (by - me.pos[1]) * dy) / max(
                1., hypot(dx, dy) * hypot(bx - me.pos[0], by - me.pos[1]))
            if alignment < (.25 if gap < 350 else -.10):
                continue
            if route.kind == "back" and not ((y - me.pos[1])*d < -30 or any(
                    hypot(c.pos[0] + .5*c.vel[0] - bx, c.pos[1] + .5*c.vel[1] - by) < 1550
                    for c in rivals)):
                continue
            target = route.aim
            break
    if target is None:
        return None
    dx, dy = target[0] - bx, target[1] - by
    offset = min(.40 * gap, 275.) / max(1., hypot(dx, dy))
    command = _ground(me, (bx - dx * offset, by - dy * offset, 17.),
                      "strike" if shot else "control", 2200 if shot else 1650)
    return dict(throttle=command.throttle, steer=command.steer, boost=command.boost)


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


class Attack:
    """One bonus per stage per kickoff or situation. No future observation is an input."""
    def __init__(self, size):
        self.size = size
        self.stages = set()
        self.team = set()
        self.recent = deque(maxlen=9)
        self.actions = [deque(maxlen=10) for _ in range(size)]
        self.confirmed = []
        self.break_chain()

    def break_chain(self):
        self.recent.clear()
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

    def _moving(self, i, frames):
        inputs = self.actions[i]
        return (len(self.recent) >= 5 and len(inputs) >= 5
                and (len(set(inputs)) > 1 or any(a[1] for a in inputs))
                and dist(self.recent[0][i].me.pos, frames[i].me.pos) > 185
                and dist(self.recent[0][i].me.vel, frames[i].me.vel) > 110
                and all(not row[i].me.demolished for row in self.recent))

    def _support(self, frames, rewards):
        self.team.add("possession")
        if "supported" in self.team:
            return
        carrier = frames[self.owner]
        for route in options(carrier):
            self.team.add("available")
            i = next(i for i, f in enumerate(frames) if f.me.id == route.receiver)
            if not self._moving(i, frames):
                continue
            # Would this outlet still exist had the teammate simply coasted?
            # Keep the ball, opponents and third player in their actual places.
            old = self.recent[0][i].me
            dt = (len(self.recent) - 1) / 15
            coast = replace(old, pos=tuple(x + dt*v for x, v in zip(old.pos, old.vel)))
            ghost = replace(carrier, others=tuple(coast if c.id == old.id else c for c in carrier.others))
            if any(r.receiver == route.receiver for r in options(ghost)):
                continue
            self.team.add("supported")
            rewards[i] += .045
            break

    def _cover(self, frames, rewards):
        if self.size != 3 or "covered" in self.team:
            return
        for i, f in enumerate(frames):
            if (i != self.owner and (self.helper is None or i != self.helper[0])
                    and self._moving(i, frames) and covering(f.me, f.ball)
                    and all(covering(row[i].me, row[i].ball) for row in self.recent)):
                self.team.add("covered")
                rewards[i] += .055
                break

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
        # A carry in a teammate's direction is not yet a release. Count a
        # genuine separation even when a defender then intercepts the pass.
        if self.release and "attempted" not in self.team:
            sender = frames[self.owner]
            if (not sender.me.demolished and dist(sender.me.pos, sender.ball) > 305
                    and dist(self.release.start, sender.ball[:2]) > 270):
                self.team.add("attempted")
        if (rival_hit or len(hits) > 1 or frames[0].kickoff or goal < 0
                or (self.owner is not None and frames[self.owner].me.demolished)):
            self.break_chain()
            return
        if self.owner is not None and tick - self.last > 36 and self.shot is None:
            self.break_chain()
        if self.size > 1:
            self.recent.append(frames)
        if self.release:
            if any(f.me.demolished and f.me.id == self.release.car.id for f in frames):
                self.release = None
            elif not hits:
                self.release.observe(before[0], frames[0])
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
                passed = (self.release and adjusted and impulse > 95
                          and (owns_ball(frame) or frame.velocity[1] * d > 250)
                          and self.release.reception(frame, prior, tick))
                if passed:
                    self.helper = self.owner, self.release.tick
                    self.owner = i
                    self.progress = True
                    self.shot = None
                    self.streak = 0
                    # A carrying advance must never consume the pass bonus.
                    if "assisted" not in self.stages:
                        self.team.update(("attempted", "received", passed))
                        self._award("assisted", rewards, i, .12, tick, tick)
                    self._award("advanced", rewards, i, .13, tick, tick)
                    self._cover(frames, rewards)
                else:
                    self.break_chain()
                    if self.size > 1:
                        self.recent.append(frames)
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
            self.release = None
            if self.size > 1 and adjusted and impulse > 160:
                self.release = launch(tick, frame, frames)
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
        if self.size > 1 and self.adjusted:
            self._support(frames, rewards)
        self.streak += 1
        self.last = tick
        if self.streak < 5 or not self.adjusted:
            return
        self._award("controlled", rewards, i, .07, tick, self.start)
        net = (0, 5120 * frame.me.direction)
        if not self.progress and dist(self.origin[:2], net) - dist(frame.ball[:2], net) > 420:
            self.progress = True
            self._award("advanced", rewards, i, .13, tick, self.start)
            self._cover(frames, rewards)

    def record(self, stats):
        key = f"build_{self.size}_"
        stats[key + "starts"] += 1
        if self.size > 1:
            stats[key + "teamStarts"] += 1
        for stage in self.stages | self.team:
            stats[key + stage] += 1
