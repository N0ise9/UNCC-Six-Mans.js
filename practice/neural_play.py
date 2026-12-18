"""RocketSim experience for the eight-channel neural driver."""
from collections import Counter
from dataclasses import replace
from math import dist, hypot
from types import SimpleNamespace

import numpy as np

import neural_drills
from controller import Controller
from driver import Driver
from neural_features import CHANNELS, labels, observe
from neural_kickoff import kickoff_target
from neural_trials import SKILLS, reset_skill, skill_success
from policy import MATCH, PROMOTED, Model, Policy, arrival
from replay_prior import ReplayBook
from simulation import Simulation
from skills import fit

GAMMA = .995
STYLES = ("current", "aggressive", "defensive", "control")


def frozen_teacher():
    """Capture one consistent copy of the approved tactics and live evidence."""
    live, approved = Model.load(MATCH), Model.load(PROMOTED)
    tuning = fit(live.skills)
    return {"live": live.values, "prior": approved.values, "replays": ReplayBook().data,
            "timing": {str(n): approved.tuning.get(str(n), {}) | tuning for n in (1, 2, 3)}}


class ScriptedTeam:
    def __init__(self, style, *, weights=None):
        if style not in STYLES:
            raise ValueError("Unknown opponent")
        self.style, self.drivers = style, {}
        if style == "current":
            snapshot = weights or frozen_teacher()
            self.model = Model(values=snapshot["live"], tuning=snapshot["timing"])
            self.prior = Model(values=snapshot["prior"])
            self.book = SimpleNamespace(data=snapshot["replays"])

    def __call__(self, frames, reset):
        if reset:
            self.drivers.clear()
        controls = []
        for frame in frames:
            car = frame.me
            if self.style == "current":
                if car.id not in self.drivers:
                    self.drivers[car.id] = Driver(Policy(self.model, prior=self.prior, explore=0),
                                                  learning=False, book=self.book)
                controls.append(self.drivers[car.id].step(frame))
                continue
            if car.id not in self.drivers:
                self.drivers[car.id] = Controller()
            tactic = "challenge"
            if self.style != "aggressive" and not frame.kickoff:
                closer = any(c.team == car.team and not c.demolished and
                             dist(c.pos, frame.ball) < dist(car.pos, frame.ball) for c in frame.others)
                if self.style == "defensive":
                    tactic = "cover" if closer else "shadow" if car.direction * frame.ball[1] > -850 else "strike"
                else:
                    tactic = "support" if closer else "control" if car.direction * frame.ball[1] < 2800 else "strike"
            controls.append(self.drivers[car.id].drive(frame, tactic))
        return controls


def threat(frame, direction):
    """Fast, bounded estimate of a direct shot across a particular goal line."""
    x, y, z = frame.ball
    vx, vy, vz = frame.velocity
    speed = direction * vy
    if speed <= 350:
        return 0.
    t = max(0., 5120 - direction * y) / speed
    # Reject high crossbar misses. A low/bouncing ball can still roll in.
    if t > 4 or z + t * (vz - 325 * t) > 550:
        return 0.
    aim = max(0., min(1., (900 - abs(x + vx * t)) / 300))
    return aim * min(1., speed / 1800) / (1 + .25 * t)


def touch_quality(before, after):
    """Only the learner's fresh contact earns extra credit for changing a play."""
    me = after.me
    if not after.touched or me.demolished:
        return 0.
    d = me.direction
    shot = threat(after, d) - threat(before, d)
    save = threat(before, -d) - threat(after, -d)
    change = d * (after.velocity[1] - before.velocity[1])
    value = .43 * shot + .54 * save + .10 * max(-1., min(1., change / 1800))
    # A lateral outlet needs an open teammate at the projected destination.
    if change > -300 and not threat(after, -d) and hypot(*after.velocity[:2]) > 700:
        target = tuple(a + .6 * b for a, b in zip(after.ball[:2], after.velocity[:2]))
        if abs(target[0]) < 4000 and abs(target[1]) < 5000:
            gap = {0: 12000., 1: 12000.}
            for car in after.others:
                if not car.demolished:
                    gap[car.team] = min(gap[car.team], dist(car.pos[:2], target))
            if gap[me.team] < 650 and gap[me.team] + 400 < gap[1 - me.team]:
                value += .10
    return value


def support_quality(frame, teammate, role=None):
    """Rate available cover at a teammate's touch, once per play."""
    me = frame.me
    depth = (frame.ball[1] - me.pos[1]) * me.direction
    gap = dist(me.pos, frame.ball)
    if me.demolished or teammate.team != me.team or threat(frame, -me.direction):
        return 0.
    if gap < 580 and dist(me.pos, teammate.pos) < 550:
        return -.09  # close enough to block the teammate's challenge
    if role == "last" and me.direction * frame.ball[1] < -2500:
        # Inside our own box, do not require the last car to be farther
        # behind the ball than the goal line. Protect the lane instead.
        if depth > 0 and abs(me.pos[0]) < 1200 and me.direction * me.pos[1] < -3600:
            return .06
        return 0.
    if 850 < depth < 3000 and gap < 3400 and abs(me.pos[0]) < 3000:
        return .06
    return 0.


def potential(frame):
    """Bounded shared field value with a smaller car approach component."""
    me = frame.me
    team = [me] + [c for c in frame.others if c.team == me.team and not c.demolished]
    rivals = [c for c in frame.others if c.team != me.team and not c.demolished]
    ball = frame.ball

    def nearest(cars):
        return min((dist(c.pos, ball) for c in cars if not c.demolished), default=11000)

    # A favorable pass can be valuable even when the learner is moving away.
    possession = max(-1., min(1., (nearest(rivals) - nearest(team)) / 1800))
    net = (0., 5120. * me.direction, 300.)
    danger = (dist(ball, (0., -net[1], 300.)) - dist(ball, net)) / 10240
    velocity = frame.velocity[1] * me.direction / 6000
    # First player closes. With a better placed teammate the learner
    # should stay within supporting distance on the goal side of the play.
    gap = dist(me.pos, ball)
    if gap <= nearest(team[1:]) + 150:
        approach = 1 - min(gap / 4200, 1.)
    else:
        depth = (ball[1] - me.pos[1]) * me.direction
        approach = max(-1., 1 - abs(depth - 1650) / 1800 - max(0., gap - 3200) / 2400)
    if me.demolished:
        approach = 0.
    spacing = min((dist(c.pos, me.pos) for c in team[1:]), default=1200)
    return float(.45 * danger + .14 * velocity + .16 * possession + .13 * approach
                 + .03 * min(spacing / 1200, 1) + .02 * me.boost / 100)


def rotation(frames):
    """Use an arrival race for the challenger and retain the deepest remaining cover."""
    if len(frames) == 1:
        return ["first"]
    live = [i for i, frame in enumerate(frames) if not frame.me.demolished]
    roles = [None] * len(frames)
    if not live:
        return roles
    first = min(live, key=lambda i: (arrival(frames[i].me, frames[i]), frames[i].me.id))
    roles[first] = "first"
    live.remove(first)
    if live:
        d = frames[first].me.direction
        last = min(live, key=lambda i: (frames[i].me.pos[1] * d, frames[i].me.id))
        roles[last] = "last"
        live.remove(last)
        for i in live:
            roles[i] = "second"
    return roles


def guidance(frame, role, target, tactic):
    """Avoid reinforcing two simultaneous challenges or stationary copies."""
    me = frame.me
    if role in ("second", "last") and tactic in ("challenge", "strike", "control"):
        # The scripted teacher decides independently for each car. When
        # arrivals are close it can send both. Leave one player goal-side.
        # Never teach backing away during an emergency save.
        if threat(frame, -me.direction):
            return None
        if role == "last" and frame.ball[1] * me.direction < -1800:
            target = Controller().drive(frame, "cover")
        elif role == "last" and len(frame.others) == 5:
            # A 3v3 already has a second car supporting the play.
            # Mask the ambiguous example instead of stacking both cars.
            return None
        else:
            target = Controller().drive(frame, "support")
    if role != "first" and abs(target.throttle) < .33 and not target.boost and not target.jump:
        # A steering input at a near standstill is not a useful instruction.
        if hypot(*me.vel[:2]) < 100:
            return None
    return target


class _Seat:
    """A car owns its history and reward estimates even when its role changes."""
    def __init__(self, slot, frame):
        self.slot = slot
        self.start = self.frame = frame
        self.previous = self.last = self.now = observe(frame)
        self.value = potential(frame)
        self.assessed_support = False
        self.assessed_cover = False

    def advance(self, frame, terminal):
        self.frame = frame
        self.previous, self.last = self.last, self.now
        self.now = observe(frame)
        if frame.me.demolished:
            self.last = self.previous = self.now
        after = potential(frame) if not terminal else 0.
        reward = GAMMA * after - self.value
        self.value = after
        return reward


class Arena:
    """An independent field. Situation and match fields run a whole learning side."""
    def __init__(self, size, rng, lane='mixed'):
        self.lane = lane
        self.size, self.rng = size, rng
        self.sim = Simulation(rng.getrandbits(63), size)
        self.learner_count = size if lane in ("matches", "situations") else 1
        self.learners = []
        self.stats = Counter()
        self.schedule = neural_drills.Schedule()

    def reset(self, weights, scenes, opponents, levels):
        rng = self.rng
        self.slot = rng.randrange(2 * self.size)
        self.team = self.slot % 2
        if self.learner_count > 1:
            self.slot = self.team  # full teams always run in simulator slot order
        self.skill = self.exercise = self.drill = None
        self.succeeded = False
        self.scores = (0, 0)
        self.ticks = 0
        self.length = 15 * 12
        self.match = False
        roll = rng.random()
        # Dedicated fields keep the 300-second games from taking over the
        # five-second drills. Small configurations approximate by duration.
        mixed = self.lane == "mixed"
        drills = {"fundamentals": ("ground", "defense", "recovery"),
                  "mechanics": ("aerial", "wall", "kickoff")}
        practicing = self.lane in drills or (mixed and roll < .78)
        if practicing:
            self.exercise = self.schedule.next(self.lane, rng)
        if self.exercise:
            self.drill = neural_drills.start(self.exercise, levels, self.sim, self.size, self.slot, rng)
            self.length = 15 * 6
        elif practicing:
            choices = drills.get(self.lane, SKILLS)
            self.skill = rng.choices(choices, weights=[1.4 - levels[k] for k in choices])[0]
            # Keep easy drills in rotation and let even a new aerial learner
            # encounter launches from the floor as well as mid-flight starts.
            difficulty = (rng.random() if rng.random() < .25 else
                          min(1., levels[self.skill] + rng.uniform(0., .25)))
            reset_skill(self.sim, self.size, self.slot, self.skill, rng, difficulty)
            self.length = 15 * 5
        elif self.lane == "matches" or (mixed and roll >= .994):
            self.sim.reset("kickoff")
            self.match = True
            self.length = 15 * 300
        elif scenes and (roll < .955 if mixed else roll < .8):
            self.sim.reset_scene(rng.choice(scenes))
        else:
            self.sim.reset(rng.choice(("attack", "defend", "midfield", "kickoff")))
            self.length = 15 * 15
        self.teacher = ScriptedTeam("current", weights=weights)
        if self.learner_count < self.size:
            self.allies = (rng.choice(opponents)() if opponents and rng.random() < .35
                           else ScriptedTeam("current", weights=weights))
        self.rivals = (rng.choice(opponents)() if opponents and rng.random() < .35 else
                       ScriptedTeam(rng.choice(STYLES), weights=weights))
        self.new_play()

    def new_play(self):
        self.first = self.first_target = True
        ours = range(self.team, 2 * self.size, 2)
        self.rival_slots = range(1 - self.team, 2 * self.size, 2)
        self.ally_slots = [i for i in ours if i != self.slot] if self.learner_count == 1 else []
        self.learners = [_Seat(i, self.read(i)) for i in ([self.slot] if self.learner_count == 1 else ours)]
        self.best_gap = self.initial_gap = max(180., dist(self.frame.me.pos, self.frame.ball))
        self.touch_budget = .65
        self.passer = None

    @property
    def frame(self):
        return self.learners[0].frame if self.learners else None

    @property
    def value(self):
        return self.learners[0].value

    def read(self, i):
        frame = self.sim.neural_frame(i, (self.length - self.ticks) / 15)
        return replace(frame, scores=self.scores) if self.match else frame

    def observations(self):
        return [np.concatenate((car.now, car.previous)) for car in self.learners]

    def observation(self):
        return self.observations()[0]

    def act(self, command):
        rewards, done, teachers = self.act_team([command])
        return rewards[0], done, teachers[0]

    def _targets(self, before, roles):
        teachers = [[-1] * len(CHANNELS) for _ in self.learners]
        if self.exercise or self.skill in ("aerial", "wall"):
            return teachers
        scripted = None
        for i, (seat, frame) in enumerate(zip(self.learners, before, strict=True)):
            if frame.me.demolished:
                continue
            target = kickoff_target(frame, seat.start, frame.time - seat.start.time) if frame.kickoff else None
            if target is None:
                if not frame.me.grounded and self.skill != "recovery":
                    continue
                if scripted is None:
                    scripted = self.teacher(before, self.first_target)
                    self.first_target = False
                target = scripted[i]
                if self.learner_count > 1:
                    target = guidance(frame, roles[i], target, self.teacher.drivers[frame.me.id].action)
            if target is not None:
                teachers[i] = labels({key: getattr(target, key) for key in CHANNELS})
        return teachers

    def _cooperate(self, before, roles, rewards):
        # Check a teammate's challenge against the *preceding* support
        # positions. Only credit completed, unbroken passes between cars.
        hits = [i for i, seat in enumerate(self.learners) if seat.frame.touched]
        rival_hit = any(self.sim.frame(i).touched for i in self.rival_slots)
        if rival_hit:
            self.passer = None
            for i, seat in enumerate(self.learners):
                if (roles[i] != "last" or seat.assessed_cover or before[i].kickoff
                        or not threat(seat.frame, -seat.frame.me.direction)):
                    continue
                me = before[i].me
                depth = (before[i].ball[1] - me.pos[1]) * me.direction
                if depth > 250 and abs(me.pos[0]) < 1800:
                    rewards[i] += .08
                elif depth < -200 and not hits:
                    rewards[i] -= .08
                seat.assessed_cover = True
        if len(hits) != 1:
            if hits:
                self.passer = None
            return
        hitter = hits[0]
        for i, seat in enumerate(self.learners):
            if i != hitter and not seat.assessed_support and not before[i].kickoff:
                bonus = support_quality(before[i], before[hitter].me, roles[i])
                rewards[i] += bonus
                seat.assessed_support = bool(bonus)
        if self.passer is not None:
            sender, tick, origin, velocity = self.passer
            receiver = self.learners[hitter].frame
            dx, dy = receiver.ball[0] - origin[0], receiver.ball[1] - origin[1]
            distance = hypot(dx, dy)
            toward = velocity[0] * dx + velocity[1] * dy
            if (sender != hitter and 3 <= self.ticks - tick <= 36 and distance >= 600
                    and toward > .6 * distance * hypot(*velocity[:2])
                    and not receiver.me.demolished and receiver.velocity[1] * receiver.me.direction > 250):
                credit = min(.10, self.touch_budget / 2)
                rewards[sender] += credit
                rewards[hitter] += credit
                self.touch_budget -= 2 * credit
        sent = self.learners[hitter].frame
        self.passer = None if rival_hit else (hitter, self.ticks, sent.ball, sent.velocity)

    def _drill(self, before, done):
        if self.succeeded:
            return 0.
        reward = 0.
        if self.skill in ("ground", "wall", "aerial", "kickoff") and not self.frame.me.demolished:
            # Measure against the previous location to exclude waiting.
            gap = max(180., dist(self.frame.me.pos, self.frame.ball))
            approach = dist(before.me.pos, before.ball) - dist(self.frame.me.pos, before.ball)
            improved = max(0., min(approach, self.best_gap - gap))
            reward += .17 * improved / self.initial_gap
            self.best_gap = min(self.best_gap, gap)
        if skill_success(self.skill, self.learners[0].start, self.frame, self.frame.touched):
            self.succeeded = True
            reward += .9
        elif done:
            reward -= .18
        return reward

    def act_team(self, commands):
        if len(commands) != self.learner_count:
            raise ValueError("Provide one action for every learning car")
        before = [seat.frame for seat in self.learners]
        roles = rotation(before)
        teachers = self._targets(before, roles)
        controls = [None] * (2 * self.size)
        for seat, command in zip(self.learners, commands, strict=True):
            controls[seat.slot] = command
        if self.ally_slots:
            allies = self.allies([self.read(i) for i in self.ally_slots], self.first)
            for i, command in zip(self.ally_slots, allies, strict=True):
                controls[i] = command
        rivals = self.rivals([self.read(i) for i in self.rival_slots], self.first)
        for i, command in zip(self.rival_slots, rivals, strict=True):
            controls[i] = command
        self.first = False
        if self.exercise and self.drill.override:
            self.drill.override(self.sim, controls, self.ticks)
        goal = self.sim.step_neural(*controls)
        self.ticks += 1
        done = self.ticks >= self.length or (goal and not self.match)
        rewards = []
        for seat, prior in zip(self.learners, before, strict=True):
            reward = seat.advance(self.read(seat.slot), done or goal)
            if seat.frame.touched and not self.exercise:
                # Share one per-play budget. Never attribute a teammate's
                # individual shot or save to the other cars.
                value = min(self.touch_budget, touch_quality(prior, seat.frame))
                self.touch_budget -= max(0., value)
                reward += value
            rewards.append(reward)
        if self.learner_count > 1:
            self.stats["team_steps"] += self.learner_count
            if not goal:
                self._cooperate(before, roles, rewards)
        elif self.exercise:
            # A first touch is not always useful. Let the exercise judge the
            # sequence, while preserving goal rewards and potential shaping.
            value, success = self.drill.step(self.sim, before[0], self.frame, commands[0], done)
            rewards[0] += value
            self.succeeded |= bool(success)
        elif self.ally_slots and not self.skill and not goal and not self.frame.touched:
            learner = self.learners[0]
            if not learner.assessed_support:
                for i in self.ally_slots:
                    if self.sim.frame(i).touched:
                        rewards[0] += support_quality(before[0], self.sim.frame(i).me)
                        learner.assessed_support = True
                        break
        if self.skill:
            rewards[0] += self._drill(before[0], done)
        shared = 0
        if goal:
            scores = self.sim.frame(self.slot).scores
            self.scores = tuple(a + b for a, b in zip(self.scores, scores))
            shared += 3 * (scores[self.team] - scores[1 - self.team])
            if not done:
                self.sim.reset("kickoff")
                self.new_play()
        if done:
            if self.match:
                diff = self.scores[self.team] - self.scores[1-self.team]
                shared += 4 * ((diff > 0) - (diff < 0))
            self.stats["episodes"] += 1
            if self.exercise:
                neural_drills.record(self.stats, self.exercise, self.size, self.succeeded)
            if self.skill:
                self.stats[self.skill] += 1
                self.stats[self.skill + "_won"] += int(self.succeeded)
        return [reward + shared for reward in rewards], done, teachers
