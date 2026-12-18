"""RocketSim experience for the eight-channel neural driver."""
from collections import Counter
from dataclasses import replace
from math import dist, hypot
from types import SimpleNamespace

import numpy as np

from controller import Controller
from driver import Driver
from neural_features import CHANNELS, labels, observe
from neural_trials import SKILLS, reset_skill, skill_success
from policy import MATCH, PROMOTED, Model, Policy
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


def support_quality(frame, teammate):
    """Rate available cover at a teammate's touch, once per play."""
    me = frame.me
    depth = (frame.ball[1] - me.pos[1]) * me.direction
    gap = dist(me.pos, frame.ball)
    if me.demolished or teammate.team != me.team or threat(frame, -me.direction):
        return 0.
    if gap < 580 and dist(me.pos, teammate.pos) < 550:
        return -.09  # close enough to block the teammate's challenge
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
    possession = np.clip((nearest(rivals) - nearest(team)) / 1800, -1, 1)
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


class Arena:
    """One independent environment. A learner can take any seat on either side."""
    def __init__(self, size, rng, lane='mixed'):
        self.lane = lane
        self.size, self.rng = size, rng
        self.sim = Simulation(rng.getrandbits(63), size)
        self.frame = None
        self.stats = Counter()

    def reset(self, weights, scenes, opponents, levels):
        rng = self.rng
        self.slot = rng.randrange(2 * self.size)
        self.team = self.slot % 2
        self.skill = None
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
        if self.lane in drills or (mixed and roll < .78):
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
        self.allies = (rng.choice(opponents)() if self.size > 1 and opponents and rng.random() < .35
                       else ScriptedTeam("current", weights=weights))
        self.rivals = (rng.choice(opponents)() if opponents and rng.random() < .35 else
                       ScriptedTeam(rng.choice(STYLES), weights=weights))
        self.new_play()

    def new_play(self):
        self.first = True
        self.frame = self.read(self.slot)
        self.start = self.frame
        self.best_gap = self.initial_gap = max(180., dist(self.frame.me.pos, self.frame.ball))
        self.touch_budget = .65
        self.assessed_support = False
        self.previous = self.last = self.now = observe(self.frame)
        self.value = potential(self.frame)

    def read(self, i):
        frame = self.sim.neural_frame(i, (self.length - self.ticks) / 15)
        return replace(frame, scores=self.scores) if self.match else frame

    def observation(self):
        return np.concatenate((self.now, self.previous))

    def act(self, command):
        # The fixed controller recovers when airborne. Never make that
        # behavior the target for an airborne interception.
        teacher = [-1] * len(CHANNELS)
        if self.skill not in ("aerial", "wall"):
            target = self.teacher([self.frame], self.first)[0]
            if self.frame.me.grounded or self.skill == "recovery":
                teacher = labels({k: getattr(target, k) for k in CHANNELS})
        controls = [None] * (2 * self.size)
        controls[self.slot] = command
        for team, policy in ((self.team, self.allies), (1-self.team, self.rivals)):
            seats = [s for s in range(team, 2 * self.size, 2) if s != self.slot]
            if seats:
                for i, c in zip(seats, policy([self.read(s) for s in seats], self.first), strict=True):
                    controls[i] = c
        self.first = False
        before = self.frame
        goal = self.sim.step_neural(*controls)
        self.ticks += 1
        self.frame = self.read(self.slot)
        touched = self.frame.touched
        self.previous, self.last = self.last, self.now
        self.now = observe(self.frame)
        done = self.ticks >= self.length or (goal and not self.match)
        after = potential(self.frame)
        reward = (GAMMA * after if not done and not goal else 0) - self.value
        self.value = after
        if touched:
            # Cap positive shaping per play. Tapping repeatedly can never
            # outweigh a goal and dangerous touches still cost credit.
            value = min(self.touch_budget, touch_quality(before, self.frame))
            self.touch_budget -= max(0., value)
            reward += value
        if not self.assessed_support and self.size > 1 and not self.skill and not touched and not goal:
            for seat in range(self.team, 2 * self.size, 2):
                if seat != self.slot and self.sim.frame(seat).touched:
                    reward += support_quality(before, self.sim.frame(seat).me)
                    self.assessed_support = True
                    break
        if self.skill and not self.succeeded:
            if self.skill in ("ground", "wall", "aerial", "kickoff") and not self.frame.me.demolished:
                # Credit only new personal progress toward the ball. Measure
                # against its previous location so waiting for it earns nothing.
                gap = max(180., dist(self.frame.me.pos, self.frame.ball))
                approach = dist(before.me.pos, before.ball) - dist(self.frame.me.pos, before.ball)
                improved = max(0., min(approach, self.best_gap - gap))
                reward += .17 * improved / self.initial_gap
                self.best_gap = min(self.best_gap, gap)
            if skill_success(self.skill, self.start, self.frame, touched):
                self.succeeded = True
                reward += .9
            elif done:
                reward -= .18
        if goal:
            scores = self.sim.frame(self.slot).scores
            self.scores = tuple(a + b for a, b in zip(self.scores, scores))
            reward += 3 * (scores[self.team] - scores[1 - self.team])
            if not done:
                self.sim.reset("kickoff")
                self.new_play()
        if done:
            if self.match:
                diff = self.scores[self.team] - self.scores[1-self.team]
                reward += 4 * ((diff > 0) - (diff < 0))
            self.stats["episodes"] += 1
            if self.skill:
                self.stats[self.skill] += 1
                self.stats[self.skill + "_won"] += int(self.succeeded)
        return reward, done, teacher
