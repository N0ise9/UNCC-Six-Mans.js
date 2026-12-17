"""RocketSim experience for the eight-channel neural driver."""
from collections import Counter
from dataclasses import replace
from math import dist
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
REPEAT = 4  # 8 physics ticks, 15 controller decisions per simulated second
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
    approach = 1 - min(dist(me.pos, ball) / 4200, 1.)
    spacing = min((dist(c.pos, me.pos) for c in team[1:]), default=1200)
    return float(.45 * danger + .14 * velocity + .16 * possession + .13 * approach
                 + .03 * min(spacing / 1200, 1) + .02 * me.boost / 100)


class Arena:
    """One independent environment. A learner can take any seat on either side."""
    def __init__(self, size, rng):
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
        if roll < .46:
            # Revisit mastered drills; give weaker skills more attempts.
            self.skill = rng.choices(SKILLS, weights=[1.4 - levels[k] for k in SKILLS])[0]
            # Keep easy drills in rotation and let even a new aerial learner
            # encounter launches from the floor as well as mid-flight starts.
            difficulty = (rng.random() if rng.random() < .25 else
                          min(1., levels[self.skill] + rng.uniform(0., .25)))
            reset_skill(self.sim, self.size, self.slot, self.skill, rng, difficulty)
            self.length = 15 * 5
        elif roll < .80 and scenes:
            self.sim.reset_scene(rng.choice(scenes))
        elif roll > .93:
            self.sim.reset("kickoff")
            self.match = True
            self.length = 15 * 300
        else:
            self.sim.reset(rng.choice(("attack", "defend", "midfield", "kickoff")))
            self.length = 15 * 30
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
        self.previous = self.last = self.now = observe(self.frame)
        self.value = potential(self.frame)

    def read(self, i):
        frame = self.sim.neural_frame(i, (self.length - self.ticks) / 15)
        return replace(frame, scores=self.scores) if self.match else frame

    def observation(self):
        return np.concatenate((self.now, self.previous))

    def act(self, command):
        target = self.teacher([self.frame], self.first)[0]
        teacher = labels({k: getattr(target, k) for k in CHANNELS})
        # The fixed controller recovers when airborne. Never make that
        # behavior the target for an airborne interception.
        if self.skill in ("aerial", "wall") or not self.frame.me.grounded:
            teacher = [-1] * len(CHANNELS)
        controls = [None] * (2 * self.size)
        controls[self.slot] = command
        for team, policy in ((self.team, self.allies), (1-self.team, self.rivals)):
            seats = [s for s in range(team, 2 * self.size, 2) if s != self.slot]
            if seats:
                for i, c in zip(seats, policy([self.read(s) for s in seats], self.first), strict=True):
                    controls[i] = c
        self.first = False
        touched = False
        for _ in range(REPEAT):
            goal = self.sim.step(*controls)
            touched |= self.sim.frame(self.slot).touched
            if goal:
                break
        self.ticks += 1
        self.frame = replace(self.read(self.slot), touched=touched)
        self.previous, self.last = self.last, self.now
        self.now = observe(self.frame)
        done = self.ticks >= self.length or (goal and not self.match)
        after = potential(self.frame)
        reward = (GAMMA * after if not done and not goal else 0) - self.value
        self.value = after
        if self.skill and not self.succeeded and skill_success(self.skill, self.start, self.frame, touched):
            self.succeeded = True
            reward += .45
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
