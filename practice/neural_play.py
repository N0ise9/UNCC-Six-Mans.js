"""RocketSim experience for the eight-channel neural driver."""
from collections import Counter
from dataclasses import replace
from math import dist, hypot
from random import Random
from types import SimpleNamespace

import numpy as np

import neural_attack_starts
import neural_buildup
import neural_competition
import neural_contested
import neural_curriculum
import neural_drills
import neural_field_play
import neural_finishing
import neural_ground
import neural_joint
import neural_league
import neural_pressure
import neural_races
import neural_retention
from neural_reserve import conserve
import neural_pro_replay
import neural_sequences
import neural_tactics
import neural_transfer
from neural_branches import Review
from neural_cover import Cover
from neural_pursuit import Pursuit
from neural_variation import vary
from arena import Controls
from controller import Controller
from driver import Driver
from neural_coordination import (clear_lane, outlet, owns_ball, recovered_pad, recovery_pad,
                                 rotate_to, support_lane)
from neural_features import CHANNELS, ROUTES, History, labels, pass_role
from neural_intercept import intercepts
from neural_position import priority as challenge_priority
from neural_kickoff import kickoff_priority, kickoff_target
from neural_outcomes import FollowUp, under_pressure
from neural_trials import CoreAttempt, reset_skill
from policy import MATCH, PROMOTED, Model, Policy
from replay_prior import ReplayBook
from simulation import Simulation
from skills import fit

GAMMA = .995
STYLES = neural_league.STYLES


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
    value = .43 * shot + .54 * save
    # Most pass credit is reserved for the actual, uninterrupted reception.
    if (d * after.velocity[1] > -300 and dist(before.velocity, after.velocity) > 300
            and not threat(after, -d) and outlet(after)):
        # A square pass deliberately trades forward speed for a better angle.
        return value + .03 + .10 * max(0., min(1., change / 1800))
    return value + .10 * max(-1., min(1., change / 1800))


def support_quality(frame, teammate, role=None):
    """Rate available cover at a teammate's touch, once per play."""
    me = frame.me
    depth = (frame.ball[1] - me.pos[1]) * me.direction
    gap = dist(me.pos, frame.ball)
    if me.demolished or teammate.team != me.team or threat(frame, -me.direction):
        return 0.
    if role == "first":
        return 0.  # A teammate cutting in shouldn't penalize the ball carrier.
    if gap < 580 and dist(me.pos, teammate.pos) < 550:
        return -.09  # close enough to block the teammate's challenge
    if role == "last" and me.direction * frame.ball[1] < -2500:
        # Inside our own box, do not require the last car to be farther
        # behind the ball than the goal line. Protect the lane instead.
        if depth > 0 and abs(me.pos[0]) < 1200 and me.direction * me.pos[1] < -3600:
            return .06
        return 0.
    if role == "last":
        return .06 if depth > 850 and dist(me.pos, support_lane(frame, role)) < 1200 else 0.
    if role == "second":
        if (450 < depth < 2250 and gap < 3000 and abs(me.pos[0] - frame.ball[0]) > 650
                and clear_lane(frame, me.pos, .85)):
            return .07
        return 0.
    if 850 < depth < 3000 and gap < 3400 and abs(me.pos[0]) < 3000:
        return .06
    return 0.


def potential(frame, lane=None):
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
    if lane is not None:
        # Score the change in distance to the assigned lane, never a stream
        # of payments for parking there. Both seats can rotate during a play.
        approach = max(-1., 1 - dist(me.pos, lane) / 2000)
    elif gap <= nearest(team[1:]) + 150:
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
    if frames[live[0]].kickoff:
        live.sort(key=lambda i: kickoff_priority(frames[i].me, frames[i].ball))
        for rank, i in enumerate(live):
            roles[i] = "first" if rank == 0 else "last" if rank == len(live)-1 else "second"
        return roles
    race = intercepts(frames[live[0]])

    def priority(i):
        frame = frames[i]
        hit = race.get(frame.me.id)
        if hit is None or hit.car != frame.me:
            hit = intercepts(frame)[frame.me.id]
        # Beyond the forecast horizon the normal approach estimate still
        # gives a stable order. A clean carry beats a teammate cutting in.
        return challenge_priority(frame, frame.me, hit)

    first = min(live, key=priority)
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


def _lane(frame, role):
    if (not role or frame.me.demolished or not frame.me.grounded or frame.me.pos[2] > 60
            or frame.kickoff or threat(frame, -frame.me.direction)):
        return None
    if role in ("first", "last") and not owns_ball(frame):
        lane = neural_pressure.protection(frame, role)
        if lane is not None:
            return lane
    if role in ("second", "last"):
        return support_lane(frame, role)
    return None


def guidance(frame, role, target, tactic, lane=None):
    """Avoid reinforcing two simultaneous challenges or stationary copies."""
    me = frame.me
    if (role == "first" and owns_ball(frame) and frame.ball[1] * me.direction < 2400
            and frame.velocity[1] * me.direction > 150
            and not any(c.team != me.team and not c.demolished and dist(c.pos, frame.ball) < 1500
                        for c in frame.others)):
        # The scripted teacher may have yielded to the faster arriving car.
        # Keep the current carrier on the ball while there is room to advance.
        target = Controller().drive(frame, "control")
    elif lane is not None:
        target = rotate_to(frame, lane)
    elif role in ("second", "last") and tactic in ("challenge", "strike", "control"):
        # No safe ground lane on a wall or during an emergency. Don't teach
        # backing away from a save or blindly copying another challenge.
        return None
    if role != "first" and abs(target.throttle) < .33 and not target.boost and not target.jump:
        # A steering input at a near standstill is not a useful instruction.
        if hypot(*me.vel[:2]) < 100:
            return None
    return target


class _Seat:
    """A car owns its history and reward estimates even when its role changes."""
    def __init__(self, slot, frame, role, objective=None, match=None):
        self.slot = slot
        self.start = self.frame = frame
        self.history = History(objective, match)
        self.previous = self.last = self.now = self.history.observe(frame)
        self.follow = None
        self.role, self.lane = role, _lane(frame, role)
        self.value = potential(frame, self.lane)
        self.assessed_support = False
        self.assessed_cover = False
        self.carry_until = -1
        self.control_budget = self.waste_budget = .18
        self.challenge = None
        self.race_target = None
        self.pad_route = None
        self.recovered = False
        self.assessed_escape = False

    def advance(self, frame, terminal, role, command=None):
        self.frame = frame
        self.previous, self.last = self.last, self.now
        self.now = self.history.observe(frame, command)
        if self.history.fresh:
            self.last = self.previous = self.now
        self.role, self.lane = role, _lane(frame, role)
        after = potential(frame, self.lane) if not terminal else 0.
        reward = GAMMA * after - self.value
        self.value = after
        return reward

    def control(self, prior, command, tick, contested):
        frame = self.frame
        if (contested or prior.kickoff or prior.me.demolished or frame.me.demolished
                or threat(prior, -prior.me.direction) or threat(frame, -frame.me.direction)):
            self.carry_until = -1
            return 0.
        if not owns_ball(frame):
            self.carry_until = -1
        elif frame.touched:
            self.carry_until = tick + 9
        raw = neural_ground.resource_control(prior, frame, command, controlled=tick <= self.carry_until)
        credit = max(-self.waste_budget, min(self.control_budget, raw))
        self.control_budget -= max(0., credit)
        self.waste_budget -= max(0., -credit)
        return credit

    def pressure(self, tick):
        """Watch the real challenger's next action, independent of the teacher label."""
        frame = self.frame
        if (self.role != "first" or frame.kickoff or not frame.me.grounded
                or frame.me.demolished or threat(frame, -frame.me.direction)):
            return None
        plan = neural_pressure.plan(frame)
        if plan is not None and self.challenge is None and not self.assessed_escape:
            self.challenge = tick, plan.rival, frame.ball
            self.personal_touch = frame.touched or tick <= self.carry_until
            self.retained = 0
        return plan

    def escape_result(self, prior, tick, rival_hits, teammate_hit):
        """One bounded outcome per play. Never pay merely for choosing the suggested action."""
        start, rival, origin = self.challenge
        frame, d = self.frame, self.frame.me.direction
        # End the window on a pass, shot, contested touch or interruption.
        # An opponent's later stop of a shot is not a dribble turnover.
        if (teammate_hit or frame.kickoff or frame.me.demolished or tick - start > 15
                or (frame.touched and threat(frame, d) and not owns_ball(frame))
                or (threat(prior, d) and not owns_ball(prior))):
            self.challenge = None
            return 0.
        if rival_hits:
            self.challenge = None
            if rival_hits == (rival,) and not frame.touched and not owns_ball(frame):
                self.assessed_escape = True
                return -.08
            return 0.
        self.personal_touch |= frame.touched
        self.retained = self.retained + 1 if owns_ball(frame) else 0
        if (tick - start >= 6 and self.personal_touch and self.retained >= 3
                and dist(origin[:2], frame.ball[:2]) >= 220 and (frame.ball[1] - origin[1]) * d >= -100
                and frame.me.pos[2] <= 45 and abs(frame.ball[1]) < 4520 and not threat(frame, -d)):
            challenger = next((c for c in frame.others if c.id == rival), None)
            if challenger and not challenger.demolished and dist(challenger.pos, frame.ball) > 450:
                opening = sum((frame.ball[i] - challenger.pos[i]) * (frame.velocity[i] - challenger.vel[i])
                              for i in (0, 1))
                if opening > 0 and neural_pressure.plan(frame) is None:
                    self.assessed_escape = True
                    self.challenge = None
                    return .08
        return 0.


class Arena:
    """An independent field. Situation and match fields run a whole learning side."""
    def __init__(self, size, rng, lane='mixed'):
        self.lane = lane
        self.size, self.rng = size, rng
        self.sim = Simulation(rng.getrandbits(63), size)
        self.learner_count = size if lane in ("matches", "situations") else 1
        self.learners = []
        self.stats = Counter()
        self.setbacks = []
        self.confirmed = []
        self.buildup = False
        self.uncued = self.retry_actions = self.opening = None
        self.entry = None
        self.transfer = False
        self.match_focus = False
        self.review = None
        self.pursuit = None
        self.cover = None
        self.clock = None
        self.schedule = neural_drills.Schedule()
        self.cycle = neural_curriculum.Cycle()
        self.sparring = neural_competition.Sparring(size)
        self.ladder = None
        self.graded = self.routes = False
        self.field_inputs = False
        self.field_play = False
        self.budget = neural_retention.Schedule()
        self.retaining = False
        self.attempt = None
        self.finishing = False
        self.conversion = self.focus_attack = None
        self.finishes = []

    def reset(self, weights, scenes, opponents, levels, *, pro_cases=(), pro_case=None):
        rng = self.rng
        self.slot = rng.randrange(2 * self.size)
        self.team = self.slot % 2
        if self.learner_count > 1:
            self.slot = self.team  # full teams always run in simulator slot order
        self.skill = self.exercise = self.drill = None
        self.retaining = bool(levels.get("retention") and self.lane in ("matches", "situations")
                              and pro_case is None)
        self.finishing = self.retaining and bool(levels.get("finishing"))
        self.routes = bool(levels.get("routes"))
        self.field_inputs = bool(levels.get("field_play"))
        self.focus_attack = None
        self.attempt = None
        self.joint = None
        self.pro = None
        self.succeeded = False
        self.scores = (0, 0)
        self.ticks = 0
        self.length = 15 * 12
        self.match = False
        self.buildup = False
        self.transfer = bool(levels.get("transfer"))
        self.match_focus = bool(levels.get("match_focus"))
        if levels.get("match_review") and self.lane in ("matches", "situations"):
            if self.review is None:
                self.review = Review()
                self.pursuit = Pursuit()
                self.cover = Cover() if self.size > 1 else None
        else:
            self.review = None
            self.pursuit = None
            self.cover = None
        self.second_touch = False
        self.clock = None
        self.retry_actions = self.opening = None
        roll = rng.random()
        # Dedicated fields keep the 300-second games from taking over the
        # five-second drills. Small configurations approximate by duration.
        mixed = self.lane == "mixed"
        # Preserve a window for ordinary replay geometry even when both
        # the pro outcome bank and verified passing lessons are available.
        match_scenes = self.lane == "situations" and self.match_focus and bool(scenes)
        practicing = pro_case is None and (self.lane in ("fundamentals", "mechanics") or (mixed and roll < .78))
        self.adaptive = practicing and "curriculum" in levels
        paired = None
        # Only retry losses in ordinary, uncued situations. A retry is a
        # new episode, with a fresh policy history and a reactive opponent.
        technique = rematch = None
        if self.retaining and self.lane == "situations":
            take = self.sparring.take_retry if levels.get("sparring") else None
            technique, rematch = self.budget.choose(rng, take)
        elif self.lane == "situations" and pro_case is None and levels.get("sparring") is not None:
            rematch = self.sparring.pending
            self.sparring.pending = None
        retry = rematch is not None
        if retry:
            self.sim, self.clock, self.team = rematch
            self.slot = self.team
            self.length = 15 * 7
        elif technique:
            # Only the starting geometry changes. Leave the whole learning
            # side in slot order, with ordinary controls and no task inputs.
            self.focal = rng.randrange(self.size)
            reset_skill(self.sim, self.size, self.team + 2 * self.focal, technique,
                        rng, rng.uniform(.1, 1.), approaches=True)
            self.length = 15 * 5
        elif self.finishing and self.lane == "situations" and self.budget.focus_attack():
            self.focus_attack = neural_attack_starts.start(self, scenes, pro_cases, levels)
            self.buildup = True
            self.stats["gameplay_replays"] += int(self.focus_attack == "replay")
            self.length = 15 * rng.randint(9, 16)
        elif levels.get("gameplay") and self.lane == "situations" and pro_case is None:
            # Only take the opening geometry. Every car decides what happens
            # next, with the regular match rules, even on a professional play.
            if pro_cases and (not scenes or roll < .40):
                case = rng.choice(rng.choice(tuple(pro_cases.values())))
                self.sim.reset_scene(case.scene)
                self.stats["gameplay_replays"] += 1
            elif scenes:
                self.sim.reset_scene(rng.choice(scenes))
                self.stats["gameplay_replays"] += 1
            else:
                self.sim.reset(rng.choice(("attack", "defend", "midfield")))
                self.stats["gameplay_fallback"] += 1
            self.length = 15 * rng.randint(9, 16)
        elif pro_case is not None or (self.lane == "situations" and pro_cases and .63 <= roll < .71):
            # The pro's future and inputs are never part of the observation.
            case = pro_case if pro_case is not None else rng.choice(rng.choice(tuple(pro_cases.values())))
            self.slot, self.team = case.slot, case.slot % 2
            self.sim.reset_scene(case.scene)
            self.pro = neural_pro_replay.Outcome(case)
            self.length = neural_pro_replay.HORIZON
        elif practicing:
            paired = self.cycle.start(self, levels)
        elif self.lane == "matches" or (mixed and roll >= .994):
            self.sim.reset("kickoff")
            self.match = True
            self.length = 15 * 300
        elif self.lane == "situations" and roll < .12 and levels.get("save_focus") and self._save_start():
            self.opening = "reachable_save"
            self.length = 15 * 7
            self.stats[f"focus_{self.size}_save_starts"] += 1
        elif self.lane == "situations" and roll < .15:
            neural_contested.reset(self.sim, self.size, self.slot, rng)
            self.second_touch = self.size in (2, 3) and bool(levels.get("second_touch"))
            self.length = 15 * 5
        elif self.lane == "situations" and roll < .39:
            # No drill cue. Every position is driven by the normal match
            # policy, including the carrier, outlet and covering teammate.
            level = levels.get(f"build_{self.size}", 0.)
            level = rng.random() if rng.random() < .12 else max(0., min(1., level + rng.uniform(-.1, .1)))
            setup = (neural_buildup.reset_team if self.size > 1 and rng.random() < 2/3
                     else neural_buildup.reset)
            setup(self.sim, self.size, self.team, rng, level)
            self.buildup = True
        elif self.transfer and self.lane == "situations" and .39 <= roll < .54:
            # Start on the floor, then play the situation out with ordinary
            # teams, match observations and scoring. No required technique.
            self.opening = neural_transfer.opening(self, levels)
            self.length = 15 * 8
        elif self.transfer and self.lane == "situations" and .54 <= roll < .63:
            slot = self.team + 2 * rng.randrange(self.size)
            neural_races.reset(self.sim, self.size, slot, rng, high=rng.random() < .55)
            self.opening = "race"
            self.length = 15 * 7
        elif self.lane == "situations" and .8 <= roll < .9:
            neural_contested.attack(self.sim, self.size, self.slot, rng)
            self.length = 15 * 6
        elif self.lane == "situations" and self.size > 1 and (
                (.71 <= roll < .8 and not match_scenes)
                or .9 <= roll < (.99 if levels.get("retained_team_passes") else .96)):
            # Every teammate acts with the same frozen learning policy. Use
            # the actual receiving car at completion, never a scripted touch.
            self.sender = rng.randrange(self.size)
            slot = self.team + 2 * self.sender
            difficulty = neural_joint.difficulty(self.size, levels, rng)
            self.joint = neural_tactics.reset(self.sim, self.size, slot, "pass_play", rng,
                                              difficulty, joint=True)
            if self.transfer:
                vary(self.sim, slot, "joint_pass", Random(rng.getrandbits(63)), self.joint)
            self.length = 15 * 5
        elif scenes and (roll < .955 if mixed else roll < .8):
            self.sim.reset_scene(rng.choice(scenes))
            if match_scenes:
                self.stats[f"scene_{self.size}_starts"] += 1
        else:
            self.sim.reset(rng.choice(("attack", "defend", "midfield", "kickoff")))
            self.length = 15 * 15
        self.teacher = ScriptedTeam("current", weights=weights)
        if not paired and self.learner_count < self.size:
            self.allies = (rng.choice(opponents)() if opponents and rng.random() < .35
                           else ScriptedTeam("current", weights=weights))
        if paired:
            self.opposition = None
            self.rivals, self.allies = paired
        elif self.lane in ("matches", "situations") and not self.joint:
            labels = weights.get("league", ())
            if len(labels) != len(opponents):
                labels = ["recent"] * len(opponents)
            self.opposition, index = neural_league.select(rng, self.size, labels, levels, match=self.match)
            if self.opposition == "mixed":
                self.rivals = neural_league.MixedTeam(rng, self.size, ScriptedTeam, opponents)
            else:
                self.rivals = (ScriptedTeam(self.opposition, weights=weights) if index is None
                               else opponents[index]())
        else:
            self.opposition = None
            self.rivals = (rng.choice(opponents)() if opponents and rng.random() < .35 else
                           ScriptedTeam(rng.choice(STYLES), weights=weights))
        self.uncued = neural_transfer.choose(self, levels) if self.pro is None else None
        if (self.transfer or technique) and not self.match and not practicing and not retry:
            self.clock = rng.uniform(16., 300.)
        if self.lane in ("matches", "situations"):
            folder = levels.get("sparring") if not (self.joint or self.pro or technique) else None
            self.sparring.begin(self, folder, retry=retry, retention=self.retaining)
            if self.sparring.rival is not None or technique or retry:
                # Exclude special starts and external fixtures from league scores.
                self.opposition = None
        self.finishing = self.finishing and not technique and not retry
        self.field_play = self.finishing and bool(levels.get("field_play"))
        self.graded = (self.finishing and not self.match and self.sparring.rival is not None
                       and "ladder" in levels)
        if self.graded:
            if self.ladder is None:
                from neural_ladder import Ladder
                self.ladder = Ladder(self.size, counts=levels["ladder"])
            self.sparring.rival = self.ladder.begin(self.sparring.rival, self)
        self.new_play(self.joint)
        if technique:
            self.attempt = CoreAttempt(technique, self.learners[self.focal].frame, strict=True)

    def _save_start(self):
        # Experimental opening only; ordinary rewards, teammate behavior and
        # qualification are unchanged. A rejected setup falls back normally.
        from neural_save_focus import reset
        slot = self.team + 2 * self.rng.randrange(self.size)
        return reset(self.sim, self.size, slot, self.rng)

    def new_play(self, joint=None, *, after_goal=False):
        if self.review:
            self.review.pending = False
            self.pursuit.pending = False
            if self.cover:
                self.cover.reset()
        self.joint = joint
        self.passing = neural_joint.Pass(joint) if joint else None
        self.attack = (neural_sequences.Attack(self.size)
                       if not joint and self.lane in ("matches", "situations") else None)
        self.conversion = neural_finishing.Conversion(self.size) if self.finishing else None
        self.sequence = neural_field_play.Sequence(self.size) if self.field_play and self.attack else None
        self.first = self.first_target = True
        ours = range(self.team, 2 * self.size, 2)
        self.rival_slots = range(1 - self.team, 2 * self.size, 2)
        self.ally_slots = [i for i in ours if i != self.slot] if self.learner_count == 1 else []
        slots = [self.slot] if self.learner_count == 1 else ours
        frames = [self.read(i) for i in slots]
        profiles = {seat.slot: seat.history.match for seat in self.learners} if after_goal else {}
        self.learners = [_Seat(i, frame, role,
                                None if self.uncued else pass_role(joint, i) if joint else self.skill or self.exercise,
                                profiles.get(i))
                         for i, frame, role in zip(slots, frames, rotation(frames), strict=True)]
        self.moves = (neural_transfer.Moves(self.size, self.match)
                      if self.transfer and self.attack else None)
        self.best_gap = self.initial_gap = max(180., dist(self.frame.me.pos, self.frame.ball))
        self.trial = CoreAttempt(self.skill, self.frame) if self.skill else None
        self.drill_balance = 0.
        self.touch_budget = .65
        self.risk_budget = .32

    @property
    def frame(self):
        return self.learners[0].frame if self.learners else None

    @property
    def value(self):
        return self.learners[0].value

    def read(self, i):
        remaining = (self.length - self.ticks) / 15 if self.clock is None else self.clock - self.ticks / 15
        frame = self.sim.neural_frame(i, remaining)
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
        # Mechanic lessons come from sequences verified by the same task.
        # A generic challenge or shot teacher can conflict with that task.
        if self.pro:
            return teachers
        if self.joint:
            for i, target in self.passing.guidance(before):
                teachers[i] = labels(target)
            i = self.passing.receiver
            if (i is not None and not self.passing.broken and self.passing.shooter is None
                    and teachers[i] == [-1] * len(CHANNELS) and owns_ball(before[i])):
                opening = neural_sequences.guidance(before[i], "first")
                if opening is not None:
                    teachers[i] = labels(opening)
            return teachers
        if self.exercise or self.skill:
            return teachers
        scripted = None
        for i, (seat, frame) in enumerate(zip(self.learners, before, strict=True)):
            seat.race_target = None
            seat.pad_route = None
            if frame.me.demolished or (self.attempt and not self.attempt.closed and i == self.focal):
                continue
            target = kickoff_target(frame, seat.start, frame.time - seat.start.time) if frame.kickoff else None
            if target is None:
                if not frame.me.grounded:
                    continue
                if self.routes:
                    # Avoid teaching a simultaneous generic drive straight
                    # through a different lane. Never change the sampled action.
                    p = seat.now[ROUTES]
                    if p[5] < 0 or p[11] < 0:
                        big = p[11] < 0
                        offset = 6 if big else 0
                        teachers[i] = labels(dict(throttle=1., steer=float(p[offset + 2])))
                        self.stats["route_big" if big else "route_small"] += 1
                        continue
                if self.moves and roles[i] == "first" and seat.lane is None and not frame.kickoff:
                    race = neural_races.advice(frame)
                    if race is not None:
                        seat.race_target = race
                        teachers[i] = labels(race)
                        continue
                if scripted is None:
                    scripted = self.teacher(before, self.first_target)
                    self.first_target = False
                target = scripted[i]
                plan = seat.pressure(self.ticks)
                if plan is not None:
                    # Mask ambiguous escapes instead of imitating a default
                    # challenge into a defender with no clearly safer route.
                    if not plan.safe or plan.gain < .1:
                        continue
                    # The escape search only compares these three controls.
                    # Its missing axes and buttons are not deliberate releases.
                    teachers[i] = labels(dict(throttle=plan.throttle, steer=plan.steer, boost=plan.boost))
                    continue
                if self.attack is not None and seat.lane is None:
                    opening = neural_sequences.guidance(frame, roles[i])
                    if opening is not None:
                        teachers[i] = labels(opening)
                        continue
                if self.attack is not None and seat.lane is not None and roles[i] in ("second", "last"):
                    outlet_run = neural_sequences.outlet_run(frame, roles[i])
                    # Never supersede a predicted threat's covering assignment.
                    if outlet_run is not None and seat.lane == support_lane(frame, roles[i]):
                        teachers[i] = labels(outlet_run)
                        continue
                if self.learner_count > 1 or seat.lane is not None:
                    tactic = self.teacher.drivers[frame.me.id].action
                    if (roles[i] == "first" and seat.lane is None and tactic in ("support", "shadow", "cover")
                            and not frame.kickoff and not threat(frame, -frame.me.direction)):
                        self.stats["position_reads"] += 1
                        lead = neural_races.free_intercept(frame)
                        if lead is not None:
                            teachers[i] = labels(lead)
                            self.stats["position_redirects"] += 1
                            continue
                    target = guidance(frame, roles[i], target, tactic, seat.lane)
                if (self.match_focus and self.attack is not None and target is not None
                        and seat.lane is not None and roles[i] in ("second", "last") and frame.me.boost < 24):
                    route = recovery_pad(frame, seat.lane)
                    if route and seat.lane == support_lane(frame, roles[i]):
                        # Only the steering label changes. The lane, speed,
                        # pass reception and protection assignments take precedence.
                        pad, steer = route
                        target = replace(target, steer=steer)
                        seat.pad_route = pad, seat.lane
                        self.stats[f"pad_{self.size}_guided"] += 1
            if target is not None:
                teachers[i] = labels({key: getattr(target, key) for key in CHANNELS})
                if self.moves and neural_transfer.high_play(frame, roles[i]):
                    # The ordinary drive teacher has no evidence that the
                    # player should stay down. Let match returns and verified
                    # trajectories decide whether to launch or take the wall.
                    teachers[i] = [-1] * len(CHANNELS)
        return teachers

    def _cooperate(self, before, roles, rewards, rival_hit=None):
        # Check a teammate's challenge against the *preceding* support
        # positions. Attack is the single scorer for pass completions.
        hits = [i for i, seat in enumerate(self.learners) if seat.frame.touched]
        if rival_hit is None:
            rival_hit = any(self.sim.frame(i).touched for i in self.rival_slots)
        if rival_hit:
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
                # A simultaneous double commit used to escape the ordinary
                # crowding check. Exclude kickoffs, 50s and emergency saves.
                if not rival_hit and not before[0].kickoff and not threat(before[0], -before[0].me.direction):
                    for i in hits:
                        seat = self.learners[i]
                        if roles[i] in ("second", "last") and not seat.assessed_support:
                            rewards[i] -= .09
                            seat.assessed_support = True
            return
        hitter = hits[0]
        for i, seat in enumerate(self.learners):
            if i != hitter and not seat.assessed_support and not before[i].kickoff:
                bonus = support_quality(before[i], before[hitter].me, roles[i])
                rewards[i] += bonus
                seat.assessed_support = bool(bonus)

    def _drill(self, before, done):
        if self.succeeded:
            return 0.
        reward = 0.
        if (self.skill in ("ground", "wall", "aerial", "kickoff") and not self.frame.me.demolished
                and (self.trial.adjusted or self.trial.launched or self.trial.accelerated)):
            # Measure against the previous location to exclude waiting.
            gap = max(180., dist(self.frame.me.pos, self.frame.ball))
            approach = dist(before.me.pos, before.ball) - dist(self.frame.me.pos, before.ball)
            improved = max(0., min(approach, self.best_gap - gap))
            reward += .17 * improved / self.initial_gap
            self.best_gap = min(self.best_gap, gap)
        if self.trial.success:
            self.succeeded = True
            reward += .9
            if self.skill in ("aerial", "wall"):
                reward += min(.25, touch_quality(before, self.frame))
        elif done:
            reward -= .18
        return reward

    def _practice_reward(self, reward, done):
        # Convert previous shaping to this tick's units. Even a late failure
        # must repay early bonuses under the same discount used by PPO.
        if not done:
            self.drill_balance = (self.drill_balance + reward) / GAMMA
        elif not self.succeeded:
            # Keep useful progress better than no progress, without making
            # a lucrative first stage worth repeating instead of finishing.
            progress = max(0., self.drill_balance + reward)
            loss = max(.02, .12 - .30 * progress)
            reward = min(reward, -self.drill_balance - loss)
        return reward

    def act_team(self, commands):
        self.setbacks.clear()
        self.confirmed.clear()
        self.entry = None
        if len(commands) != self.learner_count:
            raise ValueError("Provide one action for every learning car")
        before = [seat.frame for seat in self.learners]
        roles = [seat.role for seat in self.learners]
        teachers = self._targets(before, roles)
        if self.conversion:
            self.conversion.remember(self.learners, commands)
        if self.match:
            # Report sampled actions separately from simulated demonstrations.
            # These are decision frames, never extra rewards or drill wins.
            key = f"race_{self.size}_"
            for seat, cmd, target in zip(self.learners, commands, teachers, strict=True):
                frame = seat.frame
                if frame.kickoff or frame.me.demolished:
                    continue
                if self.review and conserve(frame, seat.role, cmd):
                    target[6] = 0
                    self.stats["reserve_decisions"] += 1
                self.stats[key + "decisions"] += 1
                self.stats[key + "fuel"] += int(frame.me.boost > 0)
                self.stats[key + "boosting"] += int(cmd.boost and frame.me.boost > 0)
                if hypot(*frame.me.vel) > 2000 and self.sim._cars[seat.slot].get_state().is_supersonic:
                    self.stats[key + "supersonic"] += 1
                if seat.race_target:
                    if seat.race_target.get("jump"):
                        self.stats[key + "takeoffs"] += 1
                        self.stats[key + "jumped"] += int(cmd.jump)
                    elif seat.race_target.get("boost"):
                        self.stats[key + "runUps"] += 1
                        self.stats[key + "accelerated"] += int(cmd.boost)
        controls = [None] * (2 * self.size)
        for seat, command in zip(self.learners, commands, strict=True):
            controls[seat.slot] = command
        if self.ally_slots:
            allies = self.allies([self.read(i) for i in self.ally_slots], self.first)
            for i, command in zip(self.ally_slots, allies, strict=True):
                controls[i] = command
        rivals = self.sparring.play(self, [self.read(i) for i in self.rival_slots])
        for i, command in zip(self.rival_slots, rivals, strict=True):
            controls[i] = command
        self.first = False
        if self.exercise and self.drill.override:
            self.drill.override(self.sim, controls, self.ticks)
        if self.adaptive:
            self.cycle.action(self.ticks, controls[self.slot])
        if (self.review and not self.review.pending and not self.joint and not self.pro and not self.attempt
                and self.ticks % 3 == 0 and "first" in roles):
            seat = self.learners[roles.index("first")]
            if seat.lane is None and not seat.history.fresh and seat.history.jump <= 0:
                self.review.begin(self.sim, seat, self.stats)
                if not self.review.pending:
                    self.pursuit.begin(self.sim, seat, self.stats)
        cover = self.cover if not (self.joint or self.pro or self.attempt) else None
        if cover:
            cover.begin(self.sim, self.learners)
        goal = self.sim.step_neural(*controls)
        self.ticks += 1
        done = self.ticks >= self.length or (goal and not self.match)
        if self.review:
            self.review.observe(self.sim, controls, done or goal, self.stats, threat)
            self.pursuit.observe(self.sim, controls, done or goal, self.stats, threat)
        if cover:
            cover.observe(self.sim, controls, self.team, goal, self.stats)
        after = [self.read(seat.slot) for seat in self.learners]
        if self.exercise:
            drill_reward, success = self.drill.step(self.sim, before[0], after[0], commands[0], done)
            self.succeeded |= bool(success)
            # Terminate before computing potentials. A later goal mustn't
            # outweigh a failed catch, wasted boost or intercepted pass.
            if self.drill.finished:
                done = True
        if self.joint:
            pass_rewards, done = self.passing.step(self.sim, before, after, commands, done)
            if self.passing.receiver is not None and not self.passing.ticks and not goal:
                self.length = self.ticks + neural_joint.FOLLOW_TICKS
                done = False
        if self.trial:
            self.trial.observe(self.sim, self.slot, commands[0])
            done |= self.trial.closed
        follow = not (self.exercise or self.joint or self.skill)
        free_play = not goal and follow
        rival_hits = () if not follow else tuple(
            r.me.id for i in self.rival_slots if (r := self.sim.frame(i)).touched)
        contacts = sum(frame.touched for frame in after)
        if follow and self.ally_slots:
            contacts += sum(self.sim.frame(i).touched for i in self.ally_slots)
        if self.field_inputs:
            # Outcomes go only to post-rollout supervision. Never append them
            # to the policy observation or count a kickoff as an open race.
            self.field_contacts = [
                -1 if not self.field_play or old.kickoff or old.me.demolished else
                4 if contacts + len(rival_hits) > 1 else
                3 if rival_hits else 1 if new.touched else 2 if contacts else
                -1 if done or goal or new.me.demolished else 0
                for old, new in zip(before, after, strict=True)]
        goal_diff = 0
        if goal:
            scored = self.sim.frame(self.slot).scores
            goal_diff = scored[self.team] - scored[1 - self.team]
        rewards = []
        # Keep the spawn roles until first contact, even if support moves
        # closer. Training still scores the learner's own sampled actions.
        next_roles = roles if before[0].kickoff and after[0].kickoff else rotation(after)
        transitions = zip(self.learners, before, after, next_roles, commands, strict=True)
        for seat, prior, frame, role, command in transitions:
            reward = seat.advance(frame, done or goal, role, controls[seat.slot])
            if self.exercise or self.joint or self.skill:
                # The match potential favours going straight at the ball,
                # even during a catch, recovery, fake or pad route.
                reward = 0.
            teammate_hit = contacts > int(frame.touched)
            if free_play:
                if seat.challenge is not None:
                    reward += seat.escape_result(prior, self.ticks, rival_hits, teammate_hit)
                reward += seat.control(prior, command, self.ticks, bool(rival_hits) or teammate_hit)
                if (seat.pad_route and not seat.recovered and not contacts and not rival_hits
                        and not command.jump and role in ("second", "last") and seat.lane is not None
                        and recovered_pad(prior, frame, *seat.pad_route)
                        and seat.lane == support_lane(frame, role)):
                    # One small outcome per seat until the next kickoff.
                    seat.recovered = True
                    reward += .018
                    self.stats[f"pad_{self.size}_recovered"] += 1
            if seat.frame.touched and follow:
                # Share one per-play budget. Never attribute a teammate's
                # individual shot or save to the other cars.
                value = min(self.touch_budget, touch_quality(prior, seat.frame))
                if rival_hits or teammate_hit:
                    # A simultaneous contact does not identify who created
                    # the shot or save. Keep shared outcomes and risk costs.
                    value = min(0., value)
                self.touch_budget -= max(0., value)
                reward += value
            if follow:
                if seat.follow is not None:
                    outcome = seat.follow.advance(frame, self.ticks, teammate_hit, bool(rival_hits),
                                                  goal_diff, done, threat)
                    if outcome is not None:
                        name, credit = outcome
                        self.stats["outcome_" + name] += 1
                        if name == "second_touch":
                            self.stats[f"focus_{self.size}_second_touch_completed"] += 1
                        if (self.lane in ("matches", "situations") and not self.joint
                                and name in ("turnover", "danger", "conceded")):
                            self.setbacks.append((len(rewards), self.ticks - seat.follow.start))
                        # Separate budgets prevent repeated touches farming
                        # unlimited credit or drowning out the match result.
                        credit = max(-self.risk_budget, min(self.touch_budget, credit))
                        self.touch_budget -= max(0., credit)
                        self.risk_budget -= max(0., -credit)
                        reward += credit
                        seat.follow = None
                elif (frame.touched and not (goal or done or teammate_hit or rival_hits)
                      and not frame.me.demolished and not (self.skill and self.succeeded)):
                    focus = self.second_touch and under_pressure(prior)
                    if focus:
                        self.stats[f"focus_{self.size}_second_touch_started"] += 1
                    seat.follow = FollowUp(prior, frame, self.ticks, threat, second_touch=focus)
            rewards.append(reward)
        if self.attack is not None:
            self.attack.step(self.ticks, before, after, commands, bool(rival_hits), goal_diff, rewards, threat)
            if self.conversion:
                self.conversion.step(self.ticks, before, after, bool(rival_hits), goal_diff,
                                     self.attack, rewards, self.finishes)
                if self.focus_attack and done:
                    self.conversion.record(self.stats, self.focus_attack, self.attack)
                if self.sequence:
                    self.sequence.step(self.ticks, before, after, commands, roles, bool(rival_hits),
                                       goal_diff, self.attack, self.conversion.shot, rewards, self.stats, threat)
            if self.moves:
                self.moves.step(self.ticks, before, after, commands, roles, bool(rival_hits), goal_diff,
                                rewards, self.stats, threat)
                self.entry, self.moves.confirmed = self.moves.confirmed, None
            self.confirmed.extend(self.attack.confirmed)
            if done and self.buildup:
                self.attack.record(self.stats)
        if self.learner_count > 1:
            self.stats["team_steps"] += self.learner_count
            if self.joint:
                for i, credit in enumerate(pass_rewards):
                    rewards[i] += credit
                if done:
                    self.passing.record(self.stats)
            elif not goal:
                self._cooperate(before, roles, rewards, bool(rival_hits))
        elif self.exercise:
            # Only the exercise can pay for this sequence.
            rewards[0] += drill_reward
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
        if self.exercise or self.skill:
            rewards[0] = self._practice_reward(rewards[0], done)
        if self.retaining:
            self._retain(commands, rewards, done)
        shared = 0
        if goal:
            scores = self.sim.frame(self.slot).scores
            self.scores = tuple(a + b for a, b in zip(self.scores, scores))
            if self.exercise or self.joint or self.skill:
                shared -= .25 * scores[1 - self.team]
            else:
                shared += 3 * (scores[self.team] - scores[1 - self.team])
            if not done:
                self.sim.reset("kickoff")
                self.new_play(after_goal=True)
        if self.pro:
            frames = [self.read(i) for i in range(self.size * 2)]
            actor = next(i for i, seat in enumerate(self.learners) if seat.slot == self.slot)
            self.succeeded = self.pro.observe(frames, commands[actor], goal_diff)
            # Only verified outcome chains score on these starts, not a first
            # touch, generic approach shaping, or a teammate's unrelated goal.
            rewards = [0.] * self.learner_count
            # Give a small learning signal for sustained, active control
            # short of the full chain; never count it as a success.
            shared = (1. if self.succeeded else .10 if self.pro.stage and
                      self.pro.streak >= 4 and not self.pro.lost and not goal else 0.) if done else 0.
            if done:
                key = f"pro_{self.size}_{self.pro.case.kind}_"
                for prefix in (key, key + self.pro.case.scene["source"] + "_"):
                    self.stats[prefix + "attempts"] += 1
                    self.stats[prefix + "stage"] += int(self.pro.stage)
                    self.stats[prefix + "completed"] += int(self.succeeded)
        if done:
            if self.sparring.rival is not None:
                self.sparring.finish(self, handicapped=self.graded and self.ladder.finish(self))
            if self.opposition and not self.buildup and not self.opening and (self.match or goal):
                neural_league.record(self.stats, self.size, self.opposition,
                                     self.scores[self.team] - self.scores[1-self.team], match=self.match)
            if self.opening:
                key = f"transfer_{self.size}_"
                self.stats[key + "situations"] += 1
                self.stats[key + "beneficial"] += int(goal_diff > 0 or (goal_diff == 0 and
                    (self.moves.useful or bool(self.attack.stages & {"advanced", "shots", "assisted"}))))
            if self.match:
                diff = self.scores[self.team] - self.scores[1-self.team]
                shared += 4 * ((diff > 0) - (diff < 0))
            self.stats["episodes"] += 1
            if self.adaptive:
                self.cycle.finish(self)
            if self.uncued is not None:
                self.retry_actions = neural_transfer.finish(self)
            fresh = not self.adaptive or not (self.cycle.retry or self.cycle.review)
            if self.exercise and fresh:
                neural_drills.record(self.stats, self.exercise, self.size, self.succeeded, self.drill)
            if self.skill and fresh:
                self.stats[self.skill] += 1
                self.stats[self.skill + "_won"] += int(self.succeeded)
        return [reward + shared for reward in rewards], done, teachers

    def _retain(self, commands, rewards, done):
        """Score one car's own execution. Keep playing out the consequences."""
        trial = self.attempt
        retry = self.sparring.retry
        if trial:
            key = "retention_" + trial.skill + "_"
            self.stats[key + "decisions"] += self.learner_count
            if not trial.closed:
                i = self.focal
                trial.observe(self.sim, self.learners[i].slot, commands[i])
                if trial.success:
                    rewards[i] += .65
                elif (trial.closed or done) and trial.skill == "recovery":
                    # Missing the landing matters. Losing an aerial race can
                    # instead call for conceding the challenge and defending.
                    rewards[i] -= .15
            if done:
                self.stats[key + "attempts"] += 1
                self.stats[key + "successes"] += int(trial.success)
        else:
            self.stats["retention_retries" if retry else "retention_gameplay"] += self.learner_count
            if retry and done:
                self.stats["retention_attempts"] += 1
                self.stats["retention_held"] += int(not self.sim.frame(self.slot).scores[1-self.team])
        if done and not self.match:
            self.budget.finish(self.ticks, trial.skill if trial else None, retry, bool(self.focus_attack))
