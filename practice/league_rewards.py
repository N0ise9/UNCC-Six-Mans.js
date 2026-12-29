"""Autonomous league reward accounting. One row per car per 15 Hz decision."""
import torch

from gpu_contested_rewards import _lane
from gpu_match import HZ
from league_contact import PlayCredit
from league_attack import Attack
from league_contests import Contests
from league_mechanics import Mechanics
from league_passing import Passing
from league_rotation import Rotation
from match_priorities import CONCEDE, OPPONENT, RESULT


GOAL = 6.
OFFENSE = ("shot", "forcedSave", "beat", "pass", "assist", "rebound", "pressure", "chance")
# Stable order on the GPU, in checkpoints and on the Brain wire.
KEYS = ("team", "touch", "boost", "speed", "demo", "pickup", "movement",
        "mechanic", "wrongSide", "rotation", "spacing", "challenge", "fifty",
        "possession", "save", "ownGoal", "bonus") + OFFENSE


class Reward:
    def __init__(self, f):
        self.size = f.c//2
        self.direction = f.ball.new_tensor([1., -1.])
        self.control = torch.zeros_like(f.touched, dtype=torch.int32)
        self.owner = torch.zeros_like(f.scores, dtype=torch.bool)
        self.incoming = torch.zeros_like(self.owner)
        self.paid = torch.zeros_like(f.scores)
        self.fault = torch.zeros_like(self.control)
        self.block = torch.zeros_like(self.control)
        self.plays = PlayCredit(f)
        self.contests = Contests(f)
        self.rotation = Rotation(f)
        self.mechanics = Mechanics(f)
        self.attack = Attack(f)
        self.passing = Passing(f)

    def reset(self):
        # Discard CUDA graph warmup, never reset at optimizer boundaries.
        for buf in (self.control, self.owner, self.incoming, self.paid, self.fault, self.block):
            buf.zero_()
        for module in (self.plays, self.contests, self.rotation, self.mechanics, self.attack, self.passing):
            module.reset()

    def seats(self, team):
        return team.repeat_interleave(self.size, -1)

    def possession(self, f, restart, active, danger):
        # Only the last uncontested touching car can prove possession. A
        # teammate cannot finish the three-decision test for another car.
        gap = (f.cars[..., :3]-f.ball[:, None, :3]).norm(dim=-1)
        speed = (f.cars[..., 3:6]-f.ball[:, None, 3:6]).norm(dim=-1)
        near = (gap <= 290.) & (speed <= 750.) & ~f.cars[..., 18].bool()
        touched = f.touched.bool()
        contest = (near | touched).view(f.n, 2, self.size).any(-1).all(-1, keepdim=True)
        hits = touched.sum(-1, keepdim=True)
        same = torch.where(hits == 0, self.control > 0, touched & (hits == 1))
        keep = near & same & active & self.seats(danger >= 0) & ~contest
        self.control.add_(1).mul_(keep)
        self.held = (self.control.view(f.n, 2, self.size) >= 3).any(-1)
        takeover = self.held & ~self.owner
        self.owner.logical_or_(takeover).logical_and_(~(takeover.flip(-1) | restart[:, None]))
        # Sustained control ramps over two seconds. A drop and recatch, or
        # passing back and forth, cannot refill a team's budget.
        self.paid.masked_fill_(takeover.any(-1, keepdim=True) | restart[:, None], 0.)
        # Stopping with the ball is allowed. Neither team accrues points
        # over time simply because the last toucher parked next to it.
        car_v, ball_v = f.cars[..., 3:6], f.ball[:, None, 3:6]
        moving = ((ball_v.norm(dim=-1) >= 100.) & (car_v.norm(dim=-1) >= 100.)
                  & ((ball_v*car_v).sum(-1) > 0.))
        rate = (self.control-3).clamp(0, 2*HZ)*(.015/(2*HZ*HZ))*moving
        earned = torch.minimum(rate, self.seats((.12-self.paid).relu()))
        total = earned.view(f.n, 2, self.size).sum(-1)
        self.paid.add_(total)
        return takeover, earned-self.seats(total.flip(-1))

    def defense(self, f, x, already_incoming, danger, goals, restart):
        # An own goal needs a unique responsible touch that PUT a previously
        # safe ball on net. A failed save of an incoming shot is a concession
        # only. A touch by someone else ends attribution. A follow-through
        # by the same player neither erases fault nor extends its deadline.
        touch = f.touched.bool()
        hits = touch.sum(-1, keepdim=True)
        impulse = (f.ball[:, 3:6]-6000.*x[:, 0, 18:21]).norm(dim=-1, keepdim=True)
        incoming = self.seats(danger < 0)
        caused = (touch & (hits == 1) & (impulse > 56.) & ~already_incoming
                  & incoming & ~x[:, :1, 13].bool())
        self_created = (self.fault > 0) & already_incoming
        other_touch = (hits > 0) & (~touch | (hits != 1))
        self.fault.sub_(1).clamp_min_(0).masked_fill_(other_touch, 0).masked_fill_(caused, 3*HZ)
        own_goal = -.60*((self.fault > 0) & self.seats(goals.flip(-1)))
        self.fault.mul_(incoming & ~restart[:, None])
        return self_created, own_goal

    def saves(self, f, before, danger, restart):
        # The defender must actually remove a goal path. Six clear decisions
        # including the block confirm it. Rebounds, goals and an intervening
        # opponent touch cancel pending credit.
        rival = f.touched.bool().view(f.n, 2, self.size).any(-1).flip(-1)
        clear = self.seats((danger >= 0) & ~rival) & ~restart[:, None]
        removed = self.seats(before < 0) & (self.plays.quality > 0)
        self.block.add_((self.block > 0).int()).masked_fill_(removed, 1).mul_(clear)
        saved = self.block == 6
        self.block.masked_fill_(saved, 0)
        return .30*saved

    def paths(self, ball):
        # Only a shot inside 2.5 s can earn shot or save credit. Slowing it
        # without taking it off target is not a clearance. Use the limiting
        # horizontal travel under the same .03 drag as the field forecast
        # for the defensive veto, without paying for distant attacking rolls.
        directed = _lane(ball, self.direction, min_speed=1., horizon=1./.03)
        imminent = (ball[:, 1:2]+2.5*ball[:, 4:5])*self.direction > 5120.
        return directed & imminent, directed

    def step(self, f, delta, winner, restart, kickoff, x, controls=None, *,
             late_pitch=None, first_dodge=None):
        # Compare both velocities at the same position. Crossing a forecast
        # boundary cannot turn a graze into a shot or a save.
        stopped = restart | kickoff
        self.threat, directed = self.paths(f.ball)
        coast = f.ball.clone()
        coast[:, 3:6] = 6000.*x[:, 0, 18:21]
        previous, prior_line = self.paths(coast)
        before = previous.float()-previous.flip(-1).float()
        # The real previous frame also matters near the crossbar. Moving
        # the old velocity to the new position can appear to create a shot.
        # Also honor the driver's pre-action forecast, which can see a
        # sidewall rebound that the direct goal lane does not include.
        already_incoming = self.seats(self.incoming | prior_line.flip(-1)) | x[..., 27].bool()
        goals = delta.bool()
        threat = torch.where(stopped[:, None], goals, self.threat).float()
        against = torch.where(stopped[:, None], goals, directed).flip(-1)
        danger = threat-against.float()
        self.incoming.copy_(against & ~stopped[:, None])
        paused = stopped | x[:, 0, 13].bool()
        active = ~(paused[:, None] | f.cars[..., 18].bool())
        takeover, possession = self.possession(f, restart, active, danger)
        shared = (GOAL*delta - CONCEDE*delta.flip(-1) + RESULT*winner
                  - OPPONENT*takeover.flip(-1))
        self_created, own_goal = self.defense(f, x, already_incoming, danger, goals, restart)
        self.impact, self.preparation, self.speed = self.plays.step(
            x, f, before, danger, paused, self.control == 3, goals, self_created)
        save = self.saves(f, before, danger, restart)
        events = getattr(f, "events", None)
        if events is None:  # Recorded CPU fixtures without physics event data.
            events = f.cars.new_zeros(f.n, f.c, 7)
        given, taken, bump, picked = events[..., :4].unbind(-1)
        collision = (given+bump) > 0
        demo = .05*(given-taken)
        pickup = .00005*picked.clamp(0., 60.)*active
        if controls is None:
            controls = f.cars.new_zeros(f.n, f.c, 8)
        travel, skill, factor = self.mechanics.step(x, f, controls, active, collision, self.plays.quality,
                                                   late_pitch=late_pitch, first_dodge=first_dodge)
        incoming = self.seats(against)
        unsafe = incoming | (already_incoming & (self.plays.quality <= 0))
        wrong, rotation, spacing = self.rotation.step(
            x, f, active, skill=skill, collision=collision, unsafe=already_incoming | incoming)
        challenge, fifty = self.contests.step(x, f, active, goals, self.held, danger)
        shot, forced, rebound, pressure, chance = self.attack.step(
            x, f, restart, active, goals, self.control, self.held, self.plays.quality, save.masked_fill(unsafe, 0.),
            unsafe, coast, previous, self.threat)
        beat, completed, assist = self.passing.step(
            x, f, active, restart, goals, self.control, self.plays.quality, unsafe)

        # Multiply individual useful actions only, never goals, teammate
        # results, penalties or pad farming. No multiplier stacking.
        bonus = (factor-1.)*(self.impact+self.preparation+self.speed+challenge.relu()+fifty+save+skill)
        personal = torch.stack((self.impact, self.preparation, self.speed, demo, pickup,
                                travel, skill, wrong, rotation, spacing, challenge, fifty,
                                possession, save, own_goal, bonus, shot, forced, beat, completed,
                                assist, rebound, pressure, chance), -1)
        # A missed save cannot be offset by incidental positive activity.
        # A bystander also cannot cash a pad while a teammate makes the save.
        personal.masked_fill_(unsafe[..., None] & (personal > 0.), 0.)
        self.credits = torch.cat((self.seats(shared)[..., None], personal), -1)
        return self.credits.sum(-1)
