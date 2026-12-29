"""GPU self-play with five-minute matches independent of PPO window length."""
from typing import NamedTuple

import torch

import gpu_observations as inputs
from match_priorities import CONCEDE, GOAL, OPPONENT, RESULT
from match_regulation import KICKOFF_WAIT, SECONDS, TOTAL_WAIT, ZERO_PLAY

HZ = 15
EVENTS = ("touches", "blueGoals", "orangeGoals", "restarts", "overtimes", "finished", "draws")


class Clock:
    """Device counterpart of Regulation. A capped scoreless overtime ends in a draw."""
    def __init__(self, fields):
        blank = fields.ball[:, 0].new_zeros(fields.n, dtype=torch.int32)
        self.left = blank + SECONDS * HZ
        self.wait, self.paused, self.air, self.extra = [blank.clone() for _ in range(4)]
        self.kickoff = self.left > 0
        self.overtime = self.left == 0
        self.scores = torch.zeros_like(fields.scores)
        self.seeds = torch.arange(fields.n, device=fields.device, dtype=torch.int64)
        self.last_ball = fields.ball.clone()

    def advance(self, f):
        delta = f.scores - self.scores
        goal = delta.any(-1)
        self.kickoff.logical_and_(~(f.touched.any(-1) | goal))
        paused = self.kickoff & (self.wait < KICKOFF_WAIT*HZ) & (self.paused < TOTAL_WAIT*HZ)
        self.wait.add_(paused)
        self.paused.add_(paused)
        self.extra.add_(self.overtime & ~paused)
        self.air.add_((self.left == 0) & ~self.overtime & ~paused)
        self.left.sub_((~paused & (self.left > 0)).int())
        # The final bounce can fall between motor samples. Detect the upward
        # reversal near the ground as well as a resting ball at 0:00.
        z, vz = f.ball[:, 2], f.ball[:, 5]
        bounce = ((self.last_ball[:, 5] < 0) & (vz >= 0)
                  & (z - vz/HZ <= 94.) & ~f.touched.any(-1))
        down = (z <= 93.2) | bounce
        self.last_ball.copy_(f.ball)
        expired = ((self.left == 0) & ~self.overtime & ~paused &
                   (goal | down | (self.air >= ZERO_PLAY*HZ)))
        tied = f.scores[:, 0] == f.scores[:, 1]
        sudden = expired & tied
        done = (expired & ~tied) | (self.overtime & (goal | (self.extra >= SECONDS*HZ)))
        restart = goal | sudden | done
        winner = (f.scores - f.scores.flip(-1)).sign() * done[:, None]
        events = torch.stack((f.touched.sum(-1), delta[:, 0], delta[:, 1], restart,
                              sudden, done, done & tied), -1)
        self.overtime.logical_or_(sudden).logical_and_(~done)
        self.kickoff.logical_or_(restart)
        self.wait.masked_fill_(restart, 0)
        self.left.masked_fill_(done, SECONDS*HZ)
        self.scores.copy_(f.scores).masked_fill_(done[:, None], 0.)
        for counter in (self.paused, self.air, self.extra):
            counter.masked_fill_(done, 0)
        self.seeds.add_(restart.long() * 1000003)
        return delta, winner, restart, done, events


class Rewards:
    """Pay actual goals, match results and exclusive opponent possessions.

    Dense feedback is a difference of bounded potentials. Repeated contacts,
    movement and spending boost do not pay by themselves.
    """
    def __init__(self, fields):
        self.progress = torch.zeros_like(fields.scores)
        self.theirs = torch.zeros_like(fields.scores, dtype=torch.bool)
        self.loss = torch.zeros_like(fields.scores, dtype=torch.int32)
        self.sign = fields.ball.new_tensor([1., -1.])

    def step(self, f, delta, winner, restart, kickoff):
        contact = f.touched.view(f.n, 2, -1).bool().any(-1)
        other = contact.flip(-1)
        exclusive = other & ~contact
        pending = (exclusive & ~self.theirs) | ((self.loss > 0) & ~contact)
        self.loss.add_(1).mul_(pending)
        lost = (self.loss == 3) & (delta == 0)
        self.theirs.logical_or_(lost).logical_and_(~(contact & ~other))
        self.loss.masked_fill_(lost, 0)
        # Nearest live teammate and ball territory give a modest shaping
        # signal. Cancel the whole potential on every kickoff.
        dist = (f.cars[..., :3] - f.ball[:, None, :3]).norm(dim=-1)
        best = dist.masked_fill(f.cars[..., 18].bool(), 15000.).view(f.n, 2, -1).amin(-1)
        race = ((best.flip(-1)-best) / 1600.).clamp(-1., 1.)
        field = (f.ball[:, 1:2]/5200.).clamp(-1., 1.) * self.sign
        progress = (.24 * field + .22 * race).masked_fill((restart | kickoff)[:, None], 0.)
        shared = (GOAL*delta - CONCEDE*delta.flip(-1) + RESULT*winner
                  - OPPONENT*lost + progress - self.progress)
        self.progress.copy_(progress)
        self.theirs.masked_fill_(restart[:, None], False)
        self.loss.masked_fill_(restart[:, None], 0)
        return shared.repeat_interleave(f.c//2, -1)


class Transition(NamedTuple):
    x: torch.Tensor
    action: torch.Tensor
    log_prob: torch.Tensor
    value: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    events: torch.Tensor


class Matches:
    def __init__(self, f, actor, seed):
        self.f, self.actor = f, actor
        self.history = inputs.History(f.cars)
        self.clock = Clock(f)
        self.clock.seeds.add_(seed)
        self.reward = Rewards(f)
        self.opening = inputs.spawn_role(f.cars)
        self.previous = f.ball.new_zeros((f.n, f.c, 8))
        self.x = self.observe()

    def observe(self):
        f = self.f
        return inputs.observe(f.cars, f.ball, f.pads, self.previous, scores=f.scores,
                              remaining=self.clock.left / HZ, touched=f.touched,
                              kickoff=self.clock.kickoff, opening=self.opening, history=self.history)

    @torch.no_grad()
    def step(self):
        f = self.f
        sample = self.actor.sample(self.x)
        before = self.x.clone()
        f.step(sample.controls)
        delta, winner, restart, done, events = self.clock.advance(f)
        rewards = self.reward.step(f, delta, winner, restart, self.clock.kickoff)
        f.reset(restart.byte() + done.byte(), self.clock.seeds)
        self.history.reset(restart)
        self.opening.copy_(torch.where(restart[:, None], inputs.spawn_role(f.cars), self.opening))
        self.previous.copy_(sample.controls).masked_fill_(restart[:, None, None], 0.)
        self.previous[..., 0].copy_(f.pedal)
        self.x.copy_(self.observe())
        # Just as in match_free_play, the next kickoff starts a fresh
        # credit sequence. The score and game clock continue between goals.
        return Transition(before, sample.action, sample.log_prob, sample.value, rewards,
                          restart[:, None].expand(-1, f.c), events.sum(0))
