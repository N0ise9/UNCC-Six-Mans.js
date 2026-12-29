"""GPU self-play with five-minute matches independent of PPO window length."""
from typing import NamedTuple

import torch

import gpu_observations as inputs
from gpu_moves import Library
from match_freedom import _parameters
from match_priorities import CONCEDE, GOAL, OPPONENT, RESULT
from match_regulation import KICKOFF_WAIT, SECONDS, TOTAL_WAIT, ZERO_PLAY

HZ = 15
EVENTS = ("touches", "blueGoals", "orangeGoals", "restarts", "overtimes", "finished", "draws")
COMPETITIVE = ("Games", "Wins", "Losses", "GoalsFor", "GoalsAgainst",
               "TouchesFor", "TouchesAgainst", "FirstContactFor", "FirstContactAgainst", "SameInterval")
TRAINING_EVENTS = EVENTS + ("launchDecisions",) + tuple(
    "vs" + rival + stat for rival in ("Parent", "Nexto") for stat in COMPETITIVE)


def lineup(fields, cars, rival, seed):
    """Assign whole teams for the life of each field. Balance each opponent's colors."""
    if rival not in ("self", "mixed", "parent", "nexto", "league"):
        raise ValueError("Unknown GPU opponent")
    if rival == "league" and fields < 4:
        raise ValueError("Use at least four fields for league training")
    fixed = torch.zeros(fields, cars, dtype=torch.bool)
    external = torch.zeros_like(fixed)
    for i in range(fields):
        if rival == "self" or (rival in ("mixed", "league") and i % 2):
            continue
        stride = {"mixed": 2, "league": 4}.get(rival, 1)
        side = (i//stride + seed) % 2
        opponent = external if rival == "nexto" or (rival == "league" and i % 4 == 2) else fixed
        opponent[i, side*(cars//2):(side+1)*(cars//2)] = True
    return fixed, external


class Sparring:
    """Only the verified opponent seats use the external driver's input history."""
    def __init__(self, fields, seats):
        from gpu_nexto import Views
        from gpu_rival import Rival
        from policy import HOME

        self.rival = Rival(HOME / "sparring" / "nexto", fields.device)
        self.view = Views(fields, seats)
        self.seats = seats.to(fields.device)
        self.fields = self.seats // fields.c
        self.previous = fields.ball.new_zeros((len(seats), 8))

    def drive(self, f, controls):
        inputs = self.view(f.cars, f.ball, f.pads, self.previous)
        self.previous.copy_(self.rival.pick(inputs))
        # Same eight axes and buttons as neural_teacher_pilot.translated.
        # Overwrite *after* the selector, even on the first kickoff frame.
        controls.view(-1, 8).index_copy_(0, self.seats, self.previous)

    def reset(self, restart):
        self.previous.masked_fill_(restart.index_select(0, self.fields)[:, None], 0.)


def competitive_stats(versus, done, winner, delta, contacts, kickoff):
    """First contact uses 15 Hz intervals. It never counts as winning the play."""
    own, other = contacts, contacts.flip(-1)
    race = versus & kickoff[:, None]
    return ((versus & done[:, None]).sum(), (versus & (winner > 0)).sum(),
            (versus & (winner < 0)).sum(), (versus*delta).sum(), (versus*delta.flip(-1)).sum(),
            (versus & own).sum(), (versus & other).sum(), (race & own & ~other).sum(),
            (race & other & ~own).sum(), (race & own & other).sum())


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
    policy_mask: torch.Tensor
    events: torch.Tensor


class Matches:
    def __init__(self, f, actor, seed, *, moves=None, rival="self"):
        self.f, self.actor = f, actor
        self.library = Library(moves, f) if moves is not None else None
        self.rival = rival
        self.learners = None
        self.sparring = None
        fixed, external = lineup(f.n, f.c, rival, seed)
        self.fixed = fixed.to(f.device)
        self.against = self.fixed[:, ::f.c//2].flip(-1)
        self.vs_nexto = external[:, ::f.c//2].flip(-1).to(f.device)
        if rival != "self":
            if actor.parent is None and fixed.any():
                raise ValueError("A frozen parent is required for this opponent")
            self.learners = (~(fixed | external)).flatten().nonzero().flatten().to(f.device)
            if external.any():
                self.sparring = Sparring(f, external.flatten().nonzero().flatten())
        self.history = inputs.History(f.cars)
        self.clock = Clock(f)
        self.clock.seeds.add_(seed)
        self.reward = Rewards(f)
        self.opening = inputs.spawn_role(f.cars)
        self.previous = f.ball.new_zeros((f.n, f.c, 8))
        self.x = self.observe()

    def training_rows(self, v):
        if self.learners is None:
            return v
        return v.flatten(0, 1).index_select(0, self.learners)

    def observe(self):
        f = self.f
        return inputs.observe(f.cars, f.ball, f.pads, self.previous, scores=f.scores,
                              remaining=self.clock.left / HZ, touched=f.touched,
                              kickoff=self.clock.kickoff, opening=self.opening, history=self.history)

    @torch.no_grad()
    def step(self):
        f = self.f
        sample = self.actor.sample(self.x)
        before = self.training_rows(self.x).clone()
        controls = sample.controls
        if self.rival in ("mixed", "parent", "league"):
            axes, _, logits = _parameters(self.actor.parent(self.x), torch.tanh)
            fixed = torch.cat((axes.clamp(-1., 1.), logits + self.actor.driver.bias >= 0.), -1)
            controls = torch.where(self.fixed[..., None], fixed, controls)
        policy = torch.ones_like(sample.value, dtype=torch.bool)
        if self.library is not None:
            controls, chosen = self.library.select(self.x, controls, f.cars[..., 18])
            policy = ~chosen
        if self.sparring is not None:
            self.sparring.drive(f, controls)
        kickoff = self.clock.kickoff.clone()
        f.step(controls)
        delta, winner, restart, done, events = self.clock.advance(f)
        # Only the candidate's side in the competitive fields contributes.
        launch = self.training_rows(~policy) & (before[..., 13] > .5)
        contacts = f.touched.view(f.n, 2, -1).bool().any(-1)
        play = done, winner, delta, contacts, kickoff
        stats = torch.stack((launch.sum(), *competitive_stats(self.against, *play),
                            *competitive_stats(self.vs_nexto, *play)))
        rewards = self.reward.step(f, delta, winner, restart, self.clock.kickoff)
        f.reset(restart.byte() + done.byte(), self.clock.seeds)
        self.history.reset(restart)
        if self.library is not None:
            self.library.reset(restart)
        if self.sparring is not None:
            self.sparring.reset(restart)
        self.opening.copy_(torch.where(restart[:, None], inputs.spawn_role(f.cars), self.opening))
        self.previous.copy_(controls).masked_fill_(restart[:, None, None], 0.)
        self.previous[..., 0].copy_(f.pedal)
        self.x.copy_(self.observe())
        # Just as in match_free_play, the next kickoff starts a fresh
        # credit sequence. The score and game clock continue between goals.
        return Transition(before, *(self.training_rows(v) for v in
                          (sample.action, sample.log_prob, sample.value, rewards,
                           restart[:, None].expand(-1, f.c), policy)),
                          torch.cat((events.sum(0), stats)))
