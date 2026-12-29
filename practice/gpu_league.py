"""Autonomous regulation matches. Match state outlives the PPO buffer."""
from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace
from typing import NamedTuple

import torch

import gpu_observations as inputs
from competitive_memory import remember
from gpu_actor import Actor
from gpu_contested_rewards import _lane
from gpu_fields import Fields
from gpu_match import Clock, HZ, Sparring
from gpu_moves import Library, approach, restore
from league_contact import PlayCredit
from league_metrics import Metrics
from league_precision import device_midpoint
from league_senses import DeviceSenses
from league_routes import RoutePractice
from league_steering import ROUTE_INTERVAL, WARM_UPDATES, Steering
from league_variation import DriveTrials
from league_schedule import DEFAULT, MINIMUM, MAXIMUM, MEASURES, RIVALS, layout
from match_freedom import DirectLearner, _parameters
from match_moves import SPAWNS, STATE
from match_priorities import CONCEDE, GOAL, OPPONENT, RESULT
from match_regulation import SECONDS
from match_retention import LENGTH, LIMIT


OPPONENTS = RIVALS
STATS = ("games", "wins", "losses", "draws", "goalsFor", "goalsAgainst",
         "touchesFor", "touchesAgainst", "overtimes")


def roster(fields, size, seed, mix=DEFAULT):
    """Every pair has a learner on each color, including after a transfer."""
    if fields < 40 or fields % 40 or size not in (1, 2, 3):
        raise ValueError("League play requires multiples of 40 fields and 1-3 cars per team")
    category = torch.tensor(layout(fields, mix))
    learner = (torch.arange(fields) + seed) % 2
    team = torch.arange(2)[None] == learner[:, None]
    seats = (team | (category == 0)[:, None]).repeat_interleave(size, -1)
    frozen = (~seats) & (category != 2)[:, None]
    nexto = (~seats) & ~frozen
    return category, team, seats, frozen, nexto


class NextoPool(Sparring):
    """Keep a fixed-size captured batch. Move only idle pairs of Nexto slots."""
    def __init__(self, fields, labels, side):
        pairs = [j for j in range(0, len(labels), 2) if labels[j] == 2]
        pairs += [j for j in range(0, len(labels), 2) if labels[j] != 2]
        self.pairs = pairs[:len(labels)*MAXIMUM["nexto"]//200]
        slots = [i for j in self.pairs for i in (j, j+1)]
        seats = (~side[slots]).repeat_interleave(fields.c//2, -1)
        indices = torch.tensor(slots)[:, None]*fields.c+torch.arange(fields.c)
        super().__init__(fields, indices[seats])

    def rebind(self, labels):
        # Each matched pair keeps the same car slots and colors. Views.order
        # contains absolute car indices. Update it in place for CUDA replay.
        required = [j for j in range(0, len(labels), 2) if labels[j] == 2]
        missing = [j for j in required if j not in self.pairs]
        if not missing:
            return
        free = (i for i, j in enumerate(self.pairs) if j not in required)
        offsets = [0]*len(self.pairs)
        for field in missing:
            slot = next(free)
            offsets[slot] = field-self.pairs[slot]
            self.pairs[slot] = field
        change = self.fields.new_tensor(offsets).repeat_interleave(self.view.c)
        self.fields.add_(change)
        self.view.fields.add_(change)
        cars = change*self.view.c
        self.seats.add_(cars)
        self.view.order.view(-1, self.view.c).add_(cars[:, None])
        self.previous.masked_fill_(change[:, None] != 0, 0.)


def _pad(memory):
    """Fixed addresses and shapes even when an empty memory starts growing."""
    starts, actions = memory
    count = len(starts)
    if count >= LIMIT:
        return starts, actions
    # Exclude placeholders from the nearest-neighbor search.
    return (torch.cat((starts, starts.new_full((LIMIT-count, starts.shape[1]), 1.e3))),
            torch.cat((actions, actions.new_zeros((LIMIT-count, LENGTH, 8)))))


def _snapshot(packet):
    """Validate and isolate both the direct actor and its own proposal network."""
    model = DirectLearner("cpu")
    model.model.load_state_dict(packet["model"])
    model.export()
    restore(packet["moves"])
    return tuple(model.model.parameters()), packet["moves"]


class Rivals(Library):
    """Two generations per opponent allow every ongoing game to finish normally.

    A field picks a bank on its first kickoff. Promotions write only to an
    unused bank, then the next match on each field starts with the new copy.
    """
    def __init__(self, f, seats, historical, packets, bias):
        self.seats = seats.flatten().nonzero().flatten().to(f.device)
        self.fields = (self.seats // f.c)[::f.c//2]
        shape = SimpleNamespace(n=len(self.fields), c=f.c//2, device=f.device, cars=f.cars, ball=f.ball)
        super().__init__(packets[0]["moves"], shape)
        self.bias = bias
        self.active = 2 * historical.long().to(f.device)
        self.target = self.active.clone()
        self.indices = torch.arange(len(self.active), device=f.device)
        def bank(x):
            return f.ball.new_empty((4, *x.shape))
        self.launches = bank(self.launches)
        self.starts, self.actions = map(bank, _pad((self.starts, self.actions)))
        self.network = tuple(map(bank, self.network))
        direct, _ = _snapshot(packets[0])
        self.net = tuple(map(bank, direct))
        self.precision = torch.zeros(4, dtype=torch.bool, device=f.device)
        self.version = None
        self.current = 0
        self.load(packets, 0, 0)
        # No uninitialized values during speculative, vectorized inference.
        for x in (self.precision, *self.net, self.starts, self.actions, self.launches, *self.network):
            x[1::2].copy_(x[0::2])

    @torch.no_grad()
    def load(self, packets, version, bank=None):
        if self.version == version:
            return
        if bank is None:
            # Only checked once per window after a new promotion or rotation.
            if (self.active != self.target).any().item():
                return
            bank = 1-self.current
        for slot, packet in zip((bank, bank+2), packets, strict=True):
            direct, (launches, starts, actions, *network) = _snapshot(packet)
            for buf, src in zip((*self.net, *self.network), (*direct, *network), strict=True):
                buf[slot].copy_(src)
            self.precision[slot] = packet.get("precision", False)
            if not packet.get("precision", False):
                # Old actors were trained with a permanently empty skill mask.
                self.net[0][slot, :, 113:197].zero_()
            starts, actions = _pad((approach(starts.to(self.starts.device)), actions))
            self.starts[slot].copy_(starts)
            self.actions[slot].copy_(actions)
            self.launches[slot].copy_(launches)
        self.target.copy_((self.active//2)*2+bank)
        self.current, self.version = bank, version

    def advance(self, restart, done):
        self.reset(restart.index_select(0, self.fields))
        self.active.copy_(torch.where(done.index_select(0, self.fields), self.target, self.active))

    def _nearest(self, q):
        table = self.starts.index_select(0, self.active)
        dist = (q.square().sum(-1, keepdim=True) + table.square().sum(-1)[:, None]
                - 2.*torch.bmm(q, table.transpose(1, 2)))
        return dist.min(-1)

    def _propose(self, row, index, launch):
        bank = self.active[:, None]
        run = self.launches[bank, row.clamp(0, len(SPAWNS)-1), index]
        other = self.actions[bank, row.clamp(0, LIMIT-1), index.clamp_max(LENGTH-1)]
        return torch.where(launch[..., None], run, other)

    def _output(self, features):
        w, b, v, c = (p.index_select(0, self.active) for p in self.network)
        hidden = torch.baddbmm(b[:, None], features, w.transpose(1, 2)).tanh()
        return torch.baddbmm(c[:, None], hidden, v.transpose(1, 2))

    def _raw(self, x):
        obs = x.flatten(0, 1).index_select(0, self.seats)
        # Batched model evaluation avoids duplicating a 95k-parameter actor
        # per opponent seat. Select only the assigned network's result.
        out = obs.expand(4, -1, -1)
        for i in range(0, len(self.net), 2):
            w, b = self.net[i:i+2]
            out = torch.baddbmm(b[:, None], out, w.transpose(1, 2))
            if i+2 < len(self.net):
                out = out.tanh()
        n, size = self.row.shape
        out = out.view(4, n, size, -1)[self.active, self.indices]
        axes, _, logits = _parameters(out, torch.tanh)
        raw = torch.cat((axes.clamp(-1., 1.), logits+self.bias >= 0.), -1)
        return obs.view(n, size, -1), raw

    def drive(self, x, demo, commands):
        obs, raw = self._raw(x)
        dead = demo.flatten().index_select(0, self.seats).view_as(self.row)
        controls, taken = self.select(obs, raw, dead)
        commands.view(-1, 8).index_copy_(0, self.seats, controls.view(-1, 8))
        return taken

    def refine(self, x, taken, live, commands):
        _, raw = self._raw(x)
        mask = (self.precision[self.active, None] & ~taken &
                live.flatten().index_select(0, self.seats).view_as(taken))
        prior = commands.view(-1, 8).index_select(0, self.seats).view_as(raw)
        result = torch.where(mask[..., None], raw, prior)
        commands.view(-1, 8).index_copy_(0, self.seats, result.view(-1, 8))


class Reward:
    """Share actual team outcomes. Attribute changes in danger to the toucher."""
    def __init__(self, f):
        self.control = torch.zeros_like(f.touched, dtype=torch.int32)
        self.owner = torch.zeros_like(f.scores, dtype=torch.bool)
        self.direction = f.ball.new_tensor([1., -1.])
        self.plays = PlayCredit(f)

    def step(self, f, delta, winner, restart, kickoff, x):
        stopped = (restart | kickoff)[:, None]
        # A slow roller on the goal line is still dangerous. Compare both
        # velocities at the same position so simply entering the forecast
        # horizon cannot turn a graze into a shot or a save.
        self.threat = _lane(f.ball, self.direction, min_speed=1.)
        coast = f.ball.clone()
        coast[:, 3:6] = 6000.*x[:, 0, 18:21]
        previous = _lane(coast, self.direction, min_speed=1.).float()
        before = previous-previous.flip(-1)
        threat = torch.where(stopped, delta.bool(), self.threat).float()
        danger = threat-threat.flip(-1)
        # Control starts with a touch. The same car must stay with the
        # ball, uncontested, for three decisions including that touch.
        gap = (f.cars[..., :3]-f.ball[:, None, :3]).norm(dim=-1)
        speed = (f.cars[..., 3:6]-f.ball[:, None, 3:6]).norm(dim=-1)
        near = (gap <= 290.) & (speed <= 750.) & ~f.cars[..., 18].bool()
        touched = f.touched.bool()
        contest = (near | touched).view(f.n, 2, -1).any(-1).all(-1, keepdim=True)
        sole = touched.sum(-1, keepdim=True)
        same = torch.where(sole == 0, self.control > 0, touched & (sole == 1))
        safe = (danger >= 0).repeat_interleave(f.c//2, -1)
        keep = near & same & safe & ~(contest | stopped)
        self.control.add_(1).mul_(keep)
        self.held = (self.control.view(f.n, 2, -1) >= 3).any(-1)
        takeover = self.held & ~self.owner
        self.owner.logical_or_(takeover).logical_and_(~(takeover.flip(-1) | restart[:, None]))

        # Forecasts supply context for a touch, never a team payout. Discounting
        # a negative potential used to pay the defending team on every tick of
        # an incoming shot and refund the rest on a miss or a concession.
        shared = (GOAL*delta - CONCEDE*delta.flip(-1) + RESULT*winner
                  - OPPONENT*takeover.flip(-1))
        self.impact, self.preparation, self.speed = self.plays.step(
            x, f, before, danger, restart | kickoff | x[:, 0, 13].bool(), self.control == 3, delta.bool())
        return shared.repeat_interleave(f.c//2, -1) + self.impact + self.preparation + self.speed


class Turn(NamedTuple):
    x: torch.Tensor
    action: torch.Tensor
    log_prob: torch.Tensor
    value: torch.Tensor
    reward: torch.Tensor
    done: torch.Tensor
    policy: torch.Tensor
    movements: torch.Tensor
    executed: torch.Tensor
    touched: torch.Tensor
    contested: torch.Tensor
    goals: torch.Tensor
    conceded: torch.Tensor
    terminal: torch.Tensor
    learner: torch.Tensor
    mid_x: torch.Tensor
    mid_action: torch.Tensor
    mid_logp: torch.Tensor
    mid_active: torch.Tensor
    mid_executed: torch.Tensor
    trial: torch.Tensor
    opponent: torch.Tensor
    impact: torch.Tensor
    preparation: torch.Tensor
    speed: torch.Tensor
    events: torch.Tensor


def summary(events):
    totals = {}
    for name, values in zip(OPPONENTS, events, strict=True):
        row = dict(zip(STATS, map(int, values), strict=True))
        if name == "self":
            # Both sides learn. A self-play 'win rate' would be meaningless.
            row = dict(games=row["games"], draws=row["draws"], overtimes=row["overtimes"],
                       goals=row["goalsFor"]+row["goalsAgainst"],
                       touches=row["touchesFor"]+row["touchesAgainst"])
        totals[name] = row
    return totals


def _moves(model):
    return tuple(torch.from_numpy(x.copy()) for x in model.export().moves.arrays())


class Games:
    """One homogeneous simulation batch. Each seat retains its own history."""
    def __init__(self, f, actor, model, mode, seed, packets, mix=DEFAULT):
        self.f, self.actor, self.size = f, actor, mode
        self.seed = seed
        category, team, seats, frozen, _ = roster(f.n, mode, seed, mix)
        self.labels = category.tolist()
        self.mix = mix.copy()
        # Fixed graph shapes for the 30% of fields that can change partners.
        # Only the active team drives and enters the optimizer.
        flex = torch.arange(f.n)[:, None] >= f.n*sum(MINIMUM.values())//100
        seats = seats | flex
        frozen = frozen | (flex & ~team.repeat_interleave(mode, -1))
        # Identify a real learner seat against Nexto before transferring the roster.
        field = int((category == 2).nonzero()[0, 0])
        self.viewer = (field, int(team[field, 1]), int(seats[:field].sum()))
        self.learners = seats.flatten().nonzero().flatten().to(f.device)
        self.side = team.to(f.device)
        self.names = torch.arange(4, device=f.device)[:, None]
        self.active = category.to(f.device)
        self.target = self.active.clone()
        self.categories = (self.active[None] == self.names).float()
        self.fixed = Rivals(f, frozen, (category[frozen.any(-1)] == 3), packets, actor.driver.bias)
        self.sparring = NextoPool(f, self.labels, team)
        self.metrics = Metrics(f)
        self.library = Library(_moves(model), f)
        self.library.starts, self.library.actions = _pad((self.library.starts, self.library.actions))
        self.memory_version = model.memory.accepted
        self.clock = Clock(f)
        self.history = inputs.History(f.cars)
        self.senses = DeviceSenses(f.cars)
        self.direction = f.ball.new_tensor([1.]*mode+[-1.]*mode)[None]
        self.reward = Reward(f)
        self.trials = DriveTrials(f.cars)
        self.opening = inputs.spawn_role(f.cars)
        self.previous = f.ball.new_zeros((f.n, f.c, 8))
        self.steps = self.clock.left.new_zeros(1)
        self.x = self.observe()

    @torch.no_grad()
    def start(self):
        """Discard kernel warm-up samples and start all clocks at five minutes."""
        f, c = self.f, self.clock
        all_fields = torch.ones(f.n, dtype=torch.bool, device=f.device)
        c.seeds.copy_(torch.arange(f.n, device=f.device)+self.seed)
        f.reset(all_fields.byte()*2, c.seeds)
        self.metrics.reset()
        self.reward.plays.reset()
        self.history.reset(all_fields)
        self.senses.reset(all_fields)
        self.library.reset(all_fields)
        self.fixed.reset(all_fields.index_select(0, self.fixed.fields))
        self.sparring.reset(all_fields)
        c.left.fill_(SECONDS*HZ)
        c.kickoff.fill_(True)
        c.last_ball.copy_(f.ball)
        for buf in (c.scores, c.overtime, c.paused, c.wait, c.extra, c.air, self.previous,
                    self.reward.control, self.reward.owner,
                    self.trials.left, self.trials.choice,
                    self.library.velocity, self.library.context, self.fixed.context, self.fixed.velocity):
            buf.zero_()
        self.opening.copy_(inputs.spawn_role(f.cars))
        self.x.copy_(self.observe())

    @torch.no_grad()
    def refresh(self, model, packets, version, mix):
        self.fixed.load(packets, version)
        if self.mix != mix:
            if (self.active != self.target).any().item():
                raise ValueError("Previous field transfer still in progress")
            self.labels = layout(self.f.n, mix, self.labels)
            self.sparring.rebind(self.labels)
            self.target.copy_(self.target.new_tensor(self.labels))
            bank = self.fixed.target % 2
            self.fixed.target.copy_(bank + 2*(self.target[self.fixed.fields] == 3))
            self.mix = mix.copy()
        for target, src in zip(self.library.network, model.strategy.model.parameters(), strict=True):
            target.copy_(src)
        if self.memory_version != model.memory.accepted:
            # Eviction changes row indices. Drop stale saved runs, preserving
            # active kickoffs and the actual car/ball histories.
            starts, actions = model.memory.export()
            keys = approach(torch.from_numpy(starts[:, :STATE]).to(self.f.device))
            keys, controls = _pad((keys, torch.from_numpy(actions)))
            lib = self.library
            lib.starts.copy_(keys)
            lib.actions.copy_(controls)
            lib.row.masked_fill_(~lib.attempted, -1)
            self.memory_version = model.memory.accepted

    def observe(self):
        f = self.f
        x = inputs.observe(f.cars, f.ball, f.pads, self.previous, scores=f.scores,
                           remaining=self.clock.left/HZ, touched=f.touched,
                           kickoff=self.clock.kickoff, opening=self.opening, history=self.history)
        self.senses.write(x, f.cars, f.ball)
        return x

    def own(self, tensor):
        return tensor.flatten(0, 1).index_select(0, self.learners)

    @torch.no_grad()
    def step(self):
        f = self.f
        before = self.own(self.x)
        learner = self.side | (self.active[:, None] == 0)
        driving = learner.repeat_interleave(self.size, -1)
        free = driving & ~f.cars[..., 18].bool() & ~f.touched.bool().any(-1, keepdim=True)
        trial = self.trials.begin(self.x, free, self.actor._scale)
        sample = self.actor.sample(self.x, trial=trial)
        controls, chosen, moves = self.library.select(self.x, sample.controls,
                                                       f.cars[..., 18], training=True)
        controls = self.trials.apply(controls, trial, chosen, f.cars[..., 18])
        # Both rival networks may have capacity for the same flexible field.
        # Write into separate buffers and dispatch from the pre-step roster.
        fixed, external = torch.zeros_like(controls), torch.zeros_like(controls)
        fixed_taken = self.fixed.drive(self.x, f.cars[..., 18], fixed)
        self.sparring.drive(f, external)
        rival = torch.where(self.active[:, None, None] == 2, external, fixed)
        controls = torch.where(driving[..., None], controls, rival)
        kickoff = self.clock.kickoff.clone()
        # Timing-sensitive learned proposals keep their exact duration.
        # Refresh raw decisions after four physical ticks. A match ending
        # in the first half has no second action to credit.
        f.half_step(controls, False)
        mx = device_midpoint(self.x, f, controls, self.direction)
        mid = self.actor.sample(mx)
        live = ~f.cars[..., 18].bool() & (f.scores == self.clock.scores).all(-1, keepdim=True)
        enabled = driving & ~chosen & live
        correction = self.trials.midpoint(mid.controls, enabled, f.cars, f.touched)
        final = torch.where(enabled[..., None], correction, controls)
        self.fixed.refine(mx, fixed_taken, live & ~driving & (self.active[:, None] != 2), final)
        f.half_step(final, True)
        delta, winner, restart, done, events = self.clock.advance(f)
        rewards = self.reward.step(f, delta, winner, restart, self.clock.kickoff, self.x)
        # The metrics count windows containing a press, including a jump
        # whose wheels only leave the ground in the next window.
        pressed = torch.maximum(controls, final)
        pressed[..., 5] = torch.maximum(pressed[..., 5], self.previous[..., 5])
        stats = self.metrics.step(f, pressed, delta, restart, kickoff,
                                  self.reward.held, self.reward.threat)
        extra = torch.stack((stats[:, :, 1].flip(-1), stats[:, :, 2].flip(-1),
                             delta, delta.flip(-1)), -1)
        measured = (torch.cat((stats, extra), -1)*learner[..., None]).sum(1)
        contacts = f.touched.view(f.n, 2, self.size).sum(-1)
        # Aggregate all fields' scores from the learner's perspective. Both
        # teams train on self-play fields, but each match is counted once.
        def team(x):
            return (x*self.side).sum(-1)
        scores = torch.stack((done, team(winner > 0), team(winner < 0), events[:, 6],
                              team(delta), team(delta.flip(-1)), team(contacts),
                              team(contacts.flip(-1)), events[:, 4]), -1)
        # Only actual end-of-game ends PPO credit. A goal ends a potential
        # demonstration and restarts the physical play, preserving the score.
        turn = Turn(before, *(self.own(t) for t in (
            sample.action, sample.log_prob, sample.value, rewards, done[:, None].expand(-1, f.c),
            ~chosen, moves, controls, f.touched.bool(),
            *(x.repeat_interleave(self.size, -1) for x in
              (contacts.flip(-1).bool(), delta.bool(), delta.flip(-1).bool())),
            restart[:, None].expand(-1, f.c), driving, mx, mid.action, mid.log_prob, enabled,
            final, trial, self.active[:, None].expand(-1, f.c),
            self.reward.impact, self.reward.preparation, self.reward.speed)),
            self.categories @ torch.cat((scores.float(), measured), -1))
        self.active.copy_(torch.where(done, self.target, self.active))
        self.categories.copy_(self.active[None] == self.names)
        f.reset(restart.byte()+done.byte(), self.clock.seeds)
        self.history.reset(restart)
        self.senses.reset(restart)
        self.library.reset(restart)
        self.fixed.advance(restart, done)
        self.sparring.reset(restart)
        self.opening.copy_(torch.where(restart[:, None], inputs.spawn_role(f.cars), self.opening))
        self.previous.copy_(final).masked_fill_(restart[:, None, None], 0.)
        self.previous[..., 0].copy_(f.pedal)
        self.x.copy_(self.observe())
        self.steps.add_(1)
        return turn


class Graph:
    """Persistent games on one CUDA stream. No early resets between windows."""
    def __init__(self, actor, model, mode, fields, seed, packets, window, mix):
        self.fields = Fields(fields, mode, seed)
        self.window = window
        self.routes = RoutePractice(self.fields)
        try:
            self.game = Games(self.fields, actor, model, mode, seed, packets, mix)
            for _ in range(3):
                sample = self.game.step()
            self.batch = Turn(*(t.new_empty((window, *t.shape)) for t in sample))
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                slot = self.game.steps.long()
                for dst, sample in zip(self.batch, self.game.step(), strict=True):
                    dst.index_copy_(0, slot, sample.unsqueeze(0))
            self.game.start()
        except Exception:
            self.close()
            raise

    def close(self):
        self.graph = self.batch = None
        self.fields.__exit__(None, None, None)

    def train(self, model, packets, version, mix, viewer=None, steering_age=None):
        game, b = self.game, self.batch
        game.refresh(model, packets, version, mix)
        game.steps.zero_()
        for tick in range(self.window):
            if viewer is not None and tick % 2 == 0:
                viewer.capture(game)
            self.graph.replay()
        if viewer is not None:
            viewer.publish(game, b)
        practice = example = None
        if steering_age is not None and steering_age < WARM_UPDATES:
            if steering_age % ROUTE_INTERVAL == 0:
                example = self.routes.lessons(b)
            practice = Steering(game.actor, steering_age, example)
        metrics = game.actor.update(*b[:6], game.own(game.x), policy_mask=b.policy,
                                    movements=b.movements, learner_mask=b.learner, epochs=1,
                                    trial=b.trial, opponent=b.opponent, symmetry_weight=.08, steering=practice,
                                    midpoint=(b.mid_x, b.mid_action, b.mid_logp, b.mid_active))
        if practice is not None and metrics["epochs"]:
            metrics.update(steeringSteps=practice.steps, turnExamples=len(practice.x),
                           routeTests=self.routes.attempts if example is not None else 0,
                           routeExamples=self.routes.accepted if example is not None else 0)
        accepted = remember(model.memory, b, game.size) if metrics["epochs"] else 0
        events = b.events.sum(0)
        useful, prepared, fast = torch.stack([((credit > 0) & b.learner).sum()
                                              for credit in (b.impact, b.preparation, b.speed)]).tolist()
        measured = {k: dict(zip(MEASURES, map(int, values), strict=True))
                    for k, values in zip(OPPONENTS, events[:, len(STATS):].tolist(), strict=True)}
        counts = game.categories.sum(1).tolist()
        active = {k: round(100*n/self.fields.n, 2) for k, n in zip(OPPONENTS, counts, strict=True)}
        fixed = game.fixed
        ready = fixed.version == version and not (
            (fixed.active != fixed.target) & (game.active[fixed.fields] == 1)).any().item()
        return dict(metrics, impactCredits=useful, entryCredits=prepared, speedCredits=fast,
                    acceptedSequences=accepted, updates=int(metrics["epochs"] > 0),
                    opponents=summary(events[:, :len(STATS)].tolist()), measures=measured,
                    actual=active, championReady=ready)


class League:
    """Train one policy across rotating 1v1, 2v2 and 3v3 full games."""
    def __init__(self, model, champion, history, state=None, *, fields=120, window=128, seed=42):
        if (type(fields) is not int or fields < 40 or fields % 40 or type(window) is not int
                or not 16 <= window <= 512 or fields*3*8//5*window > Actor.max_rows
                or type(seed) is not int or not 0 <= seed < 2**63-300010):
            raise ValueError("Invalid league rollout size or seed")
        self.fields, self.window, self.seed = fields, window, seed
        self.graphs = {}
        self.mixes = {mode: DEFAULT.copy() for mode in (1, 2, 3)}
        self.viewer = None
        self.exploration = None
        self.steering_since = None
        device = model.bias.device
        self.stream = torch.cuda.Stream(device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.version, self.packets = 0, (champion, history)
        with torch.cuda.stream(self.stream):
            self.actor = Actor(0, device, None)
            self.actor.driver.model = model.model
            self.actor.driver.strategy = model.strategy
            self.actor.driver.optimizer = torch.optim.Adam(model.model.parameters(), lr=1.e-5)
            if state is not None:
                self.actor.optimizer.load_state_dict(deepcopy(state))
            self.actor.anchor(champion["model"])
            self.actor.anchor_weight = .01
            self._reference(champion)
            _snapshot(history)
            _snapshot(champion)

    def _reference(self, champion):
        self.actor.parent.load_state_dict(champion["model"])
        self.actor.legacy_parent = not champion.get("precision", False)

    def set_opponents(self, champion, history):
        with torch.cuda.stream(self.stream):
            _snapshot(champion)
            _snapshot(history)
            self._reference(champion)
            self.version += 1
            self.packets = (champion, history)

    def train(self, model, mode, update):
        if (self.actor.model is not model.model or self.actor.driver.strategy is not model.strategy
                or mode not in (1, 2, 3)):
            raise ValueError("Use the current league learner and a legal team size")
        start = perf_counter()
        device = model.bias.device
        self.stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(self.stream):
            if mode not in self.graphs:
                if torch.cuda.mem_get_info()[0] < 3 * 2**30:
                    raise MemoryError("Insufficient GPU memory for another league mode")
                self.graphs[mode] = Graph(self.actor, model, mode, self.fields,
                                          self.seed+mode*100003, self.packets, self.window, self.mixes[mode])
            if self.exploration is None:
                self.actor.schedule_exploration(update)
            else:
                self.actor.set_exploration(self.exploration)
            viewer = self.viewer(update) if self.viewer else None
            age = None if self.steering_since is None else update-self.steering_since
            result = self.graphs[mode].train(model, self.packets, self.version, self.mixes[mode], viewer, age)
            self.stream.synchronize()
        return dict(result, mode=mode, seconds=perf_counter()-start,
                    fieldSeconds=self.fields*self.window/HZ)

    def close(self):
        with torch.cuda.stream(self.stream):
            self.stream.synchronize()
            for graph in self.graphs.values():
                graph.close()
            self.graphs.clear()
