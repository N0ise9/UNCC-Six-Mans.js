"""CUDA practice waves. RocketSim alone decides tier increases and graduation."""
from copy import deepcopy
from random import Random
from time import perf_counter
from typing import NamedTuple

import torch

import gpu_observations as inputs
from competitive_course import modes
from gpu_actor import Actor
from gpu_fields import Fields
from gpu_match import HZ, Matches
from gpu_moves import approach
from match_moves import STATE
from match_opponents import DELAYS

TICKS = HZ * 6
FIELDS = 128


def schedule(skill, update):
    sizes = modes(skill["area"])
    if skill.get("focusMode") in sizes:
        sizes = tuple(i for size in sizes for i in (skill["focusMode"], size))
    return sizes[update % len(sizes)]


class Samples(NamedTuple):
    x: torch.Tensor
    action: torch.Tensor
    log_prob: torch.Tensor
    value: torch.Tensor
    reward: torch.Tensor
    terminal: torch.Tensor
    policy: torch.Tensor
    movements: torch.Tensor
    executed: torch.Tensor
    touched: torch.Tensor
    contested: torch.Tensor
    goals: torch.Tensor
    conceded: torch.Tensor


class Delay:
    """Nexto issues commands at 15 Hz. Only the execution time changes."""
    def __init__(self, previous):
        self.history = previous.new_zeros((max(DELAYS)+1, *previous.shape))
        self.delay = torch.zeros(len(previous), dtype=torch.long, device=previous.device)

    def reset(self, tier, size=None):
        self.history.zero_()
        self.delay.fill_(DELAYS[tier-1])
        if size is not None:
            # Reserve one color pair of every four for full-speed Nexto.
            # Never delay some teammates but not others on the same field.
            fields = self.delay.view(-1, size)
            fields[0::8].zero_()
            fields[1::8].zero_()

    def step(self, issued, demolished):
        self.history[1:].copy_(self.history[:-1].clone())
        self.history[0].copy_(issued)
        self.history.masked_fill_(demolished[None, :, None].bool(), 0.)
        return self.history.gather(0, self.delay[None, :, None].expand(1, -1, 8))[0]


class Drill(Matches):
    def __init__(self, fields, actor, moves, area):
        from gpu_contested_rewards import Feedback
        super().__init__(fields, actor, 0, moves=moves, rival="nexto")
        self.area = area
        self.sides = tuple(1-i%2 for i in range(fields.n))
        self.delay = Delay(self.sparring.previous)
        self.feedback = Feedback(fields, area)
        self.all_fields = self.clock.kickoff.new_ones(fields.n)
        self.steps = self.clock.left.new_zeros(1)
        self.zero = torch.zeros_like(fields.scores)

    def begin(self, moves, tier, seeds):
        from gpu_starts import load
        f = self.f
        load(f, self.area, tier, seeds, self.sides)
        lib = self.library
        # Update captured tensors in place without round-tripping the policy
        # through host memory. Learner and evaluator never share a graph.
        for target, source in zip(lib.network, self.actor.driver.strategy.model.parameters(), strict=True):
            target.copy_(source.detach())
        lib.actions.copy_(moves[2])
        lib.starts.copy_(approach(moves[1].to(f.device)))
        lib.reset(self.all_fields)
        lib.context.zero_()
        lib.velocity.zero_()
        self.clock.kickoff.fill_(self.area == "kickoff")
        self.clock.left.copy_(self.clock.left.new_tensor([15 + s % 286 for s in seeds])*HZ)
        self.history.reset(self.all_fields)
        self.opening.copy_(inputs.spawn_role(f.cars))
        self.previous.zero_()
        self.sparring.reset(self.all_fields)
        self.steps.zero_()
        self.delay.reset(tier, f.c//2)
        self.reward.progress.zero_()
        self.reward.theirs.zero_()
        self.reward.loss.zero_()
        self.feedback.reset()
        self.x.copy_(self.observe())

    @torch.no_grad()
    def step(self):
        f, other = self.f, self.sparring
        sample = self.actor.sample(self.x)
        before = self.training_rows(self.x)
        controls, taken, movements = self.library.select(self.x, sample.controls,
                                                          f.cars[..., 18], training=True)
        other.drive(f, controls)
        demolished = f.cars[..., 18].flatten().index_select(0, other.seats)
        controls.view(-1, 8).index_copy_(0, other.seats, self.delay.step(other.previous, demolished))
        f.step(controls)
        self.steps.add_(1)
        self.clock.kickoff.logical_and_(~f.touched.any(-1))
        self.clock.left.sub_((~self.clock.kickoff).int())
        done = f.scores.any(-1) | (self.steps >= TICKS)
        # One play only. Match-result bonuses never apply to a six-second trial.
        reward = self.reward.step(f, f.scores, self.zero, done, self.clock.kickoff)
        self.previous.copy_(controls)
        self.previous[..., 0].copy_(f.pedal)
        self.x.copy_(self.observe())
        self.feedback.step(f, controls, self.x)
        opponent = f.touched.view(f.n, 2, -1).any(-1).flip(-1)
        goals = f.scores.bool()
        return Samples(before, *(self.training_rows(a) for a in
                       (sample.action, sample.log_prob, sample.value, reward,
                        done[:, None].expand(-1, f.c), ~taken, movements,
                        controls, f.touched.bool(),
                        *(flag.repeat_interleave(f.c//2, -1)
                          for flag in (opponent, goals, goals.flip(-1))))))


class Graph:
    """One reusable graph per legal team size and current lesson."""
    def __init__(self, actor, moves, area, size, fields):
        self.fields = Fields(fields, size, 33447)
        try:
            self.game = Drill(self.fields, actor, moves, area)
            # Warm-up and capture are not saved or counted as training.
            self.game.feedback.reset()
            for _ in range(3):
                sample = self.game.step()
            self.batch = Samples(*(v.new_empty((TICKS, *v.shape)) for v in sample))
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                # The same graph records each complete tick, including the
                # learning trajectory. No host-driven per-column copies.
                slot = self.game.steps.long()
                for buf, value in zip(self.batch, self.game.step(), strict=True):
                    buf.index_copy_(0, slot, value.unsqueeze(0))
        except Exception:
            self.close()
            raise

    def close(self):
        self.graph = self.batch = None
        self.fields.__exit__(None, None, None)

    def run(self, moves, tier, seeds):
        self.game.begin(moves, tier, seeds)
        for tick in range(TICKS):
            self.graph.replay()
        b = self.batch
        self.game.feedback.credit(b.reward, self.game.learners)
        return self.game.actor.update(*b[:6], self.game.training_rows(self.game.x),
                                      policy_mask=b.policy, movements=b.movements,
                                      first_play_only=True, epochs=1)


class Practice:
    """Train the current driver and selector, with a separate direct Adam state."""
    def __init__(self, model, state=None, fields=FIELDS):
        if not 2 <= fields <= 256 or fields % 2:
            raise ValueError("Use a balanced number of GPU fields from 2 to 256")
        device = model.bias.device
        self.fields = fields
        self.stream = torch.cuda.Stream(device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.graphs = {}
        self.key = None
        self.last_batch = None
        self.memory_version = None
        self.moves = None
        with torch.cuda.stream(self.stream):
            self.actor = Actor(0, device, None)
            # The selector's optimizer is checkpointed with the live strategy.
            # The caller owns the learner counter and the old CPU optimizer.
            self.actor.driver.model = model.model
            self.actor.driver.strategy = model.strategy
            self.actor.driver.optimizer = torch.optim.Adam(model.model.parameters(), lr=1.e-5)
            if state is not None:
                self.actor.optimizer.load_state_dict(deepcopy(state))
            self.actor.anchor(model.model.state_dict())

    def close(self):
        self.last_batch = None
        with torch.cuda.stream(self.stream):
            self.stream.synchronize()
            for graph in self.graphs.values():
                graph.close()
            self.graphs.clear()

    def library(self, model):
        # A new entry can replace another at capacity without changing size.
        # Keep only immutable library data on the host between practice waves.
        version = (id(model.memory), model.memory.accepted, model.memory.strength)
        if self.memory_version != version:
            starts, actions = model.memory.export()
            if self.moves is None:
                self.moves = [torch.from_numpy(model.launches.copy()), None, None,
                              *(p.detach().cpu().clone() for p in model.strategy.model.parameters())]
            self.moves[1] = torch.from_numpy(starts[:, :STATE].copy())
            self.moves[2] = torch.from_numpy(actions)
            self.actor.rehearsal_strength = model.memory.strength
            self.actor.rehearse(model.memory.state() if model.memory.strength else None)
            self.memory_version = version
        return self.moves

    def train(self, model, skill, nonce, update):
        """Roll out and optimize on the same weights. No evaluation rows enter PPO."""
        if self.actor.model is not model.model or self.actor.driver.strategy is not model.strategy:
            raise ValueError("Competitive GPU practice must use the current learner")
        area = skill["area"]
        mode = schedule(skill, update)
        rng = Random((3 << 176) + (nonce << 64) + update)
        seeds = [rng.getrandbits(62) for _ in range(self.fields)]
        start = perf_counter()
        self.stream.wait_stream(torch.cuda.current_stream(model.bias.device))
        with torch.cuda.stream(self.stream):
            moves = self.library(model)
            key = area, len(moves[1])
            if key != self.key:
                self.close()
                self.key = key
            if mode not in self.graphs:
                if torch.cuda.mem_get_info()[0] < 3 * 2**30:
                    raise MemoryError("Insufficient memory for competitive GPU practice")
                self.graphs[mode] = Graph(self.actor, moves, area, mode, self.fields)
            self.actor.parent.load_state_dict(model.model.state_dict())
            self.actor.schedule_exploration(update)
            metrics = self.graphs[mode].run(moves, skill["tier"], seeds)
            self.last_batch = self.graphs[mode].batch
            self.stream.synchronize()
        return dict(mode=mode, starts=self.fields, decisions=metrics["decisions"],
                    rawDecisions=metrics["rawDecisions"], updates=int(metrics["epochs"] > 0),
                    moveOffered=metrics["moveOffered"], moveChosen=metrics["moveChosen"],
                    launchChosen=metrics["launchChosen"], moveUpdates=metrics["moveUpdates"],
                    moveKl=metrics["moveKl"], retentionSamples=metrics["retentionSamples"],
                    seconds=perf_counter()-start, kl=metrics["kl"])
