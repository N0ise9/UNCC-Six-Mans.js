"""GPU replay-start practice. Human inputs end at the reset, then every car acts."""
from math import log, pi
from time import monotonic
from typing import NamedTuple
import warnings

import numpy as np
import torch
import torch.nn.functional as F

import gpu_observations as obs
from gpu_fields import Fields
from gpu_match import HZ
from league_design_lessons import joint_raw
import league_memory
from league_precision import device_midpoint
from league_rewards import Reward
from league_senses import DeviceSenses
from match_freedom import _parameters


EXPLORE_TICKS = HZ  # One second of alternative decisions, then matched draws.


def legal_resets(frames):
    """The GPU public pose import creates fresh wheels. Require every car on the floor."""
    raw = frames[:, 16:].reshape(len(frames), -1, 21)
    q = raw[:, :, 6:10]
    level = ((q[..., :2]**2).sum(-1) < .003) & (np.abs((q*q).sum(-1)-1.) < .01)
    grounded = ((raw[:, :, 2] >= 14) & (raw[:, :, 2] <= 23) &
                (np.abs(raw[:, :, 5]) < 90) & (np.abs(raw[:, :, 10:12]) < 1.).all(-1))
    # Do not reset in a goal, in a collision or at the end of regulation.
    p = raw[:, :, :3]
    clear = ((np.abs(p[..., 0]) < 3890) & (np.abs(p[..., 1]) < 4920) &
             (np.abs(p[..., :2]).sum(-1) < 7800) & (np.linalg.norm(p-frames[:, None, 7:10], axis=-1) > 230))
    valid = (level & grounded & clear).all(-1) & (frames[:, 6] == 0) & (frames[:, 3] > 8)
    valid &= ((raw[..., 13] >= 0.) & (raw[..., 13] <= 100.)).all(-1)
    for i in range(1, p.shape[1]):
        valid &= (((p[:, i:i+1]-p[:, :i])**2).sum(-1) > 180**2).all(-1)
    valid &= (np.abs(frames[:, 8]) < 5000) & (frames[:, 9] > 85)
    valid &= (np.abs(frames[:, 8]+.2*frames[:, 11]) < 5200) | (np.abs(frames[:, 7]) > 930)
    return np.flatnonzero(valid)


def spaced_resets(frames, legal, count, seed):
    spaced = []
    for i in legal:
        if not spaced or frames[i, 0]-frames[spaced[-1], 0] >= .25:
            spaced.append(i)
    eligible = np.asarray(spaced)
    if len(eligible) < 4:
        return None
    # Never repeat starts to pad the batch. Include different parts of the game.
    rng = np.random.default_rng(seed)
    return rng.choice(eligible, min(count, len(eligible)), replace=False)


def reset_states(frames, pick, device):
    rows = torch.as_tensor(frames[pick], device=device)
    cars = rows[:, 16:].view(len(pick), -1, 21)
    from league_replay_air import _axes
    right_neg, up, front_neg = _axes(F.normalize(cars[..., 6:10], dim=-1)).unbind(-2)
    state = torch.cat((cars[..., :6], cars[..., 10:13], -front_neg, -right_neg, up, cars[..., 13:14]), -1)
    return torch.cat((rows[:, 7:16], state.flatten(1)), 1).contiguous(), rows[:, 3:6]


def starts(frames, count, seed, device, *, return_indices=False):
    pick = spaced_resets(frames, legal_resets(frames), count, seed)
    if pick is None:
        return None
    initial = reset_states(frames, pick, device)
    return (*initial, pick) if return_indices else initial


def exploration_logits(x, logits):
    """Calibrate 30 independent button draws per second for the large driver.

    Repeated low-probability launches can spend most of a match in the
    air. Sharpen only below-threshold starts on the ground. A deliberate
    launch, a hold, a release and an airborne second press keep their full
    probability. More consistent boost and slide draws reduce the noisy
    approaches that trigger extra flips. No threshold or cooldown changes.
    """
    jump = logits[:, 0]
    free = (x[:, 11] > .5) & (x[:, -12] < .5)
    jump = torch.where(free & (jump < 0.), 2.3*jump, jump)
    return torch.cat((jump[:, None], 1.6*logits[:, 1:]), -1)


def distribution(model, bias, x, history, actual=None, *, sources=None, competitive=None):
    """Likelihood of the sampled command, including conditional axes and unclipped noise."""
    raw, hidden = model(x, history)
    _, _, shift = _parameters(raw, torch.tanh)
    logits = shift+bias
    # Use the identical distribution to draw actions and to recompute
    # their PPO likelihood, including midpoints and coupled alternatives.
    if model.name == "large":
        logits = exploration_logits(x, logits)
    if actual is not None:
        buttons = actual[:, 5:]
    elif sources is None:
        buttons = torch.bernoulli(logits.sigmoid())
    else:
        # Common random numbers couple corresponding seats across copies.
        # Each seat still thresholds its own probabilities, then conditions
        # its analog distribution on the buttons it actually selected.
        uniform = torch.rand_like(logits).index_select(0, sources)
        buttons = (uniform < logits.sigmoid()).to(logits.dtype)
    if competitive is not None:
        if actual is not None or sources is not None:
            raise ValueError("Competitive seats are for regulation collection only")
        # Resolve all three switches BEFORE looking up their joint stick offsets,
        # just as the frozen exam and LAN driver do. No extra network pass.
        buttons = torch.where(competitive[:, None], (logits >= 0).to(logits.dtype), buttons)
    raw = joint_raw(model, hidden, raw, buttons)
    mean, scale, _ = _parameters(raw, torch.tanh)
    if actual is None:
        noise = torch.randn_like(mean)
        if sources is not None:
            noise = noise.index_select(0, sources)
        axes = mean+noise*scale.exp()
        if competitive is not None:
            axes = torch.where(competitive[:, None], mean, axes)
    else:
        axes = actual[:, :5]
    normal = -.5*((axes-mean)*(-scale).exp()).square()-scale-.5*log(2*pi)
    binary = F.binary_cross_entropy_with_logits(logits, buttons, reduction="none")
    return torch.cat((axes, buttons), -1), normal.sum(-1)-binary.sum(-1), raw[:, -1]


class Step(NamedTuple):
    x: torch.Tensor
    mid: torch.Tensor
    past: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    old: torch.Tensor
    value: torch.Tensor
    earned: torch.Tensor
    active: torch.Tensor
    refined: torch.Tensor
    terminal: torch.Tensor


@torch.no_grad()
def settle_demos(rows, settlements, gamma=.996):
    """Attach a score during forced absence to the last controllable action.

    Preserve the immediate event ledger and terminal masks. Only the first
    reset before the next active decision can settle the absence. Do not
    invent later outcomes or train a stale command from a closed PPO window.
    """
    if len(rows) < 2:
        return rows
    scores = torch.stack(settlements).reshape(len(rows), -1, 2)
    restart, amount = scores[..., 0].bool(), scores[..., 1]
    active = torch.stack([r.active for r in rows])
    terminal = torch.stack([r.terminal for r in rows])
    tick = torch.arange(len(rows), device=active.device)[:, None]
    # Search forward to a restart or a respawn. End-of-window is a cut.
    stop = torch.where(active | restart, tick, len(rows)-1).flip(0).cummin(0).values.flip(0)
    end = stop[1:]
    paid = amount.masked_fill(~restart | active, 0.).gather(0, end)
    lost = active[:-1] & terminal[:-1] & ~restart[:-1]
    correction = paid * lost * gamma**(end-tick[:-1])
    return [r._replace(earned=r.earned+bonus)
            for r, bonus in zip(rows[:-1], correction, strict=True)] + [rows[-1]]


def advantage(rollout, bootstrap, gamma=.992, trace=.96):
    # A fixed rollout cutoff is a truncation. A completed play or a lost
    # vehicle cannot borrow future credit from the next reset.
    running = torch.zeros_like(bootstrap)
    values = []
    for row in reversed(rollout):
        follow = (~row.terminal).float()*gamma
        residual = row.earned + follow*bootstrap-row.value
        running = (residual + follow*trace*running)*row.active
        values.append(running)
        bootstrap = row.value
    return torch.cat(values[::-1])


def learn(student, rollout, bootstrap):
    with torch.no_grad():
        a = advantage(rollout, bootstrap)
        data = Step(*(torch.cat(v) for v in zip(*rollout, strict=True)))
        ids = data.active.nonzero().flatten()
        if len(ids) < 2:
            return 0
        returns = a + data.value
        a = (a-a[ids].mean())/a[ids].std().clamp_min(.001)
    for _ in range(2):
        for i in ids[torch.randperm(len(ids), device=ids.device)].split(4096):
            model, prior = student.model, student.bias
            _, main, value = distribution(model, prior, data.x[i], data.past[i], data.a[i])
            _, mid, _ = distribution(model, prior, data.mid[i], data.past[i], data.b[i])
            diff = main + mid*data.refined[i] - data.old[i]
            ratio = diff.clamp(-10, 10).exp()
            loss = -torch.minimum(a[i]*ratio, a[i]*ratio.clamp(.82, 1.18)).mean()
            loss = loss+.5*F.smooth_l1_loss(value, returns[i])
            # Stop the second pass if prior minibatches moved the policy too far.
            if (ratio-1.-diff).mean().detach() > .04:
                return len(ids)
            student.reinforce(loss)
    return len(ids)


class _ActionGraph:
    """One exact-size stochastic forward, shared by main and midpoint calls."""

    def __init__(self, student, observation, history, coupled=False):
        self.x = torch.zeros_like(observation)
        self.history = torch.zeros_like(history)
        self.sources = torch.arange(len(history), device=history.device) if coupled else None
        self.model, self.bias = student.model, student.bias
        self.owner = torch.cuda.current_stream(history.device)
        self.storage = self._addresses()
        # Capture on the arena stream. Warmup must not advance either the
        # training generator or the first sampled command of this handover.
        with torch.random.fork_rng(devices=[history.device]):
            for _ in range(3):
                distribution(self.model, self.bias, self.x, self.history, sources=self.sources)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.owner):
                self.output = distribution(self.model, self.bias, self.x, self.history, sources=self.sources)

    def _addresses(self):
        return tuple(v.data_ptr() for v in (*self.model.parameters(), *self.model.buffers(), self.bias))

    def compatible(self, student, history, coupled=False):
        # Ordinary optimizer updates write in place and are visible to the
        # captured kernels. Replacing the policy or its storage is different.
        return (self.model is student.model and self.bias is student.bias
                and (self.sources is not None) == coupled
                and self.owner == torch.cuda.current_stream(history.device)
                and self.history.shape == history.shape and self.history.dtype == history.dtype
                and self.storage == self._addresses())

    def sample(self, observation, history):
        self.x.copy_(observation)
        self.history.copy_(history)
        self.graph.replay()
        # The next call reuses the output storage, even on the same tick.
        return tuple(v.clone() for v in self.output)


class _Rollout:
    """A reusable pair of environment steps with a real policy call between them.

    The graph sees fixed addresses. Short batches occupy the prefix of a field
    pool and the rest coast in isolated arenas. They never reach the models,
    random action draws, PPO, traces or counters.
    """
    def __init__(self, fields):
        f = self.f = fields
        self.settlements = None
        self.graphs = None
        self.action_graph = None
        self.memory = obs.History(f.cars)
        self.extras = DeviceSenses(f.cars)
        self.score = Reward(f)
        self.constants = obs._constants(f.device, f.c)
        self.clock = f.ball.new_zeros((f.n, 3))
        self.remaining = f.ball.new_zeros(f.n)
        self.live = torch.ones(f.n, dtype=torch.bool, device=f.device)
        self.seeds = torch.arange(f.n, device=f.device)
        self.previous, self.controls, self.extra = (f.cars.new_zeros(f.n, f.c, 8) for _ in range(3))
        self.x = self._observe()

    def load(self, state, clock, seed, previous=None, prior=None):
        f = self.f
        used = len(state)
        if previous is not None and (previous.shape != (used, f.c, 8) or previous.dtype != state.dtype
                                     or previous.device != state.device):
            raise ValueError("Wrong previous controls for simulation seats")
        # Spare arenas have independent physics and receive zero controls.
        if len(state) < f.n:
            state = torch.cat((state, state[:1].expand(f.n-len(state), -1)))
        f.load_device(state, seed)
        if not (f.cars.isfinite().all() & f.ball.isfinite().all()):
            raise ValueError("Inconsistent replay reset")
        self.clock[:len(clock)].copy_(clock)
        self.remaining.copy_(self.clock[:, 0])
        self.seeds.copy_(torch.arange(f.n, device=f.device)+seed)
        self.live.fill_(True)
        self.previous.zero_()
        if previous is not None:
            self.previous[:used].copy_(previous)
        self.controls.zero_()
        self.extra.zero_()
        self.memory.reset(self.live)
        self.memory.cursor.zero_()
        self.extras.reset(self.live)
        self.score.reset()
        self.x.copy_(self._observe())
        if previous is not None:
            # Observation history deliberately has zero age on import. Restore
            # its command fields only, leaving all physics deltas unobserved.
            known = previous.ne(0).any(-1)
            if prior is not None:
                known |= prior[..., -1].gt(0).any(-1).view_as(known)
            held = 2*previous[..., 5:]-1.
            streak = held[..., 0]*(2./HZ)*known
            self.memory.jump[:used].copy_(streak)
            start = obs.BASE_WIDTH+obs.V3_WIDTH
            recent = torch.cat((previous[..., :5], held, torch.ones_like(held), streak[..., None]), -1)
            self.x[:used, :, start:start+12] = recent*known[..., None]

    def _observe(self):
        f = self.f
        features = obs.observe(f.cars, f.ball, f.pads, self.previous, scores=self.clock[:, 1:3]+f.scores,
                               remaining=self.remaining, touched=f.touched,
                               kickoff=torch.zeros_like(self.live), history=self.memory)
        self.extras.write(features, f.cars, f.ball)
        return features

    def _first(self):
        f = self.f
        self.active = self.live[:, None] & (f.cars[..., 18] < .5)
        f.half_step(self.controls, False)
        self.dodged = f.events[..., 4].bool()
        self.refined = self.active & (f.cars[..., 18] < .5) & ~f.scores.any(-1, keepdim=True)
        self.mid = device_midpoint(self.x, f, self.controls, self.constants[0])

    def _second(self):
        f = self.f
        final = self.final = torch.where(self.refined[..., None], self.extra, self.controls)
        f.half_step(final, True)
        goal = f.scores.any(-1)
        # Physics counts new goals only. Use the replay's score for lead credit.
        # Preserve the scoring side before reset for independent paired tests.
        self.scoring_side = f.scores[:, 0]-f.scores[:, 1]
        late = f.events[..., 4].bool() & ~self.dodged
        used = torch.cat((torch.where(late[..., None], final[..., :5], self.controls[..., :5]),
                          torch.maximum(self.controls[..., 5:], final[..., 5:])), -1)
        # The Brain samples these before a goal resets the field. The credits
        # come from actual physics, never from the rest of the recorded game.
        self.events, self.cars = f.events.clone(), f.cars.clone()
        # Preserve the scoring touch before the field resets on a goal.
        self.touches = f.touched.clone()
        self.earned = self.score.step(f, f.scores, torch.zeros_like(f.scores), goal,
                                      torch.zeros_like(goal), self.x, used, late_pitch=final[..., 2],
                                      first_dodge=self.dodged, boost_commands=(self.controls, final, self.mid),
                                      scoreboard=self.clock[:, 1:3]+f.scores)
        self.live.logical_and_(~goal)
        self.end = (~self.live[:, None]) | (f.cars[..., 18] > .5)
        self.previous.copy_(final)
        self.previous[..., 0].copy_(f.pedal)
        self.previous.masked_fill_((self.end | ~self.active)[..., None], 0.)
        f.reset(goal.byte()*2, self.seeds)
        self.seeds.add_(1)
        self.memory.reset(goal)
        self.extras.reset(goal)
        self.x.copy_(self._observe())

    def capture(self):
        # Warm up with inert inputs. No optimizer, model or RNG is involved.
        # The caller always reloads the actual scene after this.
        self._first()
        self._second()
        first, second = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(first, stream=self.f.stream):
            self._first()
        with torch.cuda.graph(second, stream=self.f.stream):
            self._second()
        self.graphs = first, second

    def sampler(self, students, history, tails=None, *, coupled=False):
        if (not self.graphs or len(students) != 1 or not 0 < len(history) <= self.f.n*self.f.c
                or not history.is_cuda or self.action_graph is False):
            return None
        student, = students.values()
        if student.model.name != "large" or not student.capture:
            return None
        # Partially occupied fields still have 192 policy calls per handover.
        # Key by real seats only. Spare fields must consume no random draws.
        seats = len(history)
        if seats < self.f.n*self.f.c:
            if tails is None:
                return None
            graph = tails.pop(seats, None)
            if graph is not None and graph.compatible(student, history, coupled):
                tails[seats] = graph
                return graph
            if torch.cuda.mem_get_info(history.device)[0] < 3*2**30:
                return None
            # One small LRU across all modes. Preserve the full-size graph in
            # each arena even when the next replay has a different seat count.
            if len(tails) >= 3:
                tails.pop(next(iter(tails)))
            try:
                graph = _ActionGraph(student, self.x.flatten(0, 1)[:seats], history, coupled)
            except (RuntimeError, NotImplementedError, MemoryError) as exc:
                warnings.warn(f"Using eager handover controls for {seats} seats: {exc}")
                return None
            tails[seats] = graph
            return graph
        if self.action_graph is not None and not self.action_graph.compatible(student, history, coupled):
            self.action_graph = None
        if self.action_graph is None:
            if torch.cuda.mem_get_info(history.device)[0] < 2*2**30:
                return None
            try:
                self.action_graph = _ActionGraph(student, self.x.flatten(0, 1), history, coupled)
            except (RuntimeError, NotImplementedError, MemoryError) as exc:
                warnings.warn(f"Using eager handover controls after graph capture failed: {exc}")
                self.action_graph = False
                return None
        return self.action_graph

    def advance(self, act, history, n, tick, trace):
        if trace is not None:
            trace.before(self.f, self.clock)
        # Keep the real inputs alive for the backward pass. All other graph
        # scratch storage will be overwritten on the next replay.
        x = self.x[:n].clone()
        action, prob, value = act(x)
        self.controls[:n].copy_(action.clamp(-1, 1))
        if self.graphs is None:
            self._first()
        else:
            self.graphs[0].replay()
        mid = self.mid[:n].clone()
        extra, chance, _ = act(mid)
        self.extra[:n].copy_(extra.clamp(-1, 1))
        self.remaining.copy_((self.clock[:, 0]-(tick+1)/15.).clamp_min(0.))
        if self.graphs is None:
            self._second()
        else:
            self.graphs[1].replay()
        if trace is not None:
            trace.after(self, self.score, self.final)
        if self.settlements is not None:
            self.settlements.append(self.score.settlement[:n].clone())
        earned, active, refined, end = (v[:n].flatten().clone() for v in
                                        (self.earned, self.active, self.refined, self.end))
        return Step(x.flatten(0, 1), mid.flatten(0, 1), history, action.flatten(0, 1),
                    extra.flatten(0, 1), prob+chance*refined, value, earned, active, refined, end)

    def close(self):
        self.graphs = self.action_graph = None
        self.f.__exit__(None, None, None)


class Practice:
    def __init__(self, *, graphs=True):
        self.pool = {}
        self.tails = {}
        self.graphs = graphs
        self.stream = None

    def close(self):
        self.tails.clear()
        for batch in self.pool.values():
            batch.close()
        self.pool.clear()

    def _batch(self, size, n, group_count, seed):
        # Keep at most one fixed-capacity batch per mode during a round.
        allow = self.graphs and n <= 64*group_count and torch.cuda.mem_get_info()[0] >= 3*2**30
        if not allow:
            self.tails.clear()
        capacity = 64*group_count if allow else n
        old = self.pool.get(size)
        if old is not None:
            if old.f.n == capacity:
                return old
            self.pool.pop(size).close()
        f = Fields(capacity, size, seed)
        try:
            batch = _Rollout(f)
            if allow:
                batch.capture()
        except (RuntimeError, NotImplementedError, MemoryError) as exc:
            f.__exit__(None, None, None)
            if not allow:
                raise
            # A failed capture cannot discard a scene. Recreate the fields
            # because an interrupted capture may leave a half-step pending.
            print(f"GPU practice graph unavailable, continuing in eager mode ({type(exc).__name__}).")
            self.graphs = False
            return self._batch(size, n, group_count, seed)
        self.pool[size] = batch
        return batch

    @torch.no_grad()
    def play(self, students, size, initial, seed, ticks, trace=None, *, prior=None, sources=None, previous=None,
             review=None, scores=None, credits=None, trajectory=None, lineup=None, evaluation=False):
        caller = torch.cuda.current_stream()
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=caller.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            try:
                return self._play(students, size, initial, seed, ticks, trace, prior, sources, previous,
                                  review, scores, credits, trajectory, lineup, evaluation)
            finally:
                # All model updates and the reader run on the caller's stream.
                self.stream.synchronize()

    def _play(self, students, size, initial, seed, ticks, trace, prior=None, sources=None, previous=None,
              review=None, scores=None, credits=None, trajectory=None, lineup=None, evaluation=False):
        state, clock = initial
        seats = len(state)*size*2
        groups = {name: slice(i*seats, (i+1)*seats) for i, name in enumerate(students)}
        n = len(state)*len(groups)
        shape, = {getattr(s.model, "history_shape", (6, 32)) for s in students.values()}
        if prior is not None and (prior.shape != (n*size*2, *shape) or prior.dtype != state.dtype
                                  or prior.device != state.device):
            raise ValueError("Wrong replay history for simulation seats")
        history = state.new_zeros((n*size*2, *shape)) if prior is None else prior
        if sources is not None and (len(groups) != 1 or sources.shape != (2, seats)
                                    or sources.dtype != torch.long or sources.device != state.device):
            raise ValueError("Wrong replay sampling map for simulation seats")
        if review is not None and (sources is not None or len(groups) != 1):
            raise ValueError("Deterministic review requires one driver and no sampling map")
        if evaluation and lineup is None:
            raise ValueError("Missing evaluation lineup")
        if lineup is not None and (sources is not None or review is not None or len(groups) != 1):
            raise ValueError("Mixed teams require a single focal policy without review overrides")
        held_out = review is not None or evaluation
        # Reuse the previous four-way probe's fields for smaller reviews,
        # even if the free-memory threshold changed since the probe.
        batch = self.pool.get(size) if held_out else None
        if batch is None or batch.f.n < n:
            batch = self._batch(size, n, len(groups), seed)
        batch.load(state.repeat(len(groups), 1), clock.repeat(len(groups), 1), seed, previous, prior)
        # Keep the physics graphs. A held-out review must never create, replace
        # or replay a stochastic action graph, even on the midpoint calls.
        sampler = None if held_out or lineup is not None else batch.sampler(
            students, history, self.tails, coupled=sources is not None)
        draw_map = None

        def act(x):
            nonlocal midpoint
            if lineup is not None:
                # Each half step observes the live field. Previous contains
                # only the final command of the last complete decision.
                a, p, v = lineup(x.flatten(0, 1), history, batch.f, batch.previous[:n], t, midpoint)
                midpoint = True
                return a.view(n, size*2, 8), p, v
            if review is not None:
                a = review(x.flatten(0, 1), history)
                empty = x.new_zeros(seats)
                return a.view(n, size*2, 8), empty, empty
            if sampler is not None:
                a, p, v = sampler.sample(x.flatten(0, 1), history)
                return a.view(n, size*2, 8), p, v
            output = [distribution(s.model, s.bias, x.flatten(0, 1)[groups[name]], history[groups[name]],
                                   sources=draw_map)
                      for name, s in students.items()]
            a, p, v = (torch.cat(values) for values in zip(*output, strict=True))
            return a.view(n, size*2, 8), p, v

        rollout, touches = [], []
        batch.settlements = [] if not held_out and "large" in students else None
        for t in range(ticks):
            midpoint = False
            if sources is not None and t in (0, EXPLORE_TICKS):
                # Rebind both main and midpoint calls on each handoff and
                # at the end of the intervention, even on cached graphs.
                draw_map = sources[int(t == EXPLORE_TICKS)]
                if sampler is not None:
                    sampler.sources.copy_(draw_map)
            row = batch.advance(act, history, n, t, trace)
            if scores is not None:
                scores.append(batch.scoring_side[:n].clone())
            if credits is not None:
                credits.append(batch.score.credits[:n].clone())
            if trajectory is not None:
                touches.append(batch.touches[:n].ne(0))
                if trajectory.get("checkDodgeAt") == t:
                    trajectory["firstDodge"] = batch.dodged[:n].clone()
                    trajectory["anyDodge"] = batch.events[:n, :, 4].bool()
            rollout.append(row)
            history = league_memory.advance(
                history, row.x, row.terminal | ~row.active, active=row.active,
                done=(~batch.live[:n])[:, None].expand(n, 2*size).flatten())
        if trajectory is not None:
            # A post-step safety check needs the actual last state. Never use
            # this observation for training an extra, unexecuted command.
            trajectory.update(end=batch.x[:n].flatten(0, 1).clone(), touches=torch.stack(touches))
        if held_out:
            return rollout, {}  # No bootstrap for these evaluation-only rows.
        if batch.settlements:
            rollout = settle_demos(rollout, batch.settlements)
            batch.settlements = None
        x = batch.x[:n].flatten(0, 1)
        return rollout, {name: (g, students[name].model(x[g], history[g])[0][:, -1])
                         for name, g in groups.items()}

    def practice(self, students, frames, seed, *, count=64, ticks=60, seconds=None, viewer=None):
        size = int(frames[0, 1])
        initial = starts(frames, count, seed, next(iter(students.values())).bias.device)
        if initial is None:
            return {}
        trace = None
        if viewer:
            from league_brain import DesignTrace
            target, name, scene = viewer
            fields = len(initial[0])
            field = tuple(students).index(name)*fields + scene%fields
            trace = DesignTrace(target, name, field, (scene//len(students))%2, size)
        start = monotonic()
        rollout, ends = self.play(students, size, initial, seed, ticks, trace)
        torch.cuda.synchronize()
        cost = (monotonic()-start)/len(students)
        if trace is not None:
            trace.publish(students[trace.name], rollout)
        steps = {}
        for name, student in students.items():
            start = monotonic()
            g, bootstrap = ends[name]
            turns = [Step(*(v[g] for v in turn)) for turn in rollout]
            steps[name] = learn(student, turns, bootstrap)
            if seconds is not None:
                torch.cuda.synchronize()
                seconds[name] = cost+monotonic()-start
        return steps
