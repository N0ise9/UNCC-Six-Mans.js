"""Supervise the deployed direct driver. Future physics is a target, never an input."""
from copy import deepcopy
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

import league_play_targets as plays
from match_freedom import HIDDEN, _parameters
from match_policy import BASE_WIDTH
from neural_features import V3_WIDTH

SOURCE_WEIGHT = {"pro": 1., "ssl": .95, "elite": .65}
FORECAST = 9 + 9 + 15 + 5
BATCH = 4096


class Lesson(NamedTuple):
    x: torch.Tensor
    actions: torch.Tensor
    future: torch.Tensor
    weight: torch.Tensor
    play: torch.Tensor


def _future(rows, cars):
    """Team-relative trajectories, nearby cars and likely next personal contact."""
    n, c = cars.shape[:2]
    t, segment = rows[:, 0].contiguous(), rows[:, 2]
    pos, ball = cars[..., :3], rows[:, None, 7:10]
    direction = rows.new_ones(c, 3)
    direction[c//2:, :2] = -1.
    result = []

    def later(seconds):
        at = torch.searchsorted(t, t+seconds).clamp_max(n-1)
        ok = (segment == segment[at]) & ((t[at]-t-seconds).abs() <= .075)
        return at, ok

    for seconds in (.25, 1., 3.):
        at, ok = later(seconds)
        for p, speed in ((pos, 2300.), (ball, 4600.)):
            delta = (p[at]-p)*direction/(speed*seconds)
            result.append(delta.masked_fill(~ok[:, None, None], torch.nan))

    # Order the other seats by current distance within team, then opponent.
    distance = torch.cdist(pos, pos, compute_mode="donot_use_mm_for_euclid_dist")
    team = direction[:, 0]
    distance += (team[:, None] != team)*25000.
    distance.diagonal(dim1=-2, dim2=-1).fill_(torch.inf)
    order = distance.argsort(-1)[..., :-1]
    at, ok = later(1.)
    others = (pos[at]-pos)[torch.arange(n, device=rows.device)[:, None, None], order]
    others = others*direction[:, None]/2300.
    result.append(F.pad(others.flatten(2).masked_fill(~ok[:, None, None], torch.nan),
                        (0, (6-c)*3), value=torch.nan))

    # Strong impulses near a single car are evidence of a touch. Skip ambiguous
    # bounces and 50/50s instead of teaching a guessed attribution.
    gap = (pos-ball).norm(dim=-1)
    contact, possible = plays.impacts(rows, gap)
    idx = torch.arange(n, device=rows.device)[:, None]
    # A contested impulse can establish neither a touch nor a miss for
    # nearby players. Preserve negatives for cars well away from it.
    ambiguous = (possible & ~contact.any(1))[:, None] & (gap < 325.)
    events = torch.cat((contact, ambiguous), 1)
    first = torch.where(events, idx, n).T.contiguous().flip(1).cummin(1).values.flip(1).T
    hit, unknown = first.chunk(2, 1)
    safe = hit.clamp_max(n-1)
    dt = t[safe]-t[:, None]
    soon = (dt<=1.) & (hit<n) & (segment[safe]==segment[:, None])
    uncertain = unknown.clamp_max(n-1)
    unclear = ((unknown < n) & (t[uncertain]-t[:, None] <= 1.)
               & (segment[uncertain] == segment[:, None]))
    # A later clean hit proves at least one touch, but not its first time.
    first_known = soon & (hit < unknown)
    _, ok = later(1.)
    known = soon | (ok[:, None] & ~unclear)
    result.extend([soon.float().masked_fill(~known, torch.nan).unsqueeze(-1),
                   dt.masked_fill(~first_known, torch.nan).unsqueeze(-1)])
    at, ok = later(.25)
    # The unconditional trajectory above still includes every redirect.
    # Only credit this touch's own flight until another possible contact.
    touches = possible.cumsum(0, dtype=torch.int32)
    isolated = ok & (touches[at] == touches)
    flight = (ball[at[safe], 0]-ball[safe, 0])*direction/1150.
    result.append(flight.masked_fill(~(first_known & isolated[safe])[..., None], torch.nan))
    play = plays.targets(rows, cars, gap, direction, contact, possible, dt, soon, later)
    return torch.cat(result, -1), play


def _targets(rows, *, infer_air=True):
    from league_replay_air import infer
    from league_replay_mechanics import align
    cars = rows[:, 16:].view(len(rows), -1, 21)
    buttons = cars[..., 16:19].clone()
    # Active dodge/double jump flags may span many frames. Only the rising
    # edge is evidence for a second press. Do not label a held dodge as jump.
    other = cars[..., 19:21]
    new = ((other > .5) & (other.roll(1, 0) == 0)).any(-1)
    new &= (rows[:, 2] == rows[:, 2].roll(1))[:, None]
    new[:1].zero_()
    buttons[..., 0].masked_fill_(new, 1.)
    # The architecture search reconstructs all three air axes after jump
    # alignment. The alignment itself only reads button and physics data.
    air = infer(rows, rows.device) if infer_air else torch.full_like(buttons, torch.nan)
    actions = align(rows, cars, torch.cat((cars[..., 14:16], air, buttons), -1))
    future, play = _future(rows, cars)
    return actions, future, play


class _TargetGraph:
    """Reuse a fixed launch for movement labels. No new physics is inferred
    beyond the last packet. Duplicate the last timestamp and state so an
    out-of-range lookahead clamps to exactly the same values as eager mode.
    """
    capacity = 12288

    def __init__(self, rows):
        self.owner = torch.cuda.current_stream(rows.device)
        self.rows = rows.new_zeros(self.capacity, rows.shape[1])
        stream = torch.cuda.Stream(rows.device)
        stream.wait_stream(self.owner)
        with torch.cuda.stream(stream):
            _targets(self.rows)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.results = _targets(self.rows)
        self.owner.wait_stream(stream)

    def run(self, rows):
        n = len(rows)
        self.rows[:n].copy_(rows)
        self.rows[n:].copy_(rows[-1:])
        self.graph.replay()
        # Several games can be waiting for a joint optimization pass.
        return tuple(v[:n].clone() for v in self.results)


_TARGETS = {}


def targets(rows):
    if not rows.is_cuda or not 256 <= len(rows) <= _TargetGraph.capacity:
        return _targets(rows)
    key = rows.device, rows.shape[1]
    if key not in _TARGETS:
        if torch.cuda.mem_get_info(rows.device)[0] < 2 * 2**30:
            return _targets(rows)
        try:
            _TARGETS[key] = _TargetGraph(rows)
        except (RuntimeError, NotImplementedError, MemoryError):
            _TARGETS[key] = None
    graph = _TARGETS[key]
    if graph is not None and graph.owner == torch.cuda.current_stream(rows.device):
        return graph.run(rows)
    return _targets(rows)


@torch.no_grad()
def lesson(frames, source, device):
    from league_replay_features import encode
    rows = torch.as_tensor(frames, device=device)
    x = encode(frames, device, rows=rows)
    n, c = x.shape[:2]
    actions, future, play = targets(rows)
    if not (torch.isfinite(x).all() & ~actions.isinf().any() & ~future.isinf().any()
            & ~play.isinf().any() & torch.isfinite(play[..., :plays.LABELS]).all()):
        raise ValueError("Nonfinite replay observation or target")
    return Lesson(x.flatten(0, 1), actions.flatten(0, 1), future.flatten(0, 1),
                  x.new_full((n*c,), SOURCE_WEIGHT[source]), play.flatten(0, 1))


def combine(games):
    if len(games) == 1:
        return games[0]
    return Lesson(*(torch.cat(part) for part in zip(*games, strict=True)))


def mask_history(x, keep):
    """The main decision and the midpoint carry previous inputs separately."""
    x[:, -17:-9] *= keep
    start = BASE_WIDTH+V3_WIDTH
    x[:, start:start+12] *= keep


def known_controls(x):
    """Model the missing previous air axes as a known neutral command.

    Check the same decisions with the availability flag used by live drivers.
    No extra label or future sample is available, even for airborne cars.
    """
    start = BASE_WIDTH+V3_WIDTH
    recent = x[:, start:start+12]
    recent[:, 10] = recent[:, :10].any(1)


def perturb_history(x, probability=.85, *, order=None, preserve_buttons=False):
    """Train recovery from a different last command.

    Zeroing input alone creates a recognizable missing-data token. Swapping in
    another seat's actual command keeps the previous-control fields realistic.
    During large-driver timing lessons, a held button must never appear to
    start or stop just because the previous controls were perturbed.
    """
    i = torch.randperm(len(x), device=x.device) if order is None else order
    swap = torch.rand((len(x), 1), device=x.device) < probability
    start = BASE_WIDTH+V3_WIDTH
    recent = x[:, start:start+12]
    previous = x[:, -17:-9]
    known = recent[:, :11].any(1, keepdim=True)
    replace = swap & known & known[i]
    if preserve_buttons:
        # Preserve the signed buttons and jump duration at the main tick,
        # plus the distinct immediate button states at each midpoint.
        recent[:, :2] = torch.where(replace, recent[i, :2], recent[:, :2])
        recent[:, 8:10] = torch.where(replace, recent[i, 8:10], recent[:, 8:10])
        previous = previous[:, :5]
    else:
        recent.copy_(torch.where(replace, recent[i], recent))
    # The old flag identified swapped commands exactly. Draw availability
    # and the synthetic axes independently of whether the history was swapped.
    # Include neutral air controls, common when driving on the ground.
    air = torch.rand((len(x), 1), device=x.device)
    recent[:, 10:11] = known & (air < .5)
    recent[:, 2:5] = torch.where(known & (air < .25), torch.rand_like(recent[:, 2:5])*2-1, 0.)

    # At a tactical boundary these are two encodings of the same command.
    # A midpoint instead receives the newer command since that boundary.
    command = recent[:, :5] if preserve_buttons else torch.cat((recent[:, :5], recent[:, 5:8] > 0), 1)
    midpoint = torch.where(swap, previous[i], previous)
    mid_air = torch.rand((len(x), 1), device=x.device) < .25
    midpoint[:, 2:5] = torch.where(mid_air, torch.rand_like(midpoint[:, 2:5])*2-1, 0.)
    previous.copy_(torch.where(x[:, 193:194] > .5, midpoint, command))


def _counts(raw, bias, y):
    """Aggregate denominators before computing rates. Never count missing labels."""
    mean, _, shift = _parameters(raw, torch.tanh)
    analog = (mean[:, :2].clamp(-1., 1.)-y[:, :2]).abs()
    press = shift+bias >= 0
    valid = y[:, 5:].isfinite()
    target = y[:, 5:] > .5
    return torch.cat((analog.nansum(0), analog.isfinite().sum(0),
                      (press & target).sum(0), (press & valid).sum(0), target.sum(0)))


def scores(counts):
    if not counts:
        return None
    s = [sum(col) for col in zip(*counts, strict=True)]
    if not min(s[2:4]) or not min(s[10:13]):
        return None
    throttle, steer = [err/n for err, n in zip(s[:2], s[2:4])]
    jump, boost, slide = [200*s[i]/max(1, s[i+3]+s[i+6]) for i in range(4, 7)]
    # Equal influence for each action. Never pressing a button earns zero F1.
    value = (200.-50.*(throttle+steer)+jump+boost+slide)/5
    return dict(throttle=round(throttle, 5), steer=round(steer, 5), jumpF1=round(jump, 3),
                boostF1=round(boost, 3), slideF1=round(slide, 3), score=round(value, 3))


class Imitation:
    """Training-only prediction heads on the shared, deployed driver."""
    def __init__(self, driver, saved=None):
        self.driver = driver
        self.device = driver.bias.device
        self.original = deepcopy(driver.model).requires_grad_(False)
        self.candidate = deepcopy(self.original)
        self.head = nn.Linear(HIDDEN, FORECAST).to(self.device)
        self.params = list(driver.model.parameters())+list(self.head.parameters())
        self.trunk = driver.model[:-1]
        self.positive = driver.bias.new_tensor([6., 1.6, 4.])
        self.fast = None
        self.probe = None
        self.optimizer = torch.optim.Adam(self.params, lr=.00025)
        if saved:
            self.original.load_state_dict(saved["original"])
            self.candidate.load_state_dict(saved["candidate"])
            self.head.load_state_dict(saved["head"])
        # Older replay runs have trained Adam moments on every existing
        # parameter. Restore them before appending the new head to that group.
        self.play_head = nn.Linear(HIDDEN, plays.WIDTH).to(self.device)
        with torch.no_grad():
            self.play_head.weight.zero_()
            self.play_head.bias.zero_()
        if saved and "playHead" not in saved:
            self.optimizer.load_state_dict(saved["optimizer"])
        extra = list(self.play_head.parameters())
        self.params.extend(extra)
        self.optimizer.param_groups[0]["params"].extend(extra)
        if saved and "playHead" in saved:
            self.play_head.load_state_dict(saved["playHead"])
            self.optimizer.load_state_dict(saved["optimizer"])

    def state(self):
        return dict(original=self.original.state_dict(), candidate=self.candidate.state_dict(),
                    head=self.head.state_dict(), playHead=self.play_head.state_dict(),
                    optimizer=self.optimizer.state_dict())

    @torch.no_grad()
    def update_candidate(self):
        # Keep Adam on the full-rate learner. Smooth the weights used for
        # export and independent play once per accepted wave, never per frame.
        for target, current in zip(self.candidate.parameters(), self.driver.model.parameters(), strict=True):
            target.lerp_(current, .025)

    @torch.no_grad()
    def evaluate(self, data):
        return [_counts(model(data.x), self.driver.bias, data.actions).tolist()
                for model in (self.candidate, self.original)]

    def _backward(self, data, count, order=None):
        x, y, z, weight, play = data
        anchor = self.original(x)
        perturb_history(x, order=order)
        hidden = self.trunk(x)
        raw = self.driver.model[-1](hidden)
        mean, _, shift = _parameters(raw, torch.tanh)
        known = y.isfinite()
        target = y.nan_to_num()
        analog = F.smooth_l1_loss(mean, target[:, :5], beta=.18, reduction="none")
        axes = analog*known[:, :5]
        # Avoid saturated tanh gradients locking an axis at full travel.
        latent = torch.atanh(target[:, :2].clamp(-1, 1)/1.1)
        unstick = ((raw[:, :2]-latent).abs()*known[:, :2]).sum(1)
        buttons = F.binary_cross_entropy_with_logits(
            shift+self.driver.bias, target[:, 5:], pos_weight=self.positive, reduction="none")
        # Preserve unobserved air controls, noise scales and critic.
        keep = (raw-anchor).square()
        preserve = (keep[:, 2:5]*~known[:, 2:5]).mean(1)+keep[:, 5:10].mean(1)+keep[:, 13]
        prediction = self.head(hidden)
        forecast = F.smooth_l1_loss(prediction, z.nan_to_num(), beta=.2,
                                    reduction="none")*z.isfinite()
        motion = (forecast[:, :18].mean(1)+forecast[:, 18:33].mean(1)
                  +forecast[:, 33:].sum(1))
        tactical = plays.objective(self.play_head(hidden), play[:, plays.LABELS:])
        controls = (axes[:, :2].sum(1)+.18*axes[:, 2:].sum(1)+.08*unstick
                    +.55*(buttons*known[:, 5:]).sum(1))
        # Preserve source weights and overall control-loss scale. Repeated
        # packets still teach holding an input and following the other cars.
        priority = play[:, plays.PRIORITY]
        normalized = priority*(weight.sum()/(priority*weight).sum().clamp_min(1.e-6))
        # Leave most of the original all-frame behavior cloning intact.
        # In particular, an isolated press already receives positive-class
        # weighting. Do not let rare examples drown out learning to release.
        focus = .6+.4*normalized
        loss = controls*focus+.3*motion+.08*tactical+.025*preserve
        self.optimizer.zero_grad(set_to_none=True)
        ((loss*weight).sum()/count).backward()
        norm = nn.utils.clip_grad_norm_(self.params, 1.)
        return norm.isfinite()

    def fit(self, data, passes):
        n = len(data.x)
        # Sample across the games before augmentation. An odd stride avoids
        # always selecting the same side or decision phase. Never save rows.
        self.probe = data.x[::(n//64 | 1)][:64].detach().clone()
        batches = 0
        if self.fast is None and self.device.type == "cuda":
            if torch.cuda.mem_get_info(self.device)[0] >= 512*2**20:
                self.fast = _BatchGraph(self, data)
        if self.fast is not None:
            self.fast.rate.fill_(self.optimizer.param_groups[0]["lr"])
        # Keep all tails, spreading the examples evenly across minibatches.
        for _ in range(passes):
            perm = torch.randperm(n, device=self.device)
            for ids in perm.chunk((n+BATCH-1)//BATCH):
                if self.fast is None:
                    if not self._backward(Lesson(*(v[ids] for v in data)), len(ids)):
                        raise FloatingPointError("Nonfinite replay gradient")
                    self.optimizer.step()
                else:
                    self.fast.step(data, ids)
                batches += 1
        if self.fast is not None and self.fast.blocked:
            raise FloatingPointError("Nonfinite replay gradient")
        return batches


class _BatchGraph:
    """One CUDA launch for the actor, teacher, forecasts, backprop and Adam.

    The final minibatch uses exactly the original number of examples. Padding
    has zero weight and is never sampled as a previous command. A sticky
    GPU flag skips a bad update and every following one until Python raises.
    No host synchronization is needed between minibatches.
    """
    def __init__(self, learner, sample):
        device = learner.device
        self.batch = Lesson(*(v.new_zeros((BATCH, *v.shape[1:])) for v in sample))
        self.order = torch.zeros(BATCH, device=device, dtype=torch.long)
        self.count = torch.ones((), device=device)
        self.rate = torch.zeros((), device=device)
        self.blocked = torch.ones((), device=device)
        # Bind the existing Adam moments, including those from older CPU-step
        # checkpoints. A new optimizer has no state until its first batch.
        for p in learner.params:
            v = learner.optimizer.state[p]
            if not v:
                v.update(step=torch.zeros((), device=device), exp_avg=torch.zeros_like(p),
                         exp_avg_sq=torch.zeros_like(p))
            else:
                v["step"] = v["step"].to(device)
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._train(learner)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self._train(learner)
            # Preserve the captured buffers across intervening PPO updates.
            self.gradients = [p.grad for p in learner.params]
            self.blocked.zero_()
        torch.cuda.current_stream(device).wait_stream(stream)

    def _train(self, learner):
        from torch.optim.adam import adam
        valid = learner._backward(self.batch, self.count, self.order)
        self.blocked.logical_or_(~valid)
        group, = learner.optimizer.param_groups
        state = [learner.optimizer.state[p] for p in learner.params]
        with torch.no_grad():
            adam(learner.params, [p.grad for p in learner.params],
                 [s["exp_avg"] for s in state], [s["exp_avg_sq"] for s in state], [],
                 [s["step"] for s in state], fused=True, capturable=True,
                 found_inf=self.blocked, amsgrad=False, maximize=False,
                 beta1=group["betas"][0], beta2=group["betas"][1],
                 weight_decay=group["weight_decay"], eps=group["eps"], lr=self.rate)

    def step(self, data, ids):
        size = len(ids)
        for storage, values in zip(self.batch, data, strict=True):
            torch.index_select(values, 0, ids, out=storage[:size])
        self.batch.weight[size:].zero_()
        self.count.fill_(size)
        torch.randperm(size, out=self.order[:size])
        self.graph.replay()
