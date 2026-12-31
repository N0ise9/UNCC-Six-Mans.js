"""Causal observations for the autonomous driver's native replay lessons.

Rows are time-ordered, blue seats then orange seats. Replays do not report
wheel contacts, ball touches, remaining flips or all boost events. Estimate
these from measured motion and past inputs only. Never backfill an observation
from the next frame, even if its recorded controls are incomplete.
"""
from types import SimpleNamespace

import numpy as np
import torch

import gpu_observations as field
from league_precision import device_midpoint
from league_replay_mechanics import observed_jumps
from league_senses import _RATES, _measure
from match_freedom import INPUTS


_CHUNK = 6144
_GRAPH_CHUNK = 2560
_GRAPHS = {}


def _lag(a):
    return torch.cat((a[:1], a[:-1]), 0)


def _starts(mask):
    """Index of most recent event, or -1 before the first."""
    i = torch.arange(len(mask), device=mask.device).view(-1, *([1]*(mask.ndim-1)))
    events = torch.where(mask, i, -1)
    if mask.is_cuda and mask.ndim > 1:
        # Parallelize along time, not just the few car or pad columns.
        events = events.movedim(0, -1).contiguous()
        return events.cummax(-1).values.movedim(-1, 0)
    return events.cummax(0).values


def _scan(samples, age, rates, previous=None):
    """Parallel segmented EMA, with an optional preceding chunk's last value."""
    out = samples*rates
    decay = 1.-rates
    if previous is not None:
        out[0] += previous*decay*(age[0] > 0)
    span = 1
    while span < len(out):
        keep = (age[span:] >= span).view(-1, *([1]*(out.ndim-1)))
        out[span:] = out[span:] + out[:-span]*decay*keep
        decay = decay*decay
        span *= 2
    return out


def _timing(frames):
    # Native timestamps can jitter. Use an elapsed-time cutoff halfway
    # between a refinement and a main tick. Never discard a recorded step.
    stamp = frames[:, 0]
    dt = np.diff(stamp)
    reset = np.r_[True, (np.diff(frames[:, 2]) != 0) | (dt <= 0) | (dt > .125)
                  | (np.diff(frames[:, 6]) > 0) | (np.diff(frames[:, 4:6], axis=0) != 0).any(1)]
    main = []
    last = -1.
    for i, t in enumerate(stamp.tolist()):
        if reset[i] or t - last >= .05:
            main.append(i)
            last = t
    return reset, np.asarray(main, np.int64)


def _physics(rows, reset, direction, layout, *, align_jumps=False):
    raw = rows[:, 16:].reshape(len(rows), direction.shape[1], 21)
    start = _starts(reset)
    known = ~reset[:, None]
    time = rows[:, 0]
    # Last command only. Unrecorded aerial axes are unknown, not labels.
    actions = _lag(raw[..., 14:21])
    valid = torch.isfinite(actions[..., :5]) & known[..., None]
    previous = rows.new_zeros((*raw.shape[:2], 8))
    previous[..., :2] = torch.where(valid[..., :2], actions[..., :2].clamp(-1, 1), 0.)
    previous[..., 5:] = torch.where(valid[..., 2:], actions[..., 2:5].clamp(0, 1), 0.)
    # A rising dodge/double-jump flag marks one additional jump press.
    # Require both preceding snapshots to belong to this play.
    pressed = ((actions[..., 5:] > .5) & (_lag(actions[..., 5:]) == 0)).any(-1)
    pressed &= known & _lag(known)
    if align_jumps:
        # A measured impulse already happened. Suppress the delayed copy
        # of a second press and close a measured first hold only when the
        # release arrives. Both the 15 Hz and midpoint histories read this.
        launch, second, release = observed_jumps(rows, raw)
        pressed[2:] &= ~second[:-1]
        pressed[1:] |= launch | second
        previous[2:, :, 5].masked_fill_(release, 0.)
    previous[..., 5].masked_fill_(pressed, 1.)
    valid[..., 2] |= pressed

    # Same world-space axes as simulation._rotation, including vertical cars.
    quat = raw[..., 6:10]
    x, y, z, w = quat.unbind(-1)
    k = 2/quat.square().sum(-1).clamp_min(1e-8)
    forward = torch.stack((1-k*(y*y+z*z), k*(x*y+w*z), k*(x*z-w*y)), -1)
    up = torch.stack((k*(x*z+w*y), k*(y*z-w*x), 1-k*(x*x+y*y)), -1)
    x, y, z = raw[..., :3].unbind(-1)
    goal = y.abs() > 5120
    side = torch.where(goal, 893., 4096.)
    back = torch.where(goal, 6000., 5120.)
    roof = torch.where(goal, 643., 2048.)
    ground = (((z <= 32) & (up[..., 2] > .7))
              | ((z >= roof-32) & (up[..., 2] < -.7))
              | ((x.abs() >= side-32) & (x*up[..., 0] < -.7*side))
              | ((y.abs() >= back-32) & (y*up[..., 1] < -.7*back)
                 & (goal | (x.abs() >= 893) | (z >= 643))))
    ground &= field._dot(raw[..., 3:6], up).abs() <= 200
    last_ground = _starts(ground)
    used = (actions[..., 5:] > .5).any(-1) & known & ~ground
    if align_jumps:
        used[1:] |= second
    spent = _starts(used)
    flip = ((last_ground >= start[:, None]) & (spent < last_ground)
            & (time[:, None]-time[last_ground.clamp_min(0)] <= 1.25))
    boost = raw[..., 13].nan_to_num().clamp(0, 100)
    cars = torch.cat((raw[..., :6], raw[..., 10:13], forward, up,
                      field._stack(boost, ground, flip, torch.zeros_like(boost))), -1)
    ball = rows[:, 7:16]
    gap = field._length(ball[:, None, :3]-cars[..., :3])
    impulse = field._length(ball[:, 3:6]-_lag(ball[:, 3:6]))
    touched = known & (torch.minimum(gap, _lag(gap)) < 180) & (impulse[:, None] > 90)

    # Only assign a pad when a boost gain coincides with a nearby car.
    distance = field._length(cars[..., None, :2]-layout)
    gained = (boost > _lag(boost) + 1.) & known & (z < 165)
    picked = _starts(((distance < 225) & gained[..., None]).any(1))
    duration = rows.new_tensor([4.]*28 + [10.]*6)
    pads = (duration - (time[:, None]-time[picked.clamp_min(0)])).relu()
    pads *= picked >= start[:, None]
    return cars, ball, previous, touched, pads, valid


class _History:
    """Parallel equivalent of field.History for a contiguous set of plays."""

    def __init__(self, cars, ball, previous, touched, valid, reset, d):
        n, c = cars.shape[:2]
        idx = torch.arange(n, device=cars.device)
        self.start = start = _starts(reset)
        self.age = age = idx-start
        known = ~reset[:, None]
        scale = field._stack(d, d, torch.ones_like(d))
        self.sense_change = (ball[:, None, 3:9]-_lag(ball[:, None, 3:9]))*known[..., None]
        self.sense_change = self.sense_change*torch.cat((scale/3000, scale/6), -1)
        self.rates = cars.new_tensor(_RATES)[:, None]
        self.memory = None
        self.velocity_before = _lag(ball[:, 3:6])
        self.leader = self.cover = torch.zeros_like(known.expand(-1, c))
        self.exits = torch.zeros_like(self.leader, dtype=torch.int32)
        delta = ball[:, None, :3]-cars[..., :3]
        gap = field._length(delta)
        self.change = field._stack((ball[:, 4:5]-self.velocity_before[:, 1:2])*d/6000,
                                   (gap-_lag(gap))/1500)*known[..., None]
        # Match neural_features._controls. Unknown buttons have signed value
        # zero. The three flags indicate known throttle, steering and air axes.
        held = (2*previous[..., 5:]-1)*valid[..., 2:]
        air_known = torch.zeros_like(valid[..., :1])
        sign = held[..., 0]
        run = idx[:, None]-_starts((sign != _lag(sign)) | ~known)+1
        jump = sign*(run*2/15).clamp_max(1.)
        offset = age.clamp_max(7)
        then = idx-offset
        diff = cars[..., :6]-cars[then, :, :6]
        self.recent = torch.cat((previous[..., :5], held, valid[..., :2], air_known, jump[..., None],
                                 (offset/7.5)[:, None, None].expand(-1, c, -1),
                                 (ball[:, None, :3]-ball[then, None, :3])*scale/3000,
                                 diff[..., :3]*scale/1150, diff[..., 3:]*scale/4600), -1)
        now = field._length(ball[then, None, :3]-cars[..., :3])
        self.progress = field._clip((gap[then]-now)/1150)

        approach = field._dot(delta, cars[..., 3:6])/gap.clamp_min(1.)
        pressure = ((1.+approach/2300)*650/(650+gap)).clamp_max(1.)
        own = touched | ((gap < 225) & (field._length(cars[..., 3:6]-ball[:, None, 3:6]) < 800))
        mates = (d[:, None] == d[..., None]) & ~torch.eye(c, dtype=torch.bool, device=cars.device)
        rivals = d[:, None] != d[..., None]
        event = field._stack(ball[:, 0:1]*d/4200, ball[:, 1:2]*d/5300, ball[:, 2:3]/2100,
                             ball[:, 3:4]*d/6000, ball[:, 4:5]*d/6000, cars[..., 3]*d/2300,
                             cars[..., 4]*d/2300, own, (pressure[:, None]*mates).amax(-1),
                             (pressure[:, None]*rivals).amax(-1), torch.zeros_like(gap))
        total = (event*known[..., None]).cumsum(0)
        spans = torch.minimum(age[:, None], idx.new_tensor((225, 150, 90, 45, 22, 7, 0)))
        taps = total[idx[:, None]-spans]
        lengths = (spans[:, :-1]-spans[:, 1:])[..., None, None]
        means = (taps[:, 1:]-taps[:, :-1])/lengths.clamp_min(1)
        timeline = torch.cat(((lengths > 0).expand(-1, -1, c, -1), means), -1)
        self.timeline = timeline.transpose(1, 2).flatten(-2)
        spending = ((_lag(cars[..., 15])-cars[..., 15])*15/33.3).clamp(0, 1)
        rates = field._stack(approach > 450, approach < -450, torch.zeros_like(gap),
                             delta[..., 1]*d > 300, spending, cars[..., 16] == 0)
        sums = (rates*known[..., None]).cumsum(0)
        recent = _scan(approach*known/2300, age, 1./31)
        self.traits = torch.cat((field._stack(age[:, None]/(age[:, None]+30.), recent),
                                 (sums-sums[start])/age[:, None, None].clamp_min(1)), -1)

    def _advance(self, x, context, cars, ball, previous, d, delta, gap, touched,
                 allies, rivals, order, mask):
        s, a, b = self.chunk, field.V3_WIDTH, field.V4_WIDTH
        x[..., 30:32] = self.change[s]
        context[..., a:a+22] = self.recent[s]
        context[..., a+22:b] = field._seats(self.progress[s, :, None], order).squeeze(-1)*mask
        end = b+self.timeline.shape[-1]
        context[..., b:end] = self.timeline[s]
        context[..., end:field._POSITION] = (field._seats(self.traits[s], order)*mask[..., None]).flatten(-2)

    def senses(self, x):
        x[..., 113:119] = self.sense_change[self.chunk]
        facts = _measure(x, torch, torch.linalg.cross)
        memory = _scan(facts[..., None, :], self.age[self.chunk], self.rates, self.memory)
        self.memory = memory[-1].clone()
        memory[..., 1:] /= memory[..., :1].clamp_min(1e-8)
        x[..., 175:193] = memory.flatten(-2)
        x[..., 113:193].clamp_(-1., 1.)

    def previous_roles(self, cars, ball, d, eta, gap, toward, danger, carry, committed, active):
        # Each decision is a small transition table indexed by the preceding
        # team leader (or no leader). Compose tables in parallel rather than
        # invoking a CUDA kernel per frame. The same applies to third man.
        n, c = active.shape
        size = c//2
        known = self.age[self.chunk, None] > 0
        self.velocity = self.velocity_before[self.chunk].clone()
        seats = torch.arange(size, device=cars.device)
        options = torch.arange(size+1, device=cars.device)
        retained = (options[:, None] == seats).repeat(1, 2)[None] & known[:, None]

        def resolve(cost, prior):
            table = cost.view(n, size+1, 2, size).argmin(-1).transpose(1, 2)
            table = torch.where(active[:, :1, None], table, size)
            step = 1
            while step < n:
                table[step:] = table[step:].gather(-1, table[:-step])
                step *= 2
            before = prior[-1:].reshape(1, 2, size)
            seed = torch.where(before, seats, size).amin(-1, keepdim=True)
            chosen = table.gather(-1, seed.expand(n, -1, -1)) == seats
            previous = torch.cat((before, chosen[:-1]), 0).reshape(n, c) & known
            return previous, chosen.reshape(n, c)

        steady = field._length(self.velocity-ball[:, 3:6]) <= 600
        stable = retained & steady[:, None, None] & (toward[:, None] > 70)
        base = ((-toward)/2700).clamp(0., .36)-.13*committed
        cost = eta[:, None]+torch.where(danger[:, None], 0., base[:, None]-.14*stable-30.*carry[:, None])
        self.leader, leads = resolve(cost+gap[:, None]*1e-7, self.leader)
        if size == 3:
            depth = d*(cars[..., 1]+.34*cars[..., 4])+.19*cars[..., 0].abs()
            self.cover, _ = resolve((depth[:, None]-370*retained).masked_fill(leads[:, None], torch.inf),
                                    self.cover)
        else:
            self.cover = torch.zeros_like(leads)
        exits = (gap < 1550) & (toward > 170) & (committed | self.leader | (eta < .85))
        eligible = active & ~leads
        last = _starts(exits | ~eligible | ~known)
        prev = self.exits[-1:]
        value = torch.where(last < 0, prev, (exits & eligible).gather(0, last.clamp_min(0))*5)
        now = (value+last-torch.arange(n, device=cars.device)[:, None]).relu().int()
        self.exits = torch.cat((prev, now[:-1]), 0)*known


class _ObservationGraph:
    """Capture the live, fixed-size tactical pass once per roster size.

    The replay timeline, pad detection and model inputs stay dynamic. Only
    the current chunk's rows are copied to the graph. A final short chunk
    can have unused trailing slots because every scan is forward in time.
    """

    columns = ("age", "velocity_before", "change", "recent", "progress",
               "timeline", "traits", "sense_change")
    carry = ("leader", "cover", "exits", "memory")

    def __init__(self, history, inputs):
        self.owner = torch.cuda.current_stream(inputs["cars"].device)
        self.size = _GRAPH_CHUNK
        # Retain the constants whose addresses are referenced by the graph,
        # even if another device or roster later evicts them from the LRU.
        self.constants = field._constants(self.owner.device, inputs["cars"].shape[1])

        def storage(value):
            return value.new_zeros((self.size, *value.shape[1:]))

        self.buffers = {k: storage(v) for k, v in inputs.items()}
        self.state = {k: storage(getattr(history, k)) for k in self.columns}
        self.state.update({k: getattr(history, k)[-1:].clone() for k in self.carry[:-1]})
        self.state.update(memory=inputs["cars"].new_zeros((inputs["cars"].shape[1], 2, 9)),
                          rates=history.rates.clone(), chunk=slice(None))
        side = torch.cuda.Stream(device=self.owner.device)
        side.wait_stream(self.owner)
        with torch.cuda.stream(side):
            self._render()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.output, self.next = self._render()
        self.owner.wait_stream(side)

    def _render(self):
        # The graph captures reads from fixed seed buffers and writes to
        # distinct outputs. Each playback supplies fresh seeds, including
        # the all-zero history at the start of every new game.
        h = _History.__new__(_History)
        vars(h).update(self.state)
        x = field.observe(**self.buffers, history=h)
        h.senses(x)
        return x, {k: getattr(h, k) for k in self.carry}

    def run(self, h, inputs):
        n = len(inputs["cars"])
        for key, value in inputs.items():
            self.buffers[key][:n].copy_(value)
        for key in self.columns:
            self.state[key][:n].copy_(getattr(h, key)[h.chunk])
        for key in self.carry[:-1]:
            self.state[key].copy_(getattr(h, key)[-1:])
        if h.memory is None:
            self.state["memory"].zero_()
        else:
            self.state["memory"].copy_(h.memory)
        self.graph.replay()
        vars(h).update(self.next)
        return self.output[:n]


def _renderer(cars, history, inputs):
    device = cars.device
    if (device.type != "cuda" or len(cars) < 256 or not hasattr(torch.cuda, "CUDAGraph")
            or torch.cuda.is_current_stream_capturing()):
        return None
    key = device, cars.shape[1]
    if key not in _GRAPHS:
        # One small graph per mode, never per input length. Leave room for
        # the optimizer, full-match simulator and other programs on the PC.
        if torch.cuda.mem_get_info(device)[0] < 3 * 2**30:
            return None
        try:
            _GRAPHS[key] = _ObservationGraph(history, inputs)
        except (RuntimeError, NotImplementedError, MemoryError):
            # Unsupported drivers/operations should only cost one attempt.
            _GRAPHS[key] = None
    graph = _GRAPHS[key]
    return graph if graph and graph.owner == torch.cuda.current_stream(device) else None


@torch.no_grad()
def encode(frames, device, *, rows=None, with_timing=False, align_jumps=False):
    """Optionally return the very same device boundaries and indices used by the encoder."""
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim != 2 or frames.shape[1] not in (58, 100, 142):
        raise ValueError("Expected a timeline with 16 header and 21 per-player fields")
    n = len(frames)
    count = (frames.shape[1]-16)//21
    if not n:
        out = torch.empty((0, count, INPUTS), dtype=torch.float32, device=device)
        return (out, out.new_empty(0, dtype=torch.bool), out.new_empty(0, dtype=torch.long)) if with_timing else out
    raw = frames[:, 16:].reshape(n, count, 21)
    if (not np.all(frames[:, 1] == count//2) or not np.isfinite(frames[:, :16]).all()
            or not np.isfinite(raw[..., :13]).all()):
        raise ValueError("Invalid replay physics or team size")
    reset, main = _timing(frames)
    if rows is None:
        rows = torch.as_tensor(np.ascontiguousarray(frames), device=device)
    else:
        target = torch.device(device)
        if (rows.shape != frames.shape or rows.dtype != torch.float32 or rows.device.type != target.type
                or (target.index is not None and rows.device.index != target.index)):
            raise ValueError("Uploaded rows must match the source replay and device")
    boundaries = torch.as_tensor(reset, device=rows.device)
    index = torch.as_tensor(main, device=rows.device)
    d, _, layout, *_ = field._constants(rows.device, count)
    # This preprocessing stays outside the cached observation graph. Both
    # paths pass the resulting car state and command history as fresh inputs.
    cars, ball, previous, touched, pads, valid = _physics(
        rows, boundaries, d, layout, align_jumps=align_jumps)
    f, b, p, hits = (v.index_select(0, index) for v in (cars, ball, previous, touched))
    history = _History(f, b, p, hits, valid[index], boundaries[index], d)
    opening = field.spawn_role(f)[history.start]
    out = rows.new_empty((n, count, INPUTS))
    middle = np.ones(n, bool)
    middle[main] = False
    mid = np.flatnonzero(middle)
    owners = np.searchsorted(main, mid)-1
    ref = torch.as_tensor(mid, device=rows.device)
    owner = torch.as_tensor(owners, device=rows.device)
    batch = dict(cars=f, ball=b, pads=pads[index], previous=p, scores=rows[index, 4:6],
                 remaining=rows[index, 3], touched=hits, kickoff=rows[index, 6], opening=opening)
    graph = _renderer(f, history, batch)
    chunk = graph.size if graph is not None else _CHUNK
    if graph is None and rows.is_cuda and torch.cuda.mem_get_info(rows.device)[0] < 3 * 2**30:
        chunk = min(chunk, 1024)
    for i in range(0, len(main), chunk):
        history.chunk = s = slice(i, i+chunk)
        j = index[s]
        inputs = {k: v[s] for k, v in batch.items()}
        if graph is None:
            x = field.observe(**inputs, history=history)
            history.senses(x)
        else:
            x = graph.run(history, inputs)
        out.index_copy_(0, j, x)
        first, end = np.searchsorted(owners, [i, i+len(j)])
        for k in range(first, end, _CHUNK):
            m = slice(k, min(k+_CHUNK, end))
            t = ref[m]
            state = SimpleNamespace(cars=cars[t], ball=ball[t], touched=touched[t])
            y = device_midpoint(x.index_select(0, owner[m]-i), state, previous[t], d)
            out.index_copy_(0, t, y)
    return (out, boundaries, index) if with_timing else out
