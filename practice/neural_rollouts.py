"""Persistent CPU fields. One trainer owns the GPU, optimizer and snapshots."""
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import fields as columns
from functools import partial
import multiprocessing
from random import Random
from time import monotonic, perf_counter

import numpy as np
import psutil
import torch

from neural_features import INPUTS
from neural_model import Agent, NeuralTeam
from neural_play import Arena
from neural_ppo import DEFAULT_TRACE_DECAY, Experience, Rollout, collect, combine


def worker_limit(device, requested=None):
    if device != "cuda":
        return 1
    cores = psutil.cpu_count(logical=False) or 1
    available = len(psutil.Process().cpu_affinity()) if psutil.WINDOWS else psutil.cpu_count() or cores
    free = psutil.virtual_memory().available // (1024 ** 3)
    # Auto uses six pairs. An explicit setting can split the pairs, leaving
    # the same four logical processors and 12 GiB for the trainer and game.
    if cores >= 8 and available >= 10 and free >= 18:
        return min(requested or 6, 12, available - 4, free - 12)
    return max(1, min(requested or 4, 4, cores // 2, available - 1, free // 3))


def partition(fields, workers):
    if not 1 <= workers <= min(fields, 12):
        raise ValueError("Choose one worker per field at most, up to twelve")
    # Distribute cars as evenly as possible. A 3v3 costs more than a duel.
    groups = [[] for _ in range(workers)]
    for size in sorted((i % 3 + 1 for i in range(fields)), reverse=True):
        min(groups, key=lambda group: (sum(group), len(group))).append(size)
    return [sorted(group) for group in groups]


def _gameplay_lanes(groups):
    """Split each mode and each worker between full matches and situations."""
    lanes = [[None] * len(group) for group in groups]
    by_size, peers = defaultdict(list), defaultdict(list)

    def pair(slots):
        for a, b in zip(slots[::2], slots[1::2]):
            peers[a].append(b)
            peers[b].append(a)

    for i, group in enumerate(groups):
        worker = []
        for j, size in enumerate(group):
            worker.append((i, j))
            by_size[size].append((i, j))
        pair(worker)
    for slots in by_size.values():
        pair(slots)
    # Pair the leftover fields from odd modes so totals also differ by at most one.
    pair([slots[-1] for slots in by_size.values() if len(slots) % 2])

    # A field has at most one worker partner and one mode partner. This
    # gives paths or even cycles, so paired fields can always alternate.
    for slots in by_size.values():
        for slot in slots:
            pending = [(slot, "matches")]
            while pending:
                (i, j), lane = pending.pop()
                if lanes[i][j] is not None:
                    continue
                lanes[i][j] = lane
                other = "situations" if lane == "matches" else "matches"
                pending.extend((peer, other) for peer in peers[i, j])
    return lanes


def curriculum(groups, gameplay=False):
    """Allocate each mode across the entire trainer before spawning workers."""
    if gameplay:
        return _gameplay_lanes(groups)
    lanes = ("fundamentals", "mechanics", "situations", "matches")
    totals = Counter(size for group in groups for size in group)
    # The two heavy 3v3 team fields should share a process with a short
    # duel drill. The remaining pairs each have one drill and one team field.
    offset = {1: 1 if len(groups) == 6 and sum(totals.values()) == 12 else 0, 2: 1, 3: 3}
    assigned = Counter()
    result = []
    for group in groups:
        row = []
        for size in group:
            # Offset team fields by two lanes so the expensive full-team
            # 2v2 and 3v3 observations land on different workers.
            index = (assigned[size] + offset[size]) % len(lanes)
            row.append(lanes[index] if totals[size] >= len(lanes) else "mixed")
            assigned[size] += 1
        result.append(row)
    return result


def arrays(weights):
    return {key: t.detach().cpu().numpy() for key, t in weights.items()}


def restore(agent, weights):
    agent.load_state_dict({key: torch.from_numpy(a) for key, a in weights.items()})
    return agent.eval()


def rollout_actor():
    """Compile only the latency-sensitive CPU work, leaving weights mutable."""
    actor = Agent().eval()
    try:
        return torch.jit.trace_module(actor, {"action_logits": torch.zeros(2, INPUTS)}, check_trace=False)
    except (AttributeError, RuntimeError):
        # The eager policy has the same interface on builds without tracing.
        return actor


def _seats(group, lanes):
    return sum(n if lane in ("matches", "situations") else 1 for n, lane in zip(group, lanes, strict=True))


def _contact_grid(groups, batches, horizon):
    """Keep each worker's seats adjacent on every tick, exactly like combine()."""
    grids = []
    for events, batch in zip(groups, batches, strict=True):
        grid = np.asarray(events)
        if (grid.ndim != 2 or grid.shape[0] != horizon or grid.size != len(batch.states)
                or grid.dtype.kind not in "iu" or np.any(grid < -1) or np.any(grid > 4)):
            raise ValueError("Invalid contact log for simulation worker")
        grids.append(grid)
    return np.concatenate(grids, axis=1).astype(np.int8, copy=False)


def exploration(groups, lanes, horizon, device):
    """One independent draw per action, shared with workers in a single transfer."""
    sizes = [_seats(group, row) for group, row in zip(groups, lanes, strict=True)]
    noise = torch.empty((sum(sizes), horizon, 8, 3), device=device).exponential_().log_().cpu()
    return [part.transpose(0, 1).numpy() for part in noise.split(sizes)]


class _Policies:
    """One writer before dispatch. Workers copy into private, frozen modules."""
    # Current actor, three historical snapshots, champion and three mode champions.
    slots = 8

    def __init__(self, process, actor):
        self.layout = np.dtype([(k, a.dtype, a.shape) for k, a in arrays(actor.state_dict()).items()], align=True)
        self.raw = process.RawArray("B", self.slots * self.layout.itemsize)

    def view(self, index):
        record = np.frombuffer(self.raw, self.layout)[index]
        return {name: record[name] for name in self.layout.names}

    def write(self, index, weights):
        target = self.view(index)
        if weights.keys() != target.keys():
            raise ValueError("Incompatible worker snapshot")
        for key, dest in target.items():
            if weights[key].shape != dest.shape:
                raise ValueError("Unexpected policy tensor shape")
            np.copyto(dest, weights[key], casting="no")

    def publish(self, actor, context):
        self.write(0, arrays(actor.state_dict()))
        if context is None:
            return None
        teacher, pool = context
        if len(pool) >= self.slots:
            return context  # A larger custom pool still fits the ordinary message path.
        for i, weights in enumerate(pool, 1):
            self.write(i, weights)
        return teacher, len(pool)

    def resolve(self, context):
        if context is None or not isinstance(context[1], int):
            return context
        return context[0], [self.view(i + 1) for i in range(context[1])]


class _Shard:
    """One worker's contiguous noise and result buffers, mapped by handle at spawn."""
    def __init__(self, process, seats, capacity, batched):
        self.seats, self.capacity = seats, capacity
        n = capacity * seats
        layout = [("states", np.float32, (n, INPUTS)), ("actions", np.int64, (n, 8)),
                  ("teacher", np.int64, (n, 8)), ("temperature", np.float32, (n,))]
        self.batch = Experience if batched else Rollout
        if batched:
            layout.extend([("noise", np.float32, (capacity, seats, 8, 3)),
                           ("logits", np.float32, (n, 8, 3)), ("rewards", np.float32, (n,)),
                           ("terminals", np.bool_, (n,)), ("last", np.float32, (seats, INPUTS))])
        else:
            layout.extend((key, np.float32, (n,)) for key in ("old_logp", "returns", "advantage"))
        self.layout = np.dtype(layout, align=True)
        self.raw = process.RawArray("B", self.layout.itemsize)

    def noise(self, horizon):
        if self.batch is Experience:
            return np.frombuffer(self.raw, self.layout)[0]["noise"][:horizon]

    def view(self, horizon):
        record = np.frombuffer(self.raw, self.layout)[0]
        return self.batch(*(record[col.name][:horizon * self.seats] for col in columns(self.batch)))

    def write(self, batch, horizon):
        target = self.view(horizon)
        for name, dest in vars(target).items():
            src = getattr(batch, name)
            if dest.shape != src.shape:
                raise ValueError("Unexpected simulation result shape")
            np.copyto(dest, src, casting="no")


class Fields:
    def __init__(self, sizes, lanes=None):
        if lanes is None:
            sizes = list(sizes)
            lanes = curriculum([sizes])[0]
        self.arenas = [Arena(size, Random(), lane=lane) for size, lane in zip(sizes, lanes, strict=True)]

    def take_lessons(self):
        paths, pursuits, cover, finishes = [], [], [], []
        for arena in self.arenas:
            finishes.extend(arena.finishes)
            arena.finishes.clear()
            if arena.review:
                paths.extend(arena.review.lessons)
                arena.review.lessons.clear()
                pursuits.extend(arena.pursuit.lessons)
                arena.pursuit.lessons.clear()
                if arena.cover:
                    cover.extend(arena.cover.lessons)
                    arena.cover.lessons.clear()
        return paths, pursuits, cover, finishes

    def run(self, actor, horizon, levels, context, scenes, check, noise=None, *, contact_log=None):
        if context is not None:
            self.teacher, pool = context
            # A game can outlive a trainer snapshot. Every opponent keeps
            # its own frozen weights, including across pool refreshes.
            self.opponents = [partial(NeuralTeam, restore(deepcopy(actor), weights)) for weights in pool]
        if scenes is not None:
            self.scenes = scenes

        def reset(arena):
            arena.reset(self.teacher, self.scenes[arena.size], self.opponents, levels,
                        pro_cases=self.scenes.get('pro', {}).get(arena.size, ()))

        for arena in self.arenas:
            if arena.frame is None:
                reset(arena)
        batch = collect(actor, self.arenas, horizon, reset, check, noise,
                        match_temperature=levels.get("match_temperature", 1.),
                        contact_log=contact_log,
                        trace_decay=levels.get("trace_decay", DEFAULT_TRACE_DECAY))
        counts = Counter()
        for arena in self.arenas:
            counts.update(arena.stats)
            arena.stats.clear()
        return batch, counts


def _worker(channel, sizes, lanes, cancelled, policies, shard):
    if psutil.WINDOWS:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fields = Fields(sizes, lanes)
    actor = rollout_actor() if shard.batch is Experience else Agent()
    snapshot = policies.view(0)

    def check():
        if cancelled.value:
            raise InterruptedError

    try:
        channel.send(None)
        while not cancelled.value:
            horizon, levels, context, scenes, noise = channel.recv()
            check()
            if horizon <= shard.capacity:
                noise = shard.noise(horizon)
            contacts = [] if levels.get("field_play") else None
            batch, counts = fields.run(restore(actor, snapshot), horizon, levels, policies.resolve(context),
                                       scenes, check, noise, contact_log=contacts)
            if horizon <= shard.capacity:
                shard.write(batch, horizon)
                batch = None
            # Pipe acknowledgement publishes every column atomically. A dead
            # worker cannot pass off the previous generation's bytes as new.
            # The trainer may still be verifying GPU proposals. Report the
            # actual field completion time, independent of when it reads us.
            # Send rare successful alternatives separately. They must never
            # enter the on-policy buffers or affect the real episode length.
            channel.send((batch, counts, perf_counter(), fields.take_lessons(), contacts))
    except (EOFError, BrokenPipeError, InterruptedError):
        pass
    finally:
        channel.close()


class Rollouts:
    """Each pipe owns a fixed group of fields, including in-progress games."""
    def __init__(self, fields, workers, device="cpu", *, gameplay=False):
        self.groups = partition(fields, workers)
        self.lanes = curriculum(self.groups, gameplay=gameplay)
        # Leave the CUDA owner free to launch searches and verify proposals
        # while all field groups are advancing. Keep one-process mode local.
        self.device = device
        self.local = None if device == "cuda" and workers > 1 else Fields(self.groups[0], self.lanes[0])
        self.children = []
        self.context = self.scenes = None
        self.contact_log = None
        self.process = multiprocessing.get_context("spawn")
        self.cancelled = self.process.RawValue("b", 0) if workers > 1 else None
        self.policies = None
        self.shards = []
        self.inflight = False
        self.finished_at = 0.
        self.lessons = []
        self.pursuits = []
        self.cover = []
        self.finishes = []

    def start(self, check, actor=None, horizon=128):
        self.policies = _Policies(self.process, actor if actor is not None else Agent())
        offset = int(self.local is not None)
        for group, lanes in zip(self.groups[offset:], self.lanes[offset:], strict=True):
            channel, remote = self.process.Pipe()
            shard = _Shard(self.process, _seats(group, lanes), horizon, self.device == "cuda")
            args = remote, group, lanes, self.cancelled, self.policies, shard
            child = self.process.Process(target=_worker, args=args, daemon=True)
            child.start()
            remote.close()
            self.children.append((child, channel))
            self.shards.append(shard)
        for child, channel in self.children:
            self.receive(child, channel, check)

    @staticmethod
    def receive(child, channel, check):
        deadline = monotonic() + 60
        while not channel.poll(.05):
            check()
            if not child.is_alive() or monotonic() > deadline:
                raise RuntimeError("Neural simulation worker stopped responding")
        return channel.recv()

    def run(self, actor, horizon, levels, context, scenes, check, prepare=None):
        if self.inflight:
            raise RuntimeError("Cannot overwrite an unfinished rollout")
        # Never let a cancelled or disabled generation inherit earlier labels.
        self.contact_log = None
        if len(self.groups) > 1 and not self.children:
            self.start(check, actor, horizon)
        # Reuse the last teacher, opponent pool and scene bank until they
        # change. Send a fresh immutable policy for every generation.
        options = (horizon, levels, context if context is not self.context else None,
                   scenes if scenes is not self.scenes else None)
        noise = (exploration(self.groups, self.lanes, horizon, self.device) if self.device == "cuda"
                 else [None] * len(self.groups))
        if self.children:
            self.inflight = True
            changed = self.policies.publish(actor, options[2])
            offset = int(self.local is not None)
            for (_, channel), shard, draws in zip(self.children, self.shards, noise[offset:], strict=True):
                # A caller increasing the horizon after spawn can still use
                # the old transport without resetting any ongoing games.
                if draws is not None and horizon <= shard.capacity:
                    np.copyto(shard.noise(horizon), draws)
                    draws = None
                channel.send((horizon, levels, changed, options[3], draws))
        if prepare is not None:
            prepare()
        batches, stats = [], Counter()
        contacts = [] if levels.get("field_play") else None
        self.lessons = []
        self.pursuits = []
        self.cover = []
        self.finishes = []
        self.finished_at = 0.
        if self.local is not None:
            local_log = [] if contacts is not None else None
            batch, stats = self.local.run(actor, *options, check, noise[0], contact_log=local_log)
            if contacts is not None:
                contacts.append(local_log)
            self.lessons, self.pursuits, self.cover, self.finishes = self.local.take_lessons()
            self.finished_at = perf_counter()
            batches.append(batch)
        for (child, channel), shard in zip(self.children, self.shards, strict=True):
            extra, counts, finished, paths, worker_log = self.receive(child, channel, check)
            lessons, pursuits, cover, finishes = paths
            if contacts is not None:
                contacts.append(worker_log)
            self.lessons.extend(lessons)
            self.pursuits.extend(pursuits)
            self.cover.extend(cover)
            self.finishes.extend(finishes)
            self.finished_at = max(self.finished_at, finished)
            batches.append(shard.view(horizon) if extra is None else extra)
            stats.update(counts)
        check()
        self.context, self.scenes = context, scenes
        # The combined arrays must survive the next dispatch. Ground search
        # reads the preceding states while workers fill their next buffers.
        result = combine(batches, horizon)
        if contacts is not None:
            self.contact_log = _contact_grid(contacts, batches, horizon)
        self.inflight = False
        return result, stats

    def close(self):
        if self.cancelled is not None:
            self.cancelled.value = 1
        for _, channel in self.children:
            channel.close()
        for child, _ in self.children:
            child.join(timeout=2)
            if child.is_alive():
                child.terminate()
                child.join(timeout=2)
            child.close()
        self.children.clear()
        self.shards.clear()
        self.policies = None
