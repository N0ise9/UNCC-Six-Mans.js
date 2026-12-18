"""Persistent CPU fields. One trainer owns the GPU, optimizer and snapshots."""
from collections import Counter
from copy import deepcopy
from functools import partial
import multiprocessing
from random import Random
from time import monotonic

import psutil
import torch

from neural_features import INPUTS
from neural_model import Agent, NeuralTeam
from neural_play import Arena
from neural_ppo import collect, combine


def worker_limit(device):
    if device != "cuda":
        return 1
    cores = psutil.cpu_count(logical=False) or 1
    available = len(psutil.Process().cpu_affinity()) if psutil.WINDOWS else psutil.cpu_count() or cores
    free = psutil.virtual_memory().available // (1024 ** 3)
    # Six pairs of fields when there is headroom for the background teacher,
    # evaluator and live game. Avoid a five-way split of twelve fields.
    if cores >= 8 and available >= 10 and free >= 18:
        return 6
    return max(1, min(4, cores // 2, available - 1, free // 3))


def partition(fields, workers):
    if not 1 <= workers <= min(fields, 12):
        raise ValueError("Choose one worker per field at most, up to twelve")
    # Distribute cars as evenly as possible. A 3v3 costs more than a duel.
    groups = [[] for _ in range(workers)]
    for size in sorted((i % 3 + 1 for i in range(fields)), reverse=True):
        min(groups, key=lambda group: (sum(group), len(group))).append(size)
    return [sorted(group) for group in groups]


def curriculum(groups):
    """Allocate each mode across the entire trainer before spawning workers."""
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


def exploration(groups, lanes, horizon, device):
    """One independent draw per action, shared with workers in a single transfer."""
    sizes = [sum(n if lane in ("matches", "situations") else 1 for n, lane in zip(group, row, strict=True))
             for group, row in zip(groups, lanes, strict=True)]
    noise = torch.empty((sum(sizes), horizon, 8, 3), device=device).exponential_().log_().cpu()
    return [part.transpose(0, 1).numpy() for part in noise.split(sizes)]


class Fields:
    def __init__(self, sizes, lanes=None):
        if lanes is None:
            sizes = list(sizes)
            lanes = curriculum([sizes])[0]
        self.arenas = [Arena(size, Random(), lane=lane) for size, lane in zip(sizes, lanes, strict=True)]

    def run(self, actor, horizon, levels, context, scenes, check, noise=None):
        if context is not None:
            self.teacher, pool = context
            # A game can outlive a trainer snapshot. Every opponent keeps
            # its own frozen weights, including across pool refreshes.
            self.opponents = [partial(NeuralTeam, restore(deepcopy(actor), weights)) for weights in pool]
        if scenes is not None:
            self.scenes = scenes

        def reset(arena):
            arena.reset(self.teacher, self.scenes[arena.size], self.opponents, levels)

        for arena in self.arenas:
            if arena.frame is None:
                reset(arena)
        batch = collect(actor, self.arenas, horizon, reset, check, noise)
        counts = Counter()
        for arena in self.arenas:
            counts.update(arena.stats)
            arena.stats.clear()
        return batch, counts


def _worker(channel, sizes, lanes, cancelled, batched):
    if psutil.WINDOWS:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fields = Fields(sizes, lanes)
    actor = rollout_actor() if batched else Agent()

    def check():
        if cancelled.is_set():
            raise InterruptedError

    try:
        channel.send(None)
        while not cancelled.is_set():
            weights, options, noise = channel.recv()
            check()
            result = fields.run(restore(actor, weights), *options, check, noise)
            channel.send(result)
    except (EOFError, BrokenPipeError, InterruptedError):
        pass
    finally:
        channel.close()


class Rollouts:
    """Each pipe owns a fixed group of fields, including in-progress games."""
    def __init__(self, fields, workers, device="cpu"):
        self.groups = partition(fields, workers)
        self.lanes = curriculum(self.groups)
        # Leave the CUDA owner free to launch searches and verify proposals
        # while all field groups are advancing. Keep one-process mode local.
        self.device = device
        self.local = None if device == "cuda" and workers > 1 else Fields(self.groups[0], self.lanes[0])
        self.children = []
        self.context = self.scenes = None
        self.process = multiprocessing.get_context("spawn")
        self.cancelled = self.process.Event() if workers > 1 else None

    def start(self, check):
        offset = int(self.local is not None)
        for group, lanes in zip(self.groups[offset:], self.lanes[offset:], strict=True):
            channel, remote = self.process.Pipe()
            args = remote, group, lanes, self.cancelled, self.device == "cuda"
            child = self.process.Process(target=_worker, args=args, daemon=True)
            child.start()
            remote.close()
            self.children.append((child, channel))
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
        if len(self.groups) > 1 and not self.children:
            self.start(check)
        # Reuse the last teacher, opponent pool and scene bank until they
        # change. Send a fresh immutable policy for every generation.
        options = (horizon, levels, context if context is not self.context else None,
                   scenes if scenes is not self.scenes else None)
        noise = (exploration(self.groups, self.lanes, horizon, self.device) if self.device == "cuda"
                 else [None] * len(self.groups))
        if self.children:
            weights = arrays(actor.state_dict())
            offset = int(self.local is not None)
            for (_, channel), draws in zip(self.children, noise[offset:], strict=True):
                channel.send((weights, options, draws))
        if prepare is not None:
            prepare()
        batches, stats = [], Counter()
        if self.local is not None:
            batch, stats = self.local.run(actor, *options, check, noise[0])
            batches.append(batch)
        for child, channel in self.children:
            extra, counts = self.receive(child, channel, check)
            batches.append(extra)
            stats.update(counts)
        check()
        self.context, self.scenes = context, scenes
        return combine(batches, horizon), stats

    def close(self):
        if self.cancelled is not None:
            self.cancelled.set()
        for _, channel in self.children:
            channel.close()
        for child, _ in self.children:
            child.join(timeout=2)
            if child.is_alive():
                child.terminate()
                child.join(timeout=2)
            child.close()
        self.children.clear()
