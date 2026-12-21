"""Optional, synchronous CUDA inference for a single frozen assessment."""
from collections import OrderedDict
from copy import deepcopy

import torch

from neural_features import INPUTS


class _Batch:
    """One graph owns the weights and both ends of its pinned transfers."""
    def __init__(self, agent, size, stream):
        if agent.training or torch.get_float32_matmul_precision() != "highest":
            raise RuntimeError("Assessment requires an eval policy and FP32 matrix multiplication")
        self.rows = torch.zeros((size, INPUTS), dtype=torch.float32, pin_memory=True)
        self.logits = torch.empty((size, 8, 3), dtype=torch.float32, pin_memory=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.autocast("cuda", enabled=False):
            # Copy the frozen policy without reinitializing an Agent or consuming RNG.
            self.policy = deepcopy(agent).cuda()
            self.inputs = torch.empty_like(self.rows, device="cuda")
            for _ in range(3):
                self._run()
            stream.synchronize()
            with torch.cuda.graph(self.graph, stream=stream):
                self._run()

    def _run(self):
        self.inputs.copy_(self.rows, non_blocking=True)
        self.logits.copy_(self.policy.action_logits(self.inputs), non_blocking=True)


class EvalCuda:
    """Cache two batch capacities for each immutable CPU policy, within one evaluator."""
    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for assessment")
        self._stream = torch.cuda.Stream()
        self._graphs = OrderedDict()
        self.calls = self.rows = self.rechecks = 0

    @torch.inference_mode()
    def actions(self, agent, x):
        if (x.device.type != "cpu" or x.dtype != torch.float32 or x.ndim != 2
                or not 1 <= len(x) <= 24 or x.size(1) != INPUTS):
            raise ValueError("Expected 1 to 24 CPU float32 observations")
        n = len(x)
        key = agent, 3 if n <= 3 else 24
        batch = self._graphs.get(key)
        first = batch is None
        if first:
            batch = _Batch(agent, key[1], self._stream)
        # Rows are independent. Ignore the padded tail, including on replay.
        batch.rows[:n].copy_(x)
        with torch.cuda.stream(self._stream):
            batch.graph.replay()
        self._stream.synchronize()
        logits = batch.logits[:n]
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite CUDA assessment logits")
        top, indices = logits.topk(2, dim=-1)
        near = (top[..., 0] - top[..., 1] <= .002).any(-1)
        actions = indices[..., 0].contiguous()
        if first:
            reference = agent.action_logits(x)
            expected = reference.argmax(-1)
            if (not torch.allclose(logits, reference, atol=.001, rtol=1e-5)
                    or not torch.equal(actions[~near], expected[~near])):
                raise RuntimeError("CUDA and CPU assessment policies disagree")
            actions = expected
            self.rechecks += n
            # One candidate and up to three mode champions, each in both bins.
            if len(self._graphs) >= 8:
                self._graphs.popitem(last=False)
            self._graphs[key] = batch
        elif near.any():
            # Rounding must not decide close calls, including exact argmax ties.
            actions[near] = agent.action_logits(x[near]).argmax(-1)
            self.rechecks += int(near.sum())
        self._graphs.move_to_end(key)
        self.calls += 1
        self.rows += n
        return actions
