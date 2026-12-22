"""One trainer-owned CUDA policy shared by CPU simulation lanes for one wave."""
from contextlib import ExitStack
from copy import deepcopy
from multiprocessing import Pipe
from multiprocessing.connection import wait

import numpy as np
import torch

from neural_features import INPUTS


LANES = 16
ROWS = 16 * 3  # At most sixteen fields with three controlled cars on each.
GRAPH_ROWS = 128  # One full 8-lane, single-player assessment tick.


class Remote:
    """Worker endpoint. Only a frozen CPU policy and a fresh pipe cross processes."""

    def __init__(self, actor, pipe):
        self.actor, self.pipe = actor, pipe

    @torch.inference_mode()
    def logits(self, states):
        if states.ndim != 2 or states.shape[1] != INPUTS or states.dtype != np.float32:
            raise ValueError("Expected float32 Academy observations")
        if self.pipe is not None and 0 < len(states) <= ROWS:
            self.pipe.send_bytes(np.ascontiguousarray(states))
            if not self.pipe.poll(30):
                raise TimeoutError("Academy inference service timed out")
            data = self.pipe.recv_bytes(len(states)*8*3*4)
            if data:
                return np.frombuffer(data, np.float32).reshape(len(states), 8, 3).copy()
            # The parent disabled acceleration for this and all later requests.
            self.pipe = None
        return self.actor(torch.from_numpy(states)).numpy()


class Accelerator:
    """Batch the ready lanes. Keep no simulation history or pending work between waves."""

    def __init__(self):
        self.enabled = torch.cuda.is_available() and torch.get_float32_matmul_precision() == "highest"
        self.reason = "" if self.enabled else "Full-precision CUDA is unavailable"
        self.calls = self.rows = 0
        self.model = None

    def _disable(self, error):
        self.enabled = False
        self.reason = str(error)
        self.graph = self.model = self.inputs = self.outputs = self.device = self.prediction = None

    def _prepare(self, actor):
        if self.model is not None:
            # The graph reads these exact parameter and buffer addresses.
            self.model.load_state_dict(actor.state_dict())
            return
        self.model = deepcopy(actor).requires_grad_(False).eval().cuda()
        self.inputs = torch.empty((LANES * ROWS, INPUTS), dtype=torch.float32, pin_memory=True)
        self.outputs = torch.empty((LANES * ROWS, 8, 3), dtype=torch.float32, pin_memory=True)
        self.device = torch.zeros_like(self.inputs[:GRAPH_ROWS], device="cuda")
        # Fixed storage keeps graph size constant even when individual fields finish early.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.model(self.device)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.prediction = self.model(self.device)

    def _predict(self, actor, n, verify):
        # Most arrivals are small. A larger coordinated-play wave reuses the
        # same graph and weights, with a single synchronization at the end.
        for start in range(0, n, GRAPH_ROWS):
            end = min(n, start + GRAPH_ROWS)
            self.device[:end-start].copy_(self.inputs[start:end], non_blocking=True)
            self.graph.replay()
            self.outputs[start:end].copy_(self.prediction[:end-start], non_blocking=end < n)
        values = self.outputs[:n].numpy()
        if not np.isfinite(values).all():
            raise RuntimeError("Non-finite CUDA prediction")
        if verify:
            reference = actor(self.inputs[:n]).numpy()
            if not np.allclose(values, reference, rtol=1e-5, atol=1e-4):
                raise RuntimeError("CUDA predictions differ from the frozen CPU policy")
        self.calls += 1
        self.rows += n
        return values

    def _serve(self, clients, actor):
        # Each lane has at most one outstanding request. Poll futures too so a
        # worker that fails before its first request never strands its peers.
        verify = True
        while clients:
            clients = {pipe: f for pipe, f in clients.items() if not f.done()}
            if not clients:
                break
            spans = []
            n = 0
            for pipe in wait(clients, timeout=.002):
                try:
                    packet = pipe.recv_bytes(ROWS*INPUTS*4)
                except (EOFError, BrokenPipeError, ConnectionResetError):
                    del clients[pipe]
                    continue
                rows = np.frombuffer(packet, np.float32).reshape(-1, INPUTS)
                end = n + len(rows)
                if self.enabled:
                    self.inputs.numpy()[n:end] = rows
                spans.append((pipe, n, end))
                n = end
            if n and self.enabled:
                try:
                    values = self._predict(actor, n, verify)
                    verify = False
                except RuntimeError as error:
                    self._disable(error)
            for pipe, start, end in spans:
                try:
                    pipe.send_bytes(values[start:end] if self.enabled else b"")
                except (BrokenPipeError, ConnectionResetError):
                    del clients[pipe]

    @torch.inference_mode()
    def submit(self, lanes, dispatch, function, jobs):
        actor = jobs[0][0]
        if self.enabled and actor is not None and len(jobs) <= LANES:
            if any(job[0] is not actor for job in jobs):
                raise ValueError("Every lane must use the same frozen policy")
            try:
                self._prepare(actor)
            except RuntimeError as error:
                self._disable(error)
        if not self.enabled or actor is None or len(jobs) > LANES:
            return [lane.submit(dispatch, function, job) for lane, job in zip(lanes, jobs)]
        # Fresh endpoints isolate retries, changed policies and recycled workers.
        with ExitStack() as stack:
            clients = {}
            for lane, (_, batch, practice) in zip(lanes, jobs):
                server, client = Pipe()
                stack.enter_context(server)
                stack.enter_context(client)
                job = (Remote(actor, client), batch, practice)
                clients[server] = lane.submit(dispatch, function, job)
            self._serve(clients, actor)
            return list(clients.values())
