"""CUDA graph for one fixed-size design imitation step, including fused AdamW."""

import warnings

import torch
from torch import nn
from torch.optim.adamw import adamw

import league_imitation as imitation


class HistoryGraph:
    """One shared augmentation draw, before any design sees the batch."""

    def __init__(self, x, *, preserve_buttons=False):
        self.x = torch.zeros_like(x)
        self.order = torch.zeros(len(x), dtype=torch.int64, device=x.device)
        self.owner = torch.cuda.current_stream(x.device)
        stream = torch.cuda.Stream(x.device)
        stream.wait_stream(self.owner)
        try:
            # Warmup must never consume random draws from the trainer. PyTorch
            # advances the same CUDA generator exactly once per real replay.
            with torch.random.fork_rng(devices=[x.device]), torch.cuda.stream(stream):
                options = dict(
                    probability=0.35,
                    order=self.order,
                    preserve_buttons=preserve_buttons,
                )
                for _ in range(3):
                    imitation.perturb_history(self.x, **options)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    imitation.perturb_history(self.x, **options)
        finally:
            self.owner.wait_stream(stream)

    def apply(self, x):
        self.x.copy_(x)
        # Preserve randperm's original place in the RNG sequence. Its
        # temporary sorting buffers need no lifetime beyond this call.
        torch.randperm(len(x), device=x.device, out=self.order)
        self.graph.replay()
        return self.x


def perturb(students, x):
    """Apply the same augmentation to full batches and exact-shape tails."""
    first = next(iter(students.values()))
    preserve_buttons = first.model.name == "large"
    capture = first.capture and len(x) == first.batch_size
    if capture and first.history_graph is None:
        graph = False
        if torch.cuda.mem_get_info(x.device)[0] >= 2 * 2**30:
            try:
                graph = HistoryGraph(x, preserve_buttons=preserve_buttons)
            except (RuntimeError, NotImplementedError, MemoryError) as exc:
                warnings.warn(
                    f"Using ordinary history augmentation after capture failed: {exc}"
                )
        for student in students.values():
            student.history_graph = graph
    graph = first.history_graph
    if capture and graph and graph.owner == torch.cuda.current_stream(x.device):
        return graph.apply(x)
    imitation.perturb_history(x, probability=0.35, preserve_buttons=preserve_buttons)
    return x


class FitGraph:
    """Keep one graph per student. All stochastic preprocessing stays outside."""

    @classmethod
    def create(cls, student, batch, teacher):
        (group,) = student.optimizer.param_groups
        if (
            not group["fused"]
            or group["amsgrad"]
            or group["maximize"]
            or torch.cuda.mem_get_info(batch.x.device)[0] < 2 * 2**30
        ):
            return None
        try:
            return cls(student, batch, teacher)
        except (RuntimeError, NotImplementedError, MemoryError) as exc:
            # No real update has run. Once replay has been submitted, errors
            # must propagate rather than risk applying an update twice.
            warnings.warn(
                f"Design {student.model.name} using ordinary AdamW after capture failed: {exc}"
            )
            return None

    def __init__(self, student, batch, teacher):
        self.data = type(batch)(*(torch.zeros_like(v) for v in batch))
        self.guided = teacher is not None
        self.target = torch.zeros_like(teacher) if self.guided else None
        self.guide = batch.x.new_zeros(())
        self.rate = batch.x.new_zeros(())
        # Fused AdamW skips weights, moments and step increments on found_inf.
        # Keep it forced on throughout warmup and graph construction.
        self.blocked = batch.x.new_ones(())
        self.pending = False
        # Hold the captured storage, never the student or another graph. A
        # direct optimizer reload can replace the entire moments dictionary.
        self.moments = student.optimizer.state
        device = batch.x.device
        for p in student.params:
            state = student.optimizer.state[p]
            if not state:
                state.update(
                    step=torch.zeros((), device=device),
                    exp_avg=torch.zeros_like(p),
                    exp_avg_sq=torch.zeros_like(p),
                )
            else:
                state["step"] = state["step"].to(device)
        owner = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device)
        stream.wait_stream(owner)
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._record(student)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self._record(student)
                # Tail batches and PPO reuse these parameters, replacing
                # their .grad references. Keep the captured buffers alive.
                self.gradients = [p.grad for p in student.params]
                self.blocked.zero_()
        finally:
            owner.wait_stream(stream)

    def _record(self, student):
        student.optimizer.zero_grad(set_to_none=True)
        loss = student.objective(self.data, self.target, self.guide)
        self.loss = loss.detach()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(student.params, 1.0)
        self.blocked.logical_or_(~(norm.isfinite() & self.loss.isfinite()))
        (group,) = student.optimizer.param_groups
        params = [p for p in student.params if p.grad is not None]
        states = [student.optimizer.state[p] for p in params]
        with torch.no_grad():
            adamw(
                params,
                [p.grad for p in params],
                [v["exp_avg"] for v in states],
                [v["exp_avg_sq"] for v in states],
                [],
                [v["step"] for v in states],
                fused=True,
                capturable=True,
                found_inf=self.blocked,
                lr=self.rate,
                amsgrad=False,
                maximize=False,
                beta1=group["betas"][0],
                beta2=group["betas"][1],
                weight_decay=group["weight_decay"],
                eps=group["eps"],
            )

    def step(self, batch, teacher, guide, lr):
        for dest, source in zip(self.data, batch, strict=True):
            dest.copy_(source)
        if self.guided:
            self.target.copy_(teacher)
            self.guide.fill_(guide)
        self.rate.fill_(lr)
        self.graph.replay()
        self.pending = True
        return self.loss.clone()

    def check(self):
        if self.pending:
            if self.blocked:
                raise FloatingPointError("Nonfinite design imitation update")
            self.pending = False
