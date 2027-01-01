"""One causal replay batch for all architecture candidates. No validation gradients."""
from collections import deque
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import league_design as design
from league_design_fit import FitGraph, perturb
import league_imitation as imitation
import league_play_targets as play
from league_design_targets import targets as design_targets
from league_reconstruction import _links, steering_intervals
from league_replay_features import _timing, encode
from match_freedom import PRESSES, _parameters

BATCH = 4096
TRANSFER_END = 20_000_000
AXES = ("throttle", "steer", "pitch", "yaw", "roll")


class Examples(NamedTuple):
    x: torch.Tensor
    history: torch.Tensor
    actions: torch.Tensor
    future: torch.Tensor
    play: torch.Tensor


def window(x, reset, main, owner=None, length=6, *, memory=None):
    # A midpoint uses the same completed motor intervals as its owner.
    # Construct histories in time and seat order *before* shuffling decisions.
    main = torch.as_tensor(main, device=x.device)
    reset = torch.as_tensor(reset, device=x.device)
    if owner is None:
        owner = torch.searchsorted(main, torch.arange(len(x), device=x.device), right=True)-1
    first = torch.where(reset[main], torch.arange(len(main), device=x.device), 0).cummax(0).values
    prior = owner[:, None]-torch.arange(length, 0, -1, device=x.device)
    index = main[prior.clamp_min(0)]
    valid = prior >= first[owner, None]
    time = design.motion(x)
    samples = (time[index]*valid[:, :, None, None]).transpose(1, 2)
    return samples.contiguous() if memory is None else torch.cat((samples, memory), 2)


def button_history(x, rows, owner_ticks, *, large):
    """Observed controls of the interval ending at this packet.

    Fuel already reflects boost use. The large driver's steering and
    powerslide flags also arrive together with the measured turn. Keep
    that pair together even for a one-packet tap or an airborne pre-slide.
    """
    count = 2 if large else 1
    buttons = rows[:, 16:].view(len(rows), -1, 21)[..., 17:17+count]
    valid = torch.zeros_like(buttons, dtype=torch.bool)
    valid[1:] = _links(rows)[..., None] & ((buttons[1:] == 0.) | (buttons[1:] == 1.))
    # At a midpoint only the immediate command advances. The signed
    # history still belongs to the preceding main tick. Zero means unknown
    # there, while -1 indicates a verified release.
    x[..., -11:-11+count] = torch.where(valid, buttons, 0.)
    signed = torch.where(valid, 2*buttons-1, 0.)
    start = imitation.BASE_WIDTH+imitation.V3_WIDTH+6
    x[..., start:start+count] = signed[owner_ticks]
    if large:
        return buttons[..., 1].masked_fill(~valid[..., 1], torch.nan)


def steering_history(x, observed, owner_ticks):
    # The direct command is refreshed at every packet. A midpoint retains
    # the main tick's earlier context, including its own availability flag.
    recent = imitation.BASE_WIDTH+imitation.V3_WIDTH
    prior = observed.nan_to_num()
    x[..., -16] = prior
    x[..., recent+1] = prior[owner_ticks]
    x[..., recent+9] = observed.isfinite()[owner_ticks]


def spans(frames, stride):
    """Keep the native main/refinement phase when bounding long-game memory."""
    anchors = _timing(frames)[1] if len(frames) > stride else None
    for i in range(0, len(frames), stride):
        first, stop = max(0, i-960), min(i+stride, len(frames))
        if first:
            first = int(anchors[np.searchsorted(anchors, first, side="right")-1])
        yield first, i, stop


@torch.no_grad()
def batches(frames, device, inverse=None, *, large=False, validation=False, aerials=None, passes=None):
    count = 2*int(frames[0, 1])
    carry = None
    # Context overlaps. Each seat at each scored timestamp occurs exactly once.
    for first, i, stop in spans(frames, 54_000//count):
        # Cover the five-second intent target through 60 Hz, with room
        # for reconstruction. A gap or missing future is masked separately.
        part = frames[first:stop+(320 if large else 150)]
        rows = torch.as_tensor(part, device=device)
        x, reset, main = encode(part, device, rows=rows, with_timing=True, align_jumps=large)
        # Share the GPU's tick assignments between both history encodings.
        owner = torch.searchsorted(main, torch.arange(len(x), device=x.device), right=True)-1
        owner_ticks = main[owner]
        slide = button_history(x, rows, owner_ticks, large=large)
        s = slice(i-first, stop-first)
        memory = None
        if large:
            from league_memory import SHORT
            from league_memory_replay import summaries
            steering = steering_intervals(rows)
            steering_history(x, steering, owner_ticks)
            memory, carry = summaries(x, rows, reset, main, owner, s, carry)
        history = window(x, reset, main, owner, length=SHORT if large else 6, memory=memory)
        del memory
        actions, future, decisions = design_targets(rows, inverse)
        if large:
            from league_large_targets import targets
            from league_large_accuracy import previous_actions
            import league_intent
            # Only supervision sees the next packet. Shift before slicing
            # the overlap, deriving future targets or measuring transitions.
            # The first interval is unknown so the final target is NaN.
            actions[..., 1] = steering.roll(-1, 0)
            actions[..., 7] = slide.roll(-1, 0)
            if validation:
                plans = league_intent.targets(rows, actions)
            else:
                from league_replay_mechanics import mask_late_takeoffs
                mask_late_takeoffs(rows, x, actions, _links(rows))
                play.emphasize_control(rows, actions, decisions)
                if aerials is not None:
                    from league_aerial_replay import emphasize
                    emphasize(rows, actions, decisions, s, aerials)
                if passes is not None:
                    from league_team_replay import emphasize as emphasize_passes
                    emphasize_passes(rows, actions, decisions, s, passes)
                # Carry only the prior aligned buttons as supervision. No
                # label can enter the observable state, even after shuffling.
                prior = previous_actions(rows, actions[..., 5:])
                decisions = torch.cat((decisions, targets(rows, actions, planning=True), prior), -1)
        data = Examples(*(v[s].flatten(0, 1) for v in (x, history, actions, future, decisions)))
        if not (data.x.isfinite().all() & data.history.isfinite().all() &
                ~data.actions.isinf().any() & ~data.play.isinf().any() & ~data.future.isinf().any()
                & data.play[:, :play.LABELS].isfinite().all()):
            raise ValueError("Invalid design supervision")
        if large and validation:
            # Use the timeline overlap to score the first command of a chunk
            # against the actual preceding command for that same player.
            from league_large_accuracy import held_out
            data = held_out(data, rows, actions, s, plans)
        yield data


def control_loss(raw, target, bias):
    """Per-axis denominators, latent correction on all five axes, no missing-axis anchor."""
    mean, _, shift = _parameters(raw, torch.tanh)
    valid = target.isfinite()
    y = target.nan_to_num()
    axes = F.smooth_l1_loss(mean, y[:, :5], beta=.18, reduction="none")
    latent = torch.atanh(y[:, :5].clamp(-1., 1.) / 1.1)
    axes = axes + .12*(raw[:, :5]-latent).abs()
    # A weighted positive-only BCE changes the press threshold at deployment.
    # A shared weight for both classes preserves the meaning of a zero logit.
    buttons = F.binary_cross_entropy_with_logits(shift+bias, y[:, 5:], reduction="none")
    terms = torch.cat((axes, buttons), 1)*valid
    # Don't amplify a lone marginal aerial estimate thousands of times.
    return terms*(len(raw)/valid.sum(0).clamp_min(max(8, len(raw)//96)))


def joint_raw(model, hidden, raw, buttons):
    if model.name not in ("joint", "large"):
        return raw
    return torch.cat((model.actions(hidden, buttons), raw[:, 5:]), -1)


@torch.no_grad()
def reference(model, x, labels):
    """Transfer only measured, compatible decisions. Never supervise unknown controls."""
    mean, _, shift = _parameters(model(x), torch.tanh)
    return torch.cat((mean.clamp(-1, 1), (shift+model.bias_offset).sigmoid()), 1).masked_fill(
        ~labels.isfinite(), 0.)


class Accuracy:
    width = 21

    def __init__(self, rows=()):
        self.rows = deque(rows, maxlen=32)

    def counts(self, data, s, mean, predicted):
        y = data.actions[s]
        err = (mean.clamp(-1, 1)-y[:, :5]).abs()
        valid, actual = y[:, 5:].isfinite(), y[:, 5:] > .5
        return torch.cat((err.nansum(0), err.isfinite().sum(0),
                          (predicted & actual).sum(0), (predicted & valid).sum(0),
                          actual.sum(0), torch.stack(((mean[:, 2].abs().gt(.9) & y[:, 2].isfinite()).sum(),
                                                       (y[:, 2].abs() > .9).sum()))))

    @torch.no_grad()
    def measure(self, policy, data, bias):
        x = data.x.clone()
        imitation.known_controls(x)
        counts = x.new_zeros(self.width)
        size = 2048 if getattr(policy, "name", None) == "large" else BATCH
        for i in range(0, len(x), size):
            s = slice(i, i+size)
            raw, _ = policy(x[s], data.history[s])
            mean, _, shift = _parameters(raw, torch.tanh)
            counts += self.counts(data, s, mean, shift+bias >= 0.)
        return counts

    def result(self):
        if not self.rows:
            return None
        t = np.asarray(self.rows, np.float64).sum(0)
        result = {k: round(float(t[i]/t[i+5]), 5) if t[i+5] else None for i, k in enumerate(AXES)}
        f1 = 2*t[10:13]/np.maximum(1., t[13:16]+t[16:19])
        return dict(result, buttons=round(float(f1.mean()), 5), airSamples=int(t[7]),
                    pitchExtreme=round(float(t[19]/t[7]), 5) if t[7] else None,
                    expectedExtreme=round(float(t[20]/t[7]), 5) if t[7] else None)


class Student:
    batch_size = BATCH
    def __init__(self, name, device, saved=None):
        self.model, self.aux = self.build(name)
        self.model.to(device)
        self.aux.to(device)
        self.params = [*self.model.parameters(), *self.aux.parameters()]
        self.optimizer = torch.optim.AdamW(self.params, lr=.00025, weight_decay=.0001,
                                            fused=torch.device(device).type == "cuda")
        self.bias = torch.as_tensor(PRESSES, device=device)
        self.ppo = torch.optim.Adam(self.model.parameters(), lr=.000025,
                                    fused=torch.device(device).type == "cuda")
        self.validation = Accuracy(saved["metrics"] if saved else ())
        self.fast = None
        self.history_graph = None
        self.capture = self.bias.is_cuda
        if saved:
            self.model.load_state_dict(saved["model"])
            self.aux.load_state_dict(saved["aux"])
            self.optimizer.load_state_dict(saved["optimizer"])
            self.ppo.load_state_dict(saved["ppo"])

    def build(self, name):
        model = design.Policy(name)
        return model, nn.Linear(model.width, imitation.FORECAST+play.WIDTH)

    def rate(self, examples):
        return max(.000012, .00025*(10_000_000/max(examples, 10_000_000))**.5)

    def state(self):
        return dict(model=self.model.state_dict(), aux=self.aux.state_dict(),
                    optimizer=self.optimizer.state_dict(), ppo=self.ppo.state_dict(),
                    metrics=list(self.validation.rows))

    def reinforce(self, loss):
        self.ppo.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), .5, error_if_nonfinite=True)
        self.ppo.step()

    def update(self, loss, lr):
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
        self.optimizer.step()
        return norm.detach()

    def objective(self, data, teacher, guide):
        x, h, y, z, labels = data
        raw, hidden = self.model(x, h)
        # On partial button labels use the driver's own discrete decision.
        buttons = torch.where(y[:, 5:].isfinite(), y[:, 5:],
                              (_parameters(raw, torch.tanh)[2]+self.bias >= 0).float())
        raw = joint_raw(self.model, hidden, raw, buttons)
        terms = control_loss(raw, y, self.bias)
        focus = labels[:, play.PRIORITY]
        focus = .6+.4*focus/focus.mean().clamp_min(.01)
        controls = terms[:, :2].sum(1) + .32*terms[:, 2:5].sum(1) + .65*terms[:, 5:].sum(1)
        loss = focus*controls
        if teacher is not None:
            # Never distill an inherited saturation on a missing or conflicting label.
            mean, _, shift = _parameters(raw, torch.tanh)
            output = torch.cat((mean, (shift+self.bias).sigmoid()), 1)
            trust = (teacher-y).abs() < .2
            transfer = ((output-teacher).square()*trust).sum(1)
            loss = loss+guide*transfer
        future, tactical = self.aux(hidden).split((imitation.FORECAST, play.WIDTH), 1)
        motion = F.smooth_l1_loss(future, z.nan_to_num(), beta=.2, reduction="none")*z.isfinite()
        anticipate = play.objective(tactical, labels[:, play.LABELS:])
        return (loss+.25*motion.mean(1)+.08*anticipate).mean()

    def check_fit(self):
        if self.fast is not None:
            self.fast.check()

    def fit(self, data, teacher, examples, source, *, defer=False):
        guide = .15*max(0., 1.-examples/TRANSFER_END)
        if not guide:
            teacher = None
        elif teacher is None:
            raise ValueError("Missing design teacher during transfer")
        lr = self.rate(examples)
        # A batch contains one source. Scale the actual Adam step so the
        # rank preference survives normalization and gradient clipping.
        lr *= imitation.SOURCE_WEIGHT[source]
        if self.capture and len(data.x) == self.batch_size:
            if self.fast is not None and (self.fast.guided != (teacher is not None)
                                          or self.fast.moments is not self.optimizer.state):
                self.check_fit()
                self.fast = None
            if self.fast is None:
                self.fast = FitGraph.create(self, data, teacher)
                self.capture = self.fast is not None
            if self.fast is not None:
                loss = self.fast.step(data, teacher, guide, lr)
                self.optimizer.param_groups[0]["lr"] = lr
                if not defer:
                    self.check_fit()
                return loss
        # Preserve the original reduction shape and denominators on short
        # batches. Never let them advance past a rejected captured step.
        self.check_fit()
        loss = self.objective(data, teacher, guide)
        self.update(loss, lr)
        return loss.detach()


def teach(students, rows, source, teacher, examples, seconds=None):
    """A single draw, order and prior-command perturbation for every design."""
    order = torch.randperm(len(rows.x), device=rows.x.device)
    loss, events = {}, []
    size, = {s.batch_size for s in students.values()}
    for start in range(0, len(order), size):
        idx = order[start:start+size]
        batch = Examples(*(v[idx] for v in rows))
        guided = any(examples[name]+start < TRANSFER_END for name in students)
        target = reference(teacher, batch.x, batch.actions) if guided else None
        batch = batch._replace(x=perturb(students, batch.x))
        for name, student in students.items():
            if seconds is not None:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
            value = student.fit(batch, target, examples[name]+start, source, defer=True)
            if seconds is not None:
                b.record()
                events.append((name, a, b))
            loss[name] = loss.get(name, 0.) + value*len(idx)
    result = {k: float(v / len(order)) for k, v in loss.items()}
    for student in students.values():
        student.check_fit()
    for name, a, b in events:
        seconds[name] += a.elapsed_time(b)/1000.
    return result
