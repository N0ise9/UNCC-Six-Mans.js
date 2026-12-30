"""One causal replay batch for all architecture candidates. No validation gradients."""
from collections import deque
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import league_design as design
import league_imitation as imitation
import league_play_targets as play
from league_reconstruction import reconstruct, _links
from league_replay_features import _timing, encode
from match_freedom import PRESSES, _parameters

BATCH = 4096
AXES = ("throttle", "steer", "pitch", "yaw", "roll")


class Examples(NamedTuple):
    x: torch.Tensor
    history: torch.Tensor
    actions: torch.Tensor
    future: torch.Tensor
    play: torch.Tensor


def window(x, reset, main):
    # A midpoint uses the same six completed motor intervals as its owner.
    # Construct histories in time and seat order *before* shuffling decisions.
    owner = np.searchsorted(main, np.arange(len(x)), side="right")-1
    first = np.maximum.accumulate(np.where(reset[main], np.arange(len(main)), 0))
    prior = owner[:, None]-np.arange(6, 0, -1)
    index = torch.as_tensor(main[prior.clip(min=0)], device=x.device)
    valid = torch.as_tensor(prior >= first[owner, None], device=x.device)
    time = design.motion(x)
    return (time[index]*valid[:, :, None, None]).transpose(1, 2).contiguous()


def boost_history(x, rows, main):
    # The measured fuel already includes this interval's burn. With the
    # *next* active flag as target, today's flag is the last executed action.
    # Do not import commands across a cut or replace missing with "released".
    boost = rows[:, 16:].view(len(rows), -1, 21)[..., 17]
    valid = torch.zeros_like(boost, dtype=torch.bool)
    valid[1:] = _links(rows) & ((boost[1:] == 0.) | (boost[1:] == 1.))
    x[..., -11] = torch.where(valid, boost, 0.)
    owner = main[np.searchsorted(main, np.arange(len(rows)), side="right")-1]
    signed = torch.where(valid, 2*boost-1, 0.)
    x[..., imitation.BASE_WIDTH+imitation.V3_WIDTH+6] = signed[torch.as_tensor(owner, device=x.device)]


def spans(frames, stride):
    """Keep the native main/refinement phase when bounding long-game memory."""
    anchors = _timing(frames)[1] if len(frames) > stride else None
    for i in range(0, len(frames), stride):
        first, stop = max(0, i-960), min(i+stride, len(frames))
        if first:
            first = int(anchors[np.searchsorted(anchors, first, side="right")-1])
        yield first, i, stop


@torch.no_grad()
def batches(frames, device, inverse=None):
    count = 2*int(frames[0, 1])
    # Context overlaps. Each seat at each scored timestamp occurs exactly once.
    for first, i, stop in spans(frames, 54_000//count):
        part = frames[first:stop+150]
        rows = torch.as_tensor(part, device=device)
        x = encode(part, device, rows=rows)
        reset, main = _timing(part)
        boost_history(x, rows, main)
        history = window(x, reset, main)
        actions, future, decisions = imitation.targets(rows)
        actions = reconstruct(rows, actions)
        if inverse is not None:
            actions = inverse.apply(rows, actions)
        s = slice(i-first, stop-first)
        data = Examples(*(v[s].flatten(0, 1) for v in (x, history, actions, future, decisions)))
        if not (data.x.isfinite().all() & data.history.isfinite().all() &
                ~data.actions.isinf().any() & ~data.play.isinf().any() & ~data.future.isinf().any()
                & data.play[:, :play.LABELS].isfinite().all()):
            raise ValueError("Invalid design supervision")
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
    if model.name != "joint":
        return raw
    return torch.cat((model.actions(hidden, buttons), raw[:, 5:]), -1)


@torch.no_grad()
def reference(model, x, labels):
    """Transfer only measured, compatible decisions. Never supervise unknown controls."""
    mean, _, shift = _parameters(model(x), torch.tanh)
    return torch.cat((mean.clamp(-1, 1), (shift+model.bias_offset).sigmoid()), 1).masked_fill(
        ~labels.isfinite(), 0.)


class Accuracy:
    def __init__(self, rows=()):
        self.rows = deque(rows, maxlen=32)

    @torch.no_grad()
    def measure(self, policy, data, bias):
        x = data.x.clone()
        imitation.known_controls(x)
        counts = x.new_zeros(21)
        for i in range(0, len(x), BATCH):
            s = slice(i, i+BATCH)
            raw, _ = policy(x[s], data.history[s])
            mean, _, shift = _parameters(raw, torch.tanh)
            y = data.actions[s]
            err = (mean.clamp(-1, 1)-y[:, :5]).abs()
            valid, actual, predicted = y[:, 5:].isfinite(), y[:, 5:] > .5, shift+bias >= 0.
            counts += torch.cat((err.nansum(0), err.isfinite().sum(0),
                                 (predicted & actual).sum(0), (predicted & valid).sum(0),
                                 actual.sum(0), torch.stack(((mean[:, 2].abs().gt(.9) & y[:, 2].isfinite()).sum(),
                                                              (y[:, 2].abs() > .9).sum()))))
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
    def __init__(self, name, device, saved=None):
        self.model = design.Policy(name).to(device)
        self.aux = nn.Linear(self.model.width, imitation.FORECAST+play.WIDTH).to(device)
        self.params = [*self.model.parameters(), *self.aux.parameters()]
        self.optimizer = torch.optim.AdamW(self.params, lr=.00025, weight_decay=.0001,
                                            fused=torch.device(device).type == "cuda")
        self.bias = torch.as_tensor(PRESSES, device=device)
        self.ppo = torch.optim.Adam(self.model.parameters(), lr=.000025,
                                    fused=torch.device(device).type == "cuda")
        self.validation = Accuracy(saved["metrics"] if saved else ())
        if saved:
            self.model.load_state_dict(saved["model"])
            self.aux.load_state_dict(saved["aux"])
            self.optimizer.load_state_dict(saved["optimizer"])
            self.ppo.load_state_dict(saved["ppo"])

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

    def fit(self, data, teacher, examples, source):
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
        # Never distill an inherited saturation on a missing or conflicting label.
        mean, _, shift = _parameters(raw, torch.tanh)
        output = torch.cat((mean, (shift+self.bias).sigmoid()), 1)
        trust = (teacher-y).abs() < .2
        transfer = ((output-teacher).square()*trust).sum(1)
        future, tactical = self.aux(hidden).split((imitation.FORECAST, play.WIDTH), 1)
        motion = F.smooth_l1_loss(future, z.nan_to_num(), beta=.2, reduction="none")*z.isfinite()
        anticipate = play.objective(tactical, labels[:, play.LABELS:])
        fade = max(0., 1.-examples/20_000_000)
        loss = (focus*controls + .15*fade*transfer + .25*motion.mean(1)+.08*anticipate).mean()
        lr = max(.000012, .00025*(10_000_000/max(examples, 10_000_000))**.5)
        # A batch contains one source. Scale the actual Adam step so the
        # rank preference survives normalization and gradient clipping.
        self.update(loss, lr*imitation.SOURCE_WEIGHT[source])
        return loss.detach()


def teach(students, rows, source, teacher, examples, seconds=None):
    """A single draw, order and prior-command perturbation for every design."""
    order = torch.randperm(len(rows.x), device=rows.x.device)
    loss, events = {}, []
    for start in range(0, len(order), BATCH):
        idx = order[start:start+BATCH]
        batch = Examples(*(v[idx] for v in rows))
        target = reference(teacher, batch.x, batch.actions)
        imitation.perturb_history(batch.x, probability=.35)
        for name, student in students.items():
            if seconds is not None:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
            value = student.fit(batch, target, examples[name]+start, source)
            if seconds is not None:
                b.record()
                events.append((name, a, b))
            loss[name] = loss.get(name, 0.) + value*len(idx)
    result = {k: float(v / len(order)) for k, v in loss.items()}
    for name, a, b in events:
        seconds[name] += a.elapsed_time(b)/1000.
    return result
