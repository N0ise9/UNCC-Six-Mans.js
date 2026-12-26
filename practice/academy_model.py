"""A fresh, goal-conditioned driving policy. Inputs are car-relative, in game units."""
from math import pi

import numpy as np
import torch
from torch import nn


TURN_CLEARANCE = 410.


def _open_turn(x, distance, clearance):
    # At steering lock, a target alongside the car can sit inside its
    # turning circle forever. Straighten to make room for another approach.
    return (distance > 80) & (distance < clearance) & (x < .2 * distance)


def _settle(distance, forward, lateral, release):
    return (distance < release) & (forward.square() + lateral.square() < 25**2)


def instructor(states, aim=65., *, precision=False):
    """An analytic demonstration, never mixed into the learner's controls."""
    x, y, forward, lateral, spin = states.unbind(-1)
    angle = torch.atan2(y, x)
    distance = torch.sqrt(x.square() + y.square())
    # Turn tightly while facing away. Allow speed to build as the nose comes
    # around. Account for one controller interval before braking to a stop.
    corner = 510 + 900 * torch.exp(-1.75 * angle.abs())
    stopping = torch.sqrt(5400 * (distance - aim - forward.clamp_min(0) / 15).relu())
    desired = torch.minimum(corner, stopping)
    throttle = ((desired - forward) / 160).clamp(-1, 1)
    # Avoid alternating forward and reverse on consecutive ticks at rest.
    throttle = torch.where((distance < aim + min(45., aim + 17)) & (forward.abs() < 115), 0., throttle)
    steer = (angle * 3.7 - spin * .22 - lateral / 900).clamp(-1, 1)
    if precision:
        # Demonstrate smooth low-speed corrections and explicitly releasing
        # the pedal. This branch only produces labels and reference times.
        corner = 550 + 980 * torch.exp(-1.55 * angle.abs())
        stop = torch.sqrt(5400 * (distance - forward.clamp_min(0) / 15).relu())
        desired = torch.minimum(torch.minimum(corner, stop), 12 * (distance - aim).relu())
        throttle = ((desired - forward) / 145).clamp(-1, 1)
        throttle = torch.where((distance < 1.3) & (forward.abs() < 35), 0., throttle)
        steer = (angle * 5 - spin * .22 - lateral / 900).clamp(-1, 1)
    # A target inside the turning circle can trap the reference at any
    # level. Make space for a second approach even before fine braking.
    escape = _open_turn(x, distance, TURN_CLEARANCE)
    throttle = torch.where(escape, 1., throttle)
    steer = torch.where(escape, 0., steer)
    return torch.stack((throttle, steer), dim=-1)


class Driver(nn.Module):
    """Steering is symmetric when an entire approach is reflected left/right."""

    # Version one learned the simulator's original opposing-pedal brake.
    # Preserve that meaning when replaying a frozen driving certificate.
    _version = 2

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args, **kwargs)
        self._version = local_metadata.get("version", type(self)._version)

    def resume_practice(self):
        self._version = type(self)._version
        self.neutral.zero_()

    def __init__(self, precision=False):
        super().__init__()
        # Keep the buffer for replaying older checkpoints. Fresh drivers
        # can request even very small forward and reverse inputs immediately.
        self.register_buffer("neutral", torch.tensor(0.))
        self.net = nn.Sequential(nn.Linear(8, 128), nn.SiLU(),
                                 nn.Linear(128, 128), nn.SiLU(),
                                 nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 2))
        self.pedals = None
        if precision:
            # Two discrete motor choices calibrated by matched practice,
            # independent of backpropagation. Zero disables each choice.
            self.register_buffer("release_distance", torch.tensor(0.))
            self.register_buffer("turn_clearance", torch.tensor(0.))
            # Learn the tiny corrections and a discrete decision to coast.
            # The decision is distinct from predicting a small throttle.
            self.pedals = nn.Sequential(nn.Linear(8, 64), nn.SiLU(),
                                        nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))
            nn.init.zeros_(self.pedals[-1].weight)
            nn.init.zeros_(self.pedals[-1].bias)

    def forward(self, states, *, labels=False):
        x, y, forward, lateral, spin = states.unbind(-1)
        side = torch.where(y < 0, -1., 1.)
        distance = torch.sqrt(x.square() + y.square())
        angle = torch.atan2(y.abs(), x)
        features = torch.stack((angle, angle.clamp_max(.5) * 4,
                                distance / 2500, (distance / 400).clamp_max(1.5),
                                forward / 1200, lateral * side / 450, spin * side / 4,
                                forward.square() / 1440000), dim=-1)
        throttle, steer = self.net(features).unbind(-1)
        coast = None
        if self.pedals is not None:
            fine = torch.stack((distance / 3, distance / 20, distance / 100,
                                forward / 30, forward / 150, (distance - forward / 15) / 20,
                                x / 5, lateral * side / 80), dim=-1).clamp(-2, 2)
            adjust, coast = self.pedals(fine).unbind(-1)
            throttle = throttle + adjust
            if not self.training:
                settle = _settle(distance, forward, lateral, self.release_distance)
                throttle = torch.where((coast > 0.) | settle, 0., throttle)
                escape = _open_turn(x, distance, self.turn_clearance)
                throttle = torch.where(escape, 1., throttle)
                steer = torch.where(escape, 0., steer)
        if not self.training:
            # A single neutral pedal region, independent of the target and
            # the scoring rule. Learn continuous values before quantization.
            throttle = torch.where(throttle.abs() <= self.neutral, 0., throttle)
        actions = torch.stack((throttle, steer * side), dim=-1).clamp(-1, 1)
        return (actions, coast) if labels else actions


def scenarios(size, device):
    """Cover close braking and sharp turns even before the learner gets there."""
    d, a, v, l, s, kind = torch.rand((6, size), device=device).unbind()
    distance = torch.where(kind < .45, d * 550, 550 + d * 4350)
    angle = (2 * a - 1) * torch.where(kind > .72, .5, pi)
    return torch.stack((distance * angle.cos(), distance * angle.sin(),
                        1700 * v - 170, 500 * (l - .5), 8 * (s - .5)), dim=1)


class Controller:
    """A frozen, row-independent controller. Retry scales follow the original car IDs."""

    def __init__(self, model, scale=None, *, native_brake=False):
        self.model, self.scale = model, scale
        self.native_brake = native_brake or (isinstance(model, Driver) and model._version == 1)

    def shard(self, start, end):
        scale = self.scale[start:end] if self.scale is not None else None
        return Controller(self.model, scale, native_brake=self.native_brake)

    @torch.inference_mode()
    def __call__(self, batch: np.ndarray):
        actions = self.model(torch.from_numpy(batch)).numpy()
        return actions if self.scale is None else actions * self.scale


def controller(model, *, native_brake=False):
    return Controller(model, native_brake=native_brake)


def learn(model, optimizer, visits, *, steps, batch_size, aim=65., preferred=None):
    """Combine instructor labels with the actual inputs of higher-reward drives."""
    device = next(model.parameters()).device
    pool = torch.as_tensor(visits, device=device, dtype=torch.float32)
    if pool.ndim != 2 or pool.shape[1] != 5 or not len(pool):
        raise ValueError("Driving practice needs a nonempty rollout")
    paired = 0
    if preferred is not None:
        examples = torch.as_tensor(preferred, device=device, dtype=torch.float32)
        if examples.ndim != 2 or examples.shape[1] != 8 or not len(examples):
            raise ValueError("Expected state, action and reward advantage")
        paired = batch_size // 8
    real = batch_size // 2 - paired
    loss_total = torch.zeros((), device=device)
    for _ in range(steps):
        indices = torch.randint(len(pool), (real,), device=device)
        states = torch.cat((pool[indices], scenarios(batch_size - real - paired, device)))
        target = instructor(states, aim, precision=model.pedals is not None)
        if model.pedals is not None:
            # Distill the release point earned on paired starts into the
            # pedal head instead of teaching a conflicting last-moment tap.
            distance = torch.linalg.vector_norm(states[:, :2], dim=1)
            settle = _settle(distance, states[:, 2], states[:, 3], model.release_distance)
            target[:, 0].masked_fill_(settle, 0.)
        if paired:
            winners = examples[torch.randint(len(examples), (paired,), device=device)]
            states = torch.cat((states, winners[:, :5]))
            target = torch.cat((target, winners[:, 5:7]))
        predictions, coast = model(states, labels=True)
        errors = (predictions - target).square().mean(dim=1)
        if coast is not None:
            release = (target[:, 0] == 0).float()
            errors = errors + .02 * nn.functional.binary_cross_entropy_with_logits(
                coast, release, reduction="none")
        if paired:
            # Bound the influence of a rare, very short rescue.
            weights = winners[:, 7].clamp(max=1.)
            loss = errors[:-paired].mean() + .25 * (weights * errors[-paired:]).mean()
        else:
            loss = errors.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_total += loss.detach()
    # Only one host synchronization per block of updates.
    result = loss_total.item() / steps
    if not np.isfinite(result):
        raise FloatingPointError("Non-finite driving loss")
    return result
