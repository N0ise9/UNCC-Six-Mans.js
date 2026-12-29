"""Tensor-only rollouts and PPO for an isolated copy of Norm's direct driver.

The movement selector, Academy, promotion state and live trainer are outside
this experiment. Only the raw eight-control policy and its critic are trained.
"""

from copy import deepcopy
from io import BytesIO
from pathlib import Path
from typing import NamedTuple

import torch
from torch.nn import functional as F

from match_freedom import DirectLearner, INPUTS, MAX_KL, _parameters


class Sample(NamedTuple):
    controls: torch.Tensor  # Sent to physics.
    action: torch.Tensor  # Before saturation. Keep this one for PPO.
    log_prob: torch.Tensor
    value: torch.Tensor


@torch.no_grad()
def advantages(
    rewards,
    value,
    done,
    last,
    *,
    timeout=None,
    timeout_value=None,
    gamma=0.992,
    lam=0.993
):
    """Per-car GAE. A time limit bootstraps from the last pre-reset state
    and cuts the trace. A terminal cuts both. Match the live learner's decay.
    """
    if (
        rewards.shape != value.shape
        or done.shape != value.shape
        or done.dtype != torch.bool
        or not value.ndim
        or not len(value)
        or last.shape != value.shape[1:]
    ):
        raise ValueError("Invalid rollout or bootstrap shape")
    following = torch.cat((value[1:], last.unsqueeze(0)))
    stop = done
    if timeout is not None or timeout_value is not None:
        if (
            timeout is None
            or timeout_value is None
            or timeout.dtype != torch.bool
            or timeout.shape != value.shape
            or timeout_value.shape != value.shape
        ):
            raise ValueError("Timeout requires a matching pre-reset bootstrap")
        following = torch.where(timeout, timeout_value, following)
        stop = done | timeout
    result = rewards + gamma * following.masked_fill(done, 0.0) - value
    # Compose adjacent affine recurrences in parallel. Logarithmic launch
    # count, and no division by tiny discount powers on long episodes.
    scale = (~stop).to(value.dtype) * (gamma * lam)
    length = 1
    while length < len(value):
        result[:-length].addcmul_(scale[:-length], result[length:].clone())
        scale[:-length].mul_(scale[length:].clone())
        length *= 2
    return result


def _log_prob(dist, action):
    return dist[0].log_prob(action[..., :5]).sum(-1) + dist[1].log_prob(
        action[..., 5:]
    ).sum(-1)


class Actor:
    inputs = INPUTS
    max_rows = 524288
    chunk = 8192

    def __init__(self, generation, device, state):
        self.generation = generation
        self.driver = DirectLearner(device, state)
        self.parent = None

    def anchor(self, parent):
        """Limit cumulative policy drift across a long self-play run."""
        self.parent = deepcopy(self.model).requires_grad_(False)
        self.parent.load_state_dict(parent)
        for group in self.optimizer.param_groups:
            group["lr"] = min(group["lr"], 3e-5)

    @property
    def model(self):
        return self.driver.model

    @property
    def optimizer(self):
        return self.driver.optimizer

    @classmethod
    def from_checkpoint(cls, home, device):
        # Close the live checkpoint immediately so the trainer can rotate it.
        snapshot = BytesIO((Path(home) / "match" / "training.pt").read_bytes())
        data = torch.load(snapshot, map_location="cpu", weights_only=True)
        try:
            report = data["report"]
            generation = report["generation"]
            info = report["freedom"]["autonomous"]
            state = data["independent"]["autonomous"]
            if (
                report["stage"] == 7
                and type(generation) is int
                and info["ready"] is True
                and 0 <= state["steps"] == info["updates"] <= generation
            ):
                return cls(generation, device, state)
        except (KeyError, TypeError) as exc:
            raise ValueError("Missing autonomous driver checkpoint") from exc
        raise ValueError("No consistent stage 7 autonomous driver checkpoint")

    @torch.no_grad()
    def actions(self, x):
        """Deterministic controls, preserving field and seat dimensions."""
        mean, _, shift = _parameters(self.driver.model(x), torch.tanh)
        return torch.cat((mean.clamp(-1.0, 1.0), shift + self.driver.bias >= 0.0), -1)

    @torch.no_grad()
    def values(self, x):
        return self.driver.model(x)[..., -1]

    @torch.no_grad()
    def sample(self, x, *, generator=None):
        output = self.driver.model(x)
        dist = self.driver._distribution(output)
        axes, buttons = dist
        noise = torch.randn(
            axes.loc.shape, device=x.device, dtype=x.dtype, generator=generator
        )
        presses = torch.bernoulli(buttons.probs, generator=generator)
        action = torch.cat((axes.loc + axes.scale * noise, presses), -1)
        return Sample(
            action.clamp(-1.0, 1.0), action, _log_prob(dist, action), output[..., -1]
        )

    @torch.enable_grad()
    def update(
        self,
        x,
        action,
        log_prob,
        value,
        rewards,
        done,
        next_x,
        *,
        timeout=None,
        timeout_value=None,
        epochs=4
    ):
        """Train on one on-policy [time, ..., feature] window, in memory only.

        next_x is the following observation per car. The done flag is only for
        true terminals. Keep windows short enough to fit observation storage.
        """
        n = value.numel()
        if (
            not 0 < n <= self.max_rows
            or type(epochs) is not int
            or not 1 <= epochs <= 4
            or x.shape != (*value.shape, INPUTS)
            or action.shape != (*value.shape, 8)
            or next_x.shape != (*value.shape[1:], INPUTS)
            or log_prob.shape != value.shape
        ):
            raise ValueError("Invalid PPO window dimensions or update budget")
        model, optim = self.driver.model, self.driver.optimizer
        with torch.no_grad():
            last = self.values(next_x)
            adv = advantages(
                rewards, value, done, last, timeout=timeout, timeout_value=timeout_value
            )
            targets = (adv + value).reshape(n)
            adv = (
                (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(0.03)
            ).reshape(n)
            x, action, log_prob = (
                x.reshape(n, INPUTS),
                action.reshape(n, 8),
                log_prob.reshape(n),
            )
            # Keep hidden activations bounded even with many parallel fields.
            batches = x.split(self.chunk)
            old = torch.cat([model(batch) for batch in batches])
            previous = self.driver._distribution(old)
            buttons = action[:, 5:]
            # Scalar norm checks avoid an observation-sized temporary.
            valid = (
                torch.isfinite(torch.linalg.vector_norm(x))
                & torch.isfinite(torch.linalg.vector_norm(next_x))
                & torch.isfinite(log_prob).all()
                & torch.isfinite(action).all()
                & torch.isfinite(targets).all()
                & torch.isfinite(adv).all()
                & ((buttons == 0.0) | (buttons == 1.0)).all()
                & (x[:, -8:] == 0.0).all()
                & (next_x[..., -8:] == 0.0).all()
                & torch.isclose(old[:, -1], value.reshape(n), atol=0.005).all()
                & torch.isclose(_log_prob(previous, action), log_prob, atol=0.005).all()
            )
            if not valid.item():
                raise ValueError("Stale or invalid direct control rollout")
            opening = ((x[:, 13] == 1.0) & (x[:, 26] == 0.0)).float()
            if self.parent is not None:
                reference = torch.cat([self.parent(batch) for batch in batches])

        def objectives(output, rows):
            dist = self.driver._distribution(output)
            ratio = (
                (_log_prob(dist, action[rows]) - log_prob[rows])
                .clamp(-16.0, 16.0)
                .exp()
            )
            policy = -torch.minimum(
                ratio * adv[rows], ratio.clamp(0.82, 1.18) * adv[rows]
            ).mean()
            critic = F.smooth_l1_loss(output[:, -1], targets[rows])
            entropy = sum(d.entropy().sum(-1) for d in dist).mean()
            drift = output.new_zeros(())
            if self.parent is not None:
                frozen = self.driver._distribution(reference[rows])
                drift = sum(torch.distributions.kl_divergence(a, b).sum(-1)
                            for a, b in zip(frozen, dist)).mean()
            return policy, critic, entropy, ratio, drift

        params = tuple(model.parameters())
        accepted = 0
        output, kl = old, old.new_zeros(())
        for _ in range(epochs):
            optim.zero_grad(set_to_none=True)
            for i, batch in enumerate(batches):
                start = i * self.chunk
                policy, critic, entropy, _, drift = objectives(
                    model(batch), slice(start, start + len(batch))
                )
                (
                    (policy + 0.5 * critic - 0.001 * entropy + 0.05 * drift) * (len(batch) / n)
                ).backward()
            torch.nn.utils.clip_grad_norm_(params, 0.75, error_if_nonfinite=True)
            # Same joint-distribution budget as the raw learner, including a
            # separate kickoff check so open play cannot hide run-up damage.
            with torch.no_grad():
                before = [p.clone() for p in params]
                moments = deepcopy(optim.state_dict())
                optim.step()
                for attempt in range(9):
                    proposed = torch.cat([model(batch) for batch in batches])
                    current = self.driver._distribution(proposed)
                    shift = sum(
                        torch.distributions.kl_divergence(a, b).sum(-1)
                        for a, b in zip(previous, current)
                    )
                    change = torch.maximum(
                        shift.mean(),
                        (shift * opening).sum() / opening.sum().clamp_min(1),
                    )
                    if change.item() <= MAX_KL:
                        output, kl = proposed, change
                        accepted += 1
                        break
                    for p, prior in zip(params, before):
                        p.lerp_(prior, 0.5)
                else:
                    for p, prior in zip(params, before):
                        p.copy_(prior)
                    optim.load_state_dict(moments)
                    # Keep any earlier accepted epochs and their exact metrics.
                    break
                if attempt:
                    break
        with torch.no_grad():
            policy, critic, entropy, ratio, drift = objectives(output, slice(None))
            if accepted:
                self.driver.steps += 1
            return dict(
                decisions=n,
                epochs=accepted,
                policyLoss=policy.item(),
                valueLoss=critic.item(),
                entropy=entropy.item(),
                kl=kl.item(),
                parentKL=drift.item(),
                clipPct=100.0 * ((ratio - 1.0).abs() > 0.18).float().mean().item(),
            )
