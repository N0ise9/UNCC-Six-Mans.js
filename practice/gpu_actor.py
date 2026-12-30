"""Tensor-only rollouts and PPO for an isolated copy of Norm's direct driver.

Competitive practice can include the movement selector and its correction
policy. Standalone self-play excludes controls from frozen movements.
"""

from copy import deepcopy
from io import BytesIO
from numbers import Real
from pathlib import Path
from typing import NamedTuple

import torch
from torch.nn import functional as F

from match_freedom import (
    DirectLearner,
    INPUTS,
    MAX_KL,
    _imitation,
    _parameters,
)
from match_retention import LENGTH, LIMIT
from match_policy import BASE_WIDTH

GAMMA = 0.992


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
    gamma=GAMMA,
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


@torch.no_grad()
def _opponent_advantages(adv, opponent, eligible=None, *, balance_champion=False):
    """Balance the policy signal within each league opponent, keeping all rows.

    A lopsided match can have both a large value error and many more scoring
    events. Neither should set the baseline for ordinary self-play. Limit
    amplification in quiet groups to twice the previous global scaling.
    """
    from league_schedule import RIVALS

    adv = adv.flatten()
    groups = torch.arange(len(RIVALS), device=adv.device)[:, None] == opponent.flatten()
    if eligible is not None:
        groups &= eligible.flatten()
    count = groups.sum(1, dtype=adv.dtype)
    divisor = count.clamp_min(1.0)
    total = count.sum().clamp_min(1.0)
    sums = torch.where(groups, adv, 0.0).sum(1)
    mean = sums / divisor
    centered = (adv - mean[:, None]).masked_fill_(~groups, 0.0)
    within = centered.square().sum(1)
    # Recover the old, globally centered variance including between-group
    # differences. The critic always uses the original unscaled returns.
    before = within + count * (mean - sums.sum() / total).square()
    floor = (0.5 * (before.sum() / total).sqrt()).clamp_min(0.03)
    scale = torch.maximum((within / divisor).sqrt(), floor)
    weights = torch.ones_like(count)
    if balance_champion:
        # Both self-play teams learn. A champion game supplies only one.
        # Share their combined policy weight across the two opponents,
        # capping any champion row at 2x even during field transfers. Leave
        # history, Nexto, returns and critic targets unchanged.
        s, c = RIVALS.index("self"), RIVALS.index("champion")
        shift = torch.minimum((count[s]-count[c]).relu()*.5, count[c])
        weights[s] = 1. - shift/divisor[s]
        weights[c] = 1. + shift/divisor[c]
    scaled = (centered * (weights/scale)[:, None]).sum(0)

    # Share of squared advantages, not gradient norm or win probability.
    after = within * (weights/scale).square()

    def share(values):
        return 100.0 * values[RIVALS.index("nexto")] / values.sum().clamp_min(1e-16)

    diagnostics = torch.stack((share(count), share(before), share(after)))
    return scaled, diagnostics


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
        self.movement = None
        self.foundation = None
        self._lessons = None
        self.rehearsal_strength = 1.0
        self.league_jumps = False
        self.balance_champion = False
        self.adaptive_passes = False
        # Captured rollouts read this same address after every schedule change.
        self._scale = self.driver.bias.new_ones(())
        self.exploration = 1.0
        self.anchor_weight = 0.05
        self.legacy_parent = False

    @staticmethod
    def _check_scale(scale):
        if (
            isinstance(scale, bool)
            or not isinstance(scale, Real)
            or not 0.10 <= scale <= 1.0
        ):
            raise ValueError("Exploration must be between 0.10 and 1.0")

    def set_exploration(self, scale):
        """Change only between complete rollout/update pairs, on the rollout stream."""
        self._check_scale(scale)
        self.exploration = float(scale)
        self._scale.fill_(self.exploration)
        return self.exploration

    def schedule_exploration(self, update, *, start=0.40, end=0.18, decay=256):
        """Linear annealing by completed GPU updates, including those before resume."""
        self._check_scale(start)
        self._check_scale(end)
        if (
            type(update) is not int
            or update < 0
            or type(decay) is not int
            or decay <= 0
        ):
            raise ValueError("Expected a nonnegative update and positive decay length")
        scale = end if update >= decay else start + (end - start) * (update / decay)
        return self.set_exploration(scale)

    def _jump_temperature(self, x):
        """Explore jump timing around a reachable play, using only this observation.

        The midpoint refreshes velocity, distance and the last executed button.
        Its intercept estimate is still the one from the start of the tick.
        A zero temperature here selects the original exploration law.
        """
        if not self.league_jumps:
            return None
        dx, dy, dz = x[..., 15] * 8200., x[..., 16] * 10400., x[..., 17] * 2050.
        gap = torch.hypot(dx, dy)
        ground, flip = x[..., 11] > .5, x[..., 12] > .5
        pressed = x[..., -12] > .5
        live = (x[..., 13] < .5) & (x[..., BASE_WIDTH + 19 + 17] < .5)
        near = live & (gap < 1100.) & (dz.abs() < 700.)
        eta = x[..., 21] * 3.
        high = (x[..., 24] - x[..., 2]) * 2050. > 140.
        closing = (x[..., 3] * dx + x[..., 4] * dy) * 2300.
        contest = ((x[..., 25].abs() * 4. < .25) & (closing > 500. * gap)
                   & (x[..., 58] > .5) & (x[..., 69] < .5))
        launch = (near & ground & ~pressed & (x[..., 14] < .5)
                  & (eta <= .7) & (high | contest))
        # Give the initial press a chance to turn into a held jump through
        # the rising part of takeoff. Release and a second press remain draws.
        # Four physics ticks after jumping, the suspension can still
        # register wheel contact despite a full upward impulse.
        rising = ~ground | (x[..., 5]*2300. > 100.)
        hold = (near & rising & pressed & (x[..., 5] > 0.)
                & (x[..., 2] * 2050. < 165.) & (dz > -100.))
        dodge = (near & ~ground & ~pressed & flip & (gap < 530.)
                 & (dz.abs() < 270.) & ((closing > 0.) | (gap < 250.)))
        return torch.where(hold, 5., torch.where(launch, 1.2, torch.where(dodge, 1.1, 0.)))

    def _distribution(self, output, trial=None, *, jump=None, quiet=None):
        """Use the same behavior law for sampling, PPO ratios, entropy and step KL.

        Reduce analog noise around the original mean. Sharpen each button's
        preference while retaining some of its original probability so even
        rare jump and release actions stay available. The deterministic
        threshold stays at zero. Optional league jump temperatures soften
        only that button, leaving the deployed decision threshold unchanged.
        """
        axes, buttons = self.driver._distribution(output)
        logits = buttons.logits
        probability = torch.lerp(
            torch.sigmoid(logits / self._scale), buttons.probs, 0.5 * self._scale
        )
        mixed = torch.where(self._scale == 1.0, logits, torch.logit(probability))
        if jump is not None:
            press = torch.where(jump > 0., logits[..., 0] / jump.clamp_min(1.), mixed[..., 0])
            mixed = torch.cat((press[..., None], mixed[..., 1:]), -1)
        spread = axes.scale * self._scale
        if quiet is not None:
            # On selected champion fields reduce variation around the SAME
            # exported controls. Both button outcomes remain possible.
            # The mask is fixed by field, never by an action or its outcome.
            mask = quiet[..., None]
            spread = torch.where(mask, spread*.55, spread)
            mixed = torch.where(mask, (1.6*mixed).clamp(-14., 14.), mixed)
        if trial is not None:
            # Only at the beginning of a sustained driving trial. The
            # identical conditional density is used for sampling and PPO.
            extra = trial * (0.12 + self._scale)
            width = torch.stack((0.65 * extra, extra), -1)
            drive = torch.hypot(spread[..., :2], width)
            spread = torch.cat((drive, spread[..., 2:]), -1)
        return (
            torch.distributions.Normal(axes.loc, spread, validate_args=False),
            torch.distributions.Bernoulli(logits=mixed, validate_args=False),
        )

    def anchor(self, parent):
        """Limit cumulative policy drift across a long self-play run."""
        self.parent = deepcopy(self.model).requires_grad_(False)
        self.parent.load_state_dict(parent)
        for group in self.optimizer.param_groups:
            group["lr"] = min(group["lr"], 3e-5)

    @torch.no_grad()
    def rehearse(self, memory):
        """Prepare immutable commands on the learner device when memory changes.

        Preserve all rows, including releases between consecutive jumps. The
        direct-driver lesson weights match match_freedom._lesson_batch with
        equal per-row quality. Executed input history determines button edges.
        """
        self._lessons = None
        if memory is None:
            return 0
        x, y = memory.get("states"), memory.get("actions")
        if (
            not torch.is_tensor(x)
            or not torch.is_tensor(y)
            or x.ndim not in (2, 3)
            or x.shape[-1] != INPUTS
            or x.numel() > LIMIT * LENGTH * INPUTS
            or y.shape != (*x.shape[:-1], 8)
            or not x.is_floating_point()
            or not y.is_floating_point()
        ):
            raise ValueError("Invalid retained driver lessons")
        if not x.numel():
            return 0
        device = self.driver.bias.device
        x = x.detach().to(device, dtype=torch.float32, copy=True).reshape(-1, INPUTS)
        y = y.detach().to(device, dtype=torch.float32, copy=True).reshape(-1, 8)
        valid = (
            torch.isfinite(x).all()
            & (x[:, -8:] == 0.0).all()
            & (y[:, :5].abs() <= 1.0).all()
            & ((y[:, 5:] == 0.0) | (y[:, 5:] == 1.0)).all()
        )
        if not valid.item():
            raise ValueError("Invalid retained control observation or command")
        fuel, ground = x[:, 10] > 0.0, x[:, 11] > 0.5
        was, down = x[:, -12:-9] > 0.5, y[:, 5:].bool()
        air = ~ground | down[:, 0]
        jump = ground | (x[:, -9] > 0.5) | was[:, 0]
        axes = torch.stack((~(fuel & down[:, 1]), ground, air, air, air), -1).float()
        buttons = torch.stack((jump, fuel, ground), -1).float() / len(x)
        timed = buttons * torch.where(down == was, 1.0, torch.where(down, 3.0, 4.0))
        scale = torch.cat(
            (
                axes / axes.sum(-1, keepdim=True) / len(x),
                0.30 * timed * (buttons.sum(0) / timed.sum(0).clamp_min(1e-12)),
            ),
            -1,
        )
        self._lessons = x, y, scale
        return len(x)

    @torch.no_grad()
    def retention_metrics(self):
        """Training-set diagnostics. Quiet means no press was requested or held."""
        if self._lessons is None:
            return dict(retentionSamples=0, retentionLoss=0.0)
        x, y, scale = self._lessons
        output = self.model(x)
        mean, _, shift = _parameters(output, torch.tanh)
        was, wanted = x[:, -12:-9] > 0.5, y[:, 5:] > 0.5
        matched = ((shift + self.driver.bias >= 0.0) == wanted) & (scale[:, 5:] > 0.0)
        steer = scale[:, 1] > 0.0
        error = (mean[:, 1].clamp(-1.0, 1.0) - y[:, 1]).abs()
        stats = dict(
            retentionLoss=_imitation(output, self.driver.bias, y, scale),
            retentionSteerMAE=(error * steer).sum() / steer.sum().clamp_min(1),
        )
        for name, suffix, mask in (
            ("Press", "Presses", ~was & wanted),
            ("Release", "Releases", was & ~wanted),
            ("Quiet", "Quiet", ~was & ~wanted),
        ):
            valid = mask & (scale[:, 5:] > 0.0)
            for prefix, selected in (("retention", slice(None)), ("retentionJump", 0)):
                stats[prefix + suffix] = valid[:, selected].sum()
                stats[prefix + name + "Matches"] = (valid & matched)[:, selected].sum()
        values = torch.stack(tuple(stats.values())).tolist()
        return dict(retentionSamples=len(x), **dict(zip(stats, values, strict=True)))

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
                actor = cls(generation, device, state)
                actor.movement = state.get("movement")
                actor.foundation = data["independent"].get("foundation")
                return actor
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
    def sample(self, x, *, generator=None, trial=None, quiet=None):
        output = self.driver.model(x)
        dist = self._distribution(output, trial, jump=self._jump_temperature(x), quiet=quiet)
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
        policy_mask=None,
        movements=None,
        first_play_only=False,
        learner_mask=None,
        opponent=None,
        midpoint=None,
        trial=None,
        quiet=None,
        symmetry_weight=0.0,
        steering=None,
        epochs=4
    ):
        """Train on one on-policy [time, ..., feature] window, in memory only.

        next_x is the following observation per car. The done flag is only for
        true terminals. A false policy_mask entry means a frozen movement
        drove the car. Include that reward in the return and value loss, but
        never attribute the action or its entropy to the trainable driver.
        For fixed-length exercises remove everything after the first
        terminal per seat, including the associated critic samples.
        Optional opponent IDs follow league_schedule.RIVALS per decision.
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
        if policy_mask is not None and (
            policy_mask.dtype != torch.bool
            or policy_mask.shape != value.shape
            or policy_mask.device != value.device
        ):
            raise ValueError("Expected a boolean policy mask matching the value tensor")
        if opponent is not None:
            from league_schedule import RIVALS

            if (
                opponent.shape != value.shape
                or opponent.device != value.device
                or opponent.dtype
                not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
                or ((opponent < 0) | (opponent >= len(RIVALS))).any().item()
            ):
                raise ValueError(
                    "Expected integer opponent IDs matching the value tensor"
                )
        if movements is not None:
            from gpu_moves import Choices

            if (
                policy_mask is None
                or movements.shape != (*value.shape, Choices.width)
                or movements.device != value.device
            ):
                raise ValueError("Expected matching movement samples and control mask")
            movements = movements.reshape(n, Choices.width)
        if quiet is not None:
            if quiet.shape != value.shape or quiet.dtype != torch.bool or quiet.device != value.device:
                raise ValueError("Invalid reduced exploration mask")
            quiet = quiet.flatten()
        if trial is not None:
            if (
                trial.shape != value.shape
                or trial.device != value.device
                or trial.dtype != torch.bool
            ):
                raise ValueError("Invalid driving trial mask")
            trial = trial.flatten()
        if midpoint is not None:
            mx, ma, ml, enabled = midpoint
            if (
                mx.shape != x.shape
                or ma.shape != action.shape
                or ml.shape != log_prob.shape
                or enabled.shape != value.shape
                or enabled.dtype != torch.bool
                or any(t.device != value.device for t in midpoint)
            ):
                raise ValueError("Invalid midpoint dimensions")
            mx, ma, ml, enabled = (
                mx.reshape(n, INPUTS),
                ma.reshape(n, 8),
                ml.flatten(),
                enabled.flatten(),
            )
        model, optim = self.driver.model, self.driver.optimizer
        with torch.no_grad():
            last = self.values(next_x)
            adv = advantages(
                rewards, value, done, last, timeout=timeout, timeout_value=timeout_value
            )
            targets = (adv + value).reshape(n)
            raw = (
                torch.ones_like(value, dtype=torch.bool)
                if policy_mask is None
                else policy_mask
            )
            if learner_mask is not None or first_play_only:
                # Keep the goal itself. GAE has already cut its trace. Gather
                # once after replay, never synchronize the per-tick graph.
                live = torch.ones_like(done)
                if first_play_only:
                    live[1:] = done[:-1].cumsum(0) == 0
                if learner_mask is not None:
                    # A flexible seat changes owner only at a true terminal.
                    # Exclude rival rows even from the critic and normalizer.
                    if (
                        learner_mask.shape != done.shape
                        or learner_mask.dtype != torch.bool
                        or learner_mask.device != done.device
                        or ((learner_mask[1:] != learner_mask[:-1]) & ~done[:-1])
                        .any()
                        .item()
                    ):
                        raise ValueError("Invalid learner mask or mid-game seat change")
                    live.logical_and_(learner_mask)
                indices = live.flatten().nonzero().flatten()
                if not indices.numel():
                    raise ValueError("No learner seats in update")

                def select(v):
                    return v.flatten().index_select(0, indices)

                x = x.reshape(n, INPUTS).index_select(0, indices)
                action = action.reshape(n, 8).index_select(0, indices)
                log_prob, value = select(log_prob), select(value)
                targets, adv, raw = select(targets), select(adv), select(raw)
                if opponent is not None:
                    opponent = select(opponent)
                if trial is not None:
                    trial = trial.index_select(0, indices)
                if quiet is not None:
                    quiet = quiet.index_select(0, indices)
                if movements is not None:
                    movements = movements.index_select(0, indices)
                if midpoint is not None:
                    mx, ma, ml, enabled = (
                        t.index_select(0, indices) for t in (mx, ma, ml, enabled)
                    )
                n = len(indices)
            count = n if policy_mask is None else int(raw.sum().item())
            choices = None
            if movements is not None:
                choices = Choices(
                    self.driver.strategy,
                    x.reshape(n, INPUTS),
                    raw.reshape(n),
                    movements,
                )
                if not choices.offered:
                    choices = None
            if not count and choices is None:
                return dict(
                    decisions=n,
                    rawDecisions=0,
                    epochs=0,
                    exploration=self.exploration,
                    policyLoss=0.0,
                    valueLoss=0.0,
                    entropy=0.0,
                    kl=0.0,
                    parentKL=0.0,
                    clipPct=0.0,
                    expectedButtonMismatchPct=0.0,
                    deterministicJumpPct=0.0,
                    sampledJumpPct=0.0,
                    **self.retention_metrics(),
                )
            shares = None
            if opponent is not None:
                # A trainable movement gate gets policy credit even when the
                # driver did not act. Frozen controls have no such decision.
                eligible = None if count == n or choices is not None else raw
                adv, shares = _opponent_advantages(adv, opponent, eligible,
                                                   balance_champion=self.balance_champion)
            elif count == n or choices is not None:
                adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(0.03)
            else:
                centered = (adv - (adv * raw).sum() / count) * raw
                adv = centered / (centered.square().sum() / count).sqrt().clamp_min(
                    0.03
                )
            adv = adv.reshape(n)
            raw = raw.reshape(n)
            # Losses are averaged by minibatch, then accumulated by row count.
            # Undo dilution by frozen rows for every term except the critic.
            weight = raw.to(adv.dtype) * (n / max(1, count))
            policy_weight = torch.ones_like(weight) if choices is not None else weight
            x, action, log_prob = (
                x.reshape(n, INPUTS),
                action.reshape(n, 8),
                log_prob.reshape(n),
            )
            # Keep hidden activations bounded even with many parallel fields.
            batches = x.split(self.chunk)
            old = torch.cat([model(batch) for batch in batches])
            jump = self._jump_temperature(x)
            previous = self._distribution(old, trial, jump=jump, quiet=quiet)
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
                & (
                    torch.isclose(_log_prob(previous, action), log_prob, atol=0.005)
                    | ~raw
                ).all()
            )
            # Conditional on the first command, the second action is part
            # of the same policy decision. Use one return, one joint ratio
            # and one KL budget. Timed moves and rival seats have no second
            # likelihood. Never give them gradient or entropy credit.
            if midpoint is not None:
                mid_jump = self._jump_temperature(mx)

                def mid_distribution():
                    return self._distribution(
                        torch.cat([model(t) for t in mx.split(self.chunk)]), jump=mid_jump, quiet=quiet
                    )

                prior_mid = mid_distribution()
                valid = (
                    valid
                    & ~(enabled & ~raw).any()
                    & torch.isfinite(torch.linalg.vector_norm(mx))
                    & (mx[:, -8:] == 0.0).all()
                    & torch.isfinite(ma).all()
                    & torch.isfinite(ml).all()
                    & ((ma[:, 5:] == 0.0) | (ma[:, 5:] == 1.0)).all()
                    & (
                        torch.isclose(_log_prob(prior_mid, ma), ml, atol=0.005)
                        | ~enabled
                    ).all()
                )
            if not valid.item():
                raise ValueError("Stale or invalid direct control rollout")
            opening = ((x[:, 13] == 1.0) & (x[:, 26] == 0.0)).float()
            if choices is not None:
                log_prob = choices.likelihood(
                    slice(None), choices.dist(slice(None), old=True), log_prob
                )
            else:
                opening *= raw
            if midpoint is not None:
                log_prob = log_prob + ml * enabled
            anchored = self.parent is not None and self.anchor_weight > 0.0
            if anchored:

                def reference_policy(batch):
                    if self.legacy_parent:
                        batch = batch.clone()
                        batch[:, 113:197] = 0.0
                    return self.parent(batch)

                reference = torch.cat([reference_policy(batch) for batch in batches])
            if self._lessons is not None:
                states, labels, scale = self._lessons
                lesson_jump = self._jump_temperature(states)
                lesson_prior = self._distribution(model(states), jump=lesson_jump)

        def objectives(output, rows):
            dist = self._distribution(
                output, trial[rows] if trial is not None else None,
                jump=jump[rows] if jump is not None else None,
                quiet=quiet[rows] if quiet is not None else None,
            )
            ll = _log_prob(dist, action[rows])
            entropies = sum(d.entropy().sum(-1) for d in dist)
            if choices is not None:
                branch = choices.dist(rows)
                ll = choices.likelihood(rows, branch, ll)
                entropies = choices.entropy(rows, branch, entropies)
            if midpoint is not None:
                second = self._distribution(
                    model(mx[rows]), jump=mid_jump[rows] if mid_jump is not None else None,
                    quiet=quiet[rows] if quiet is not None else None,
                )
                ll = ll + enabled[rows] * _log_prob(second, ma[rows])
                entropies = entropies + enabled[rows] * sum(
                    d.entropy().sum(-1) for d in second
                )
            ratio = (ll - log_prob[rows]).clamp(-16.0, 16.0).exp()
            policy = -(
                policy_weight[rows]
                * torch.minimum(ratio * adv[rows], ratio.clamp(0.82, 1.18) * adv[rows])
            ).mean()
            critic = F.smooth_l1_loss(output[:, -1], targets[rows])
            entropy = (policy_weight[rows] * entropies).mean()
            drift = output.new_zeros(())
            if anchored:
                # Anchor the underlying deployed policy. Annealing must not
                # silently increase the strength of the parent penalty.
                frozen = self.driver._distribution(reference[rows])
                current = self.driver._distribution(output)
                if steering is not None:
                    from league_steering import anchor_cost

                    cost = anchor_cost(x[rows], frozen, current)
                else:
                    cost = sum(
                        torch.distributions.kl_divergence(a, b).sum(-1)
                        for a, b in zip(frozen, current)
                    )
                drift = (weight[rows] * cost).mean()
            return policy, critic, entropy, ratio, drift

        params = tuple(model.parameters())
        optimizers = [optim]
        if choices is not None:
            params += tuple(choices.model.parameters())
            optimizers.append(choices.optimizer)
        accepted = 0
        output, kl = old, old.new_zeros(())
        move_kl = old.new_zeros(())
        symmetry = old.new_zeros(())
        for _ in range(epochs):
            check_progress = self.adaptive_passes and 2 <= accepted + 1 < epochs
            if check_progress:
                prior_loss = old.new_zeros(())
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            for i, batch in enumerate(batches):
                start = i * self.chunk
                policy, critic, entropy, _, drift = objectives(
                    model(batch), slice(start, start + len(batch))
                )
                if check_progress:
                    prior_loss.add_(policy.detach(), alpha=len(batch)/n)
                (
                    (
                        policy
                        + 0.5 * critic
                        - 0.001 * entropy
                        + self.anchor_weight * drift
                    )
                    * (len(batch) / n)
                ).backward()
            if steering is not None:
                steering.practice(model).backward()
            if symmetry_weight:
                # Only learner-controlled decisions, never a frozen rival,
                # launch or saved sequence. A mirror is an auxiliary target,
                # never a fabricated on-policy action or return.
                from league_symmetry import symmetry_loss

                index = torch.randint(n, (min(n, 2048),), device=x.device)
                index = index[raw[index] & (x[index, 13] == 0)]
                if index.numel():
                    examples = x[index]
                    if midpoint is not None:
                        half = enabled[index] & (
                            torch.rand(len(index), device=x.device) < 0.5
                        )
                        examples = torch.where(half[:, None], mx[index], examples)
                    symmetry = symmetry_loss(model, examples)
                    (symmetry_weight * symmetry).backward()
            if self._lessons is not None:
                # One auxiliary gradient per epoch, independent of chunk count.
                # Never treat a demonstration as an on-policy action or reward.
                imitation = _imitation(model(states), self.driver.bias, labels, scale)
                (
                    0.025
                    * self.rehearsal_strength
                    * min(1.0, len(states) / 8.0)
                    * imitation
                ).backward()
            torch.nn.utils.clip_grad_norm_(params, 0.75, error_if_nonfinite=True)
            # Same joint-distribution budget as the raw learner, including a
            # separate kickoff check so open play cannot hide run-up damage.
            with torch.no_grad():
                before = [p.clone() for p in params]
                moments = [deepcopy(opt.state_dict()) for opt in optimizers]
                for opt in optimizers:
                    opt.step()
                if steering is not None:
                    steering.warm(self)
                for attempt in range(9):
                    proposed = torch.cat([model(batch) for batch in batches])
                    current = self._distribution(proposed, trial, jump=jump, quiet=quiet)
                    shift = sum(
                        torch.distributions.kl_divergence(a, b).sum(-1)
                        for a, b in zip(previous, current)
                    )
                    if choices is not None:
                        shift = choices.divergence(shift)
                        proposal_kl = (
                            shift * choices.available
                        ).sum() / choices.offered
                    if midpoint is not None:
                        shift = shift + enabled * sum(
                            torch.distributions.kl_divergence(a, b).sum(-1)
                            for a, b in zip(prior_mid, mid_distribution())
                        )
                    change = torch.maximum(
                        (shift * policy_weight).mean(),
                        (shift * opening).sum() / opening.sum().clamp_min(1),
                    )
                    if quiet is not None:
                        # Keep the cumulative change on lower-noise rows
                        # bounded even if the rest of the batch is stable.
                        subset = quiet & raw
                        change = torch.maximum(change, (shift*subset).sum()/subset.sum().clamp_min(1))
                    if choices is not None:
                        change = torch.maximum(change, proposal_kl)
                    if self._lessons is not None:
                        # Safety on scarce verified states cannot be diluted
                        # by a much larger batch of unrelated self-play rows.
                        after = self._distribution(model(states), jump=lesson_jump)
                        lesson_kl = sum(
                            torch.distributions.kl_divergence(a, b).sum(-1)
                            for a, b in zip(lesson_prior, after)
                        ).mean()
                        change = torch.maximum(change, lesson_kl)
                    if change.item() <= MAX_KL:
                        output, kl = proposed, change
                        if choices is not None:
                            move_kl = proposal_kl
                        accepted += 1
                        break
                    for p, prior in zip(params, before):
                        p.lerp_(prior, 0.5)
                else:
                    for p, prior in zip(params, before):
                        p.copy_(prior)
                    for opt, state in zip(optimizers, moments, strict=True):
                        opt.load_state_dict(state)
                    # Keep any earlier accepted epochs and their exact metrics.
                    break
                if attempt:
                    break
                if check_progress:
                    # Use the same clipped surrogate before and after this
                    # pass. Stop early as the cumulative shift grows, even
                    # when another step would fit inside the hard limit.
                    if kl.item() * ((accepted+1)/accepted)**2 >= .4*MAX_KL:
                        break
                    after_loss = objectives(output, slice(None))[0]
                    if (prior_loss-after_loss).item() <= 1.e-5:
                        break
        with torch.no_grad():
            policy, critic, entropy, ratio, drift = objectives(output, slice(None))
            if accepted:
                self.driver.steps += 1
            probs = previous[1].probs
            mismatch = 1.0 - torch.maximum(probs, 1.0 - probs).prod(-1)
            diagnostics = {}
            if shares is not None:
                diagnostics = dict(
                    zip(
                        (
                            "nextoPolicyRowsPct",
                            "nextoAdvantageBeforePct",
                            "nextoAdvantageAfterPct",
                        ),
                        shares.tolist(),
                        strict=True,
                    )
                )
            return dict(
                decisions=n,
                rawDecisions=count,
                driveTrials=int((trial & raw).sum().item()) if trial is not None else 0,
                symmetryLoss=symmetry.item(),
                fineDecisions=int(enabled.sum().item()) if midpoint is not None else 0,
                epochs=accepted,
                exploration=self.exploration,
                expectedButtonMismatchPct=100.0 * (mismatch * weight).mean().item(),
                deterministicJumpPct=100.0
                * ((probs[:, 0] >= 0.5) * weight).mean().item(),
                sampledJumpPct=100.0 * (buttons[:, 0] * weight).mean().item(),
                policyLoss=policy.item(),
                valueLoss=critic.item(),
                entropy=entropy.item(),
                kl=kl.item(),
                parentKL=drift.item(),
                clipPct=100.0
                * (policy_weight * ((ratio - 1.0).abs() > 0.18)).mean().item(),
                moveOffered=choices.offered if choices is not None else 0,
                moveChosen=n - count if choices is not None else 0,
                launchChosen=choices.launches if choices is not None else 0,
                moveUpdates=int(accepted > 0 and choices is not None),
                moveKl=move_kl.item(),
                **diagnostics,
                **self.retention_metrics(),
            )
