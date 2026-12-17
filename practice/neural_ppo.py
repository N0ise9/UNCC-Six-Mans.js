"""On-policy RocketSim rollouts, clipped actor/critic updates and replay supervision."""
from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from neural_features import commands
from neural_model import imitation_loss, log_probs
from neural_play import GAMMA


def advantages(rewards, values, terminals, bootstrap, gamma=GAMMA, decay=.96):
    """Carry credit across rollout boundaries via the critic, never across resets."""
    trace = np.zeros_like(bootstrap)
    result = np.empty_like(rewards)
    for t in reversed(range(len(rewards))):
        live = gamma * (1 - terminals[t])
        trace = rewards[t] - values[t] + live * (bootstrap + decay * trace)
        result[t] = trace
        bootstrap = values[t]
    return result


@dataclass
class Rollout:
    states: np.ndarray
    actions: np.ndarray
    old_logp: np.ndarray
    returns: np.ndarray
    advantage: np.ndarray
    teacher: np.ndarray


@torch.inference_mode()
def collect(agent, arenas, horizon, reset, check):
    """One immutable policy for the entire rollout, including all parallel fields."""
    history = []
    for tick in range(horizon):
        if tick % 8 == 0:
            check()
        states = np.stack([arena.observation() for arena in arenas])
        logits, values, _ = agent(torch.from_numpy(states))
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample()
        old_logp = dist.log_prob(actions).sum(-1)
        outcomes = [arena.act(commands(a)) for arena, a in zip(arenas, actions.tolist(), strict=True)]
        for arena, (_, done, _) in zip(arenas, outcomes, strict=True):
            if done:
                reset(arena)
        rewards, done, teacher = zip(*outcomes)
        history.append((states, actions.numpy(), old_logp.numpy(), values.numpy(), rewards, done, teacher))
    last = torch.from_numpy(np.stack([arena.observation() for arena in arenas]))
    _, bootstrap, _ = agent(last)
    states, actions, logp, values, rewards, done, teacher = map(np.concatenate, zip(*history))
    shape = (horizon, len(arenas))
    adv = advantages(rewards.astype(np.float32).reshape(shape), values.reshape(shape),
                     done.astype(np.float32).reshape(shape), bootstrap.numpy()).flatten()
    return Rollout(states, actions, logp, adv + values, adv, teacher)


def combine(batches, horizon):
    """Rejoin independent fields in time-major order. Normalize only once."""
    def join(name):
        rows = [getattr(batch, name) for batch in batches]
        if len(rows) == 1:
            return rows[0]
        grid = [row.reshape(horizon, -1, *row.shape[1:]) for row in rows]
        return np.concatenate(grid, axis=1).reshape(-1, *rows[0].shape[1:])

    result = Rollout(*(join(field.name) for field in fields(Rollout)))
    adv = result.advantage
    result.advantage = (adv - adv.mean()) / (adv.std() + 1e-6)
    return result


def optimize(agent, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training loss")
    loss.backward()
    nn.utils.clip_grad_norm_(agent.parameters(), .5, error_if_nonfinite=True)
    optimizer.step()


def replay_loss(logits, targets, forecast, future):
    # Forecasting uses only past/current observations at inference. The
    # next quarter second is a training target, never a policy input.
    return imitation_loss(logits, targets) + .4 * F.smooth_l1_loss(forecast, future)


def warm_start(agent, optimizer, data, rng, device, check, batches=48):
    count = 0
    for _ in range(batches):
        check()
        samples = data.sample(256, rng)
        if samples is None:
            break
        x, targets, future = (torch.as_tensor(a, device=device) for a in samples)
        logits, _, forecast = agent(x)
        loss = replay_loss(logits, targets, forecast, future)
        optimize(agent, optimizer, loss)
        count += len(x)
    return count


def learn(agent, optimizer, rollout, data, rng, generation, device, check, minibatch=256, epochs=4):
    x, action, old, returns, adv, teacher = (torch.as_tensor(a, device=device) for a in
                                            (rollout.states, rollout.actions, rollout.old_logp,
                                             rollout.returns, rollout.advantage, rollout.teacher))
    steps = imitated = 0
    # Upload replay rows in one batch. LayerNorm acts per example, so
    # simulated and recorded observations can share one forward pass.
    samples = data.sample(128 * epochs * ((len(x) + minibatch - 1) // minibatch), rng)
    if samples is not None:
        replay, targets, future = (torch.as_tensor(a, device=device) for a in samples)
    # Gradually let the policy depart from both human inputs and its scripted teacher.
    teacher_weight = .22 / (1 + generation / 150)
    replay_weight = .18 / (1 + generation / 500)
    for _ in range(epochs):
        for ids in torch.randperm(len(x), device=device).split(minibatch):
            check()
            inputs = x[ids]
            if samples is not None:
                rows = slice(imitated, imitated + 128)
                inputs = torch.cat((inputs, replay[rows]))
            policy, values, forecasts = agent(inputs)
            logits, value = policy[:len(ids)], values[:len(ids)]
            logp, entropy = log_probs(logits, action[ids])
            change = logp - old[ids]
            ratio = change.exp()
            # Stop the update if this rollout has become too stale.
            if steps and ((ratio - 1) - change).mean().item() > .045:
                return steps, imitated
            objective = torch.minimum(ratio * adv[ids], ratio.clamp(.8, 1.2) * adv[ids]).mean()
            actor = -objective - .003 * entropy.mean()
            critic = .5 * F.mse_loss(value, returns[ids])
            loss = actor + critic + teacher_weight * imitation_loss(logits, teacher[ids])
            if samples is not None:
                expert = replay_loss(policy[len(ids):], targets[rows], forecasts[len(ids):], future[rows])
                loss = loss + replay_weight * expert
                imitated += len(targets[rows])
            optimize(agent, optimizer, loss)
            steps += 1
    return steps, imitated


@torch.inference_mode()
def agreement(agent, data, rng, device):
    sample = data.sample(1024, rng, held=True)
    if sample is None:
        return None
    x, y = (torch.as_tensor(a, device=device) for a in sample[:2])
    pred = agent(x)[0].argmax(-1)
    mask = y >= 0
    return (pred[mask] == y[mask]).float().mean().item() if mask.any() else None
