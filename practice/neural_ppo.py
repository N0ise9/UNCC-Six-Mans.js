"""On-policy RocketSim rollouts, clipped actor/critic updates and replay supervision."""
from dataclasses import dataclass, fields
from math import isfinite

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
    seats = sum(arena.learner_count for arena in arenas)

    def observe_all():
        return np.stack([row for arena in arenas for row in arena.observations()])

    for tick in range(horizon):
        if tick % 8 == 0:
            check()
        states = observe_all()
        logits, values, _ = agent(torch.from_numpy(states))
        # One batched forward pass per worker. The same immutable actor
        # controls every learner, but each seat samples independently.
        log = F.log_softmax(logits, dim=-1)
        actions = (log - torch.empty_like(log).exponential_().log_()).argmax(-1)
        old_logp = log.gather(-1, actions.unsqueeze(-1)).squeeze(-1).sum(-1)
        controls = [commands(a) for a in actions.tolist()]
        rewards, done, teachers = [], [], []
        for arena in arenas:
            offset, count = len(rewards), arena.learner_count
            credit, terminal, targets = arena.act_team(controls[offset:offset + count])
            if len(credit) != count or len(targets) != count:
                raise ValueError("Lost a learner in a team rollout")
            rewards.extend(credit)
            done.extend([terminal] * count)
            teachers.extend(targets)
            if terminal:
                reset(arena)
        history.append((states, actions.numpy(), old_logp.numpy(), values.numpy(), rewards, done, teachers))
    last = torch.from_numpy(observe_all())
    _, bootstrap, _ = agent(last)
    states, actions, logp, values, rewards, done, teacher = map(np.concatenate, zip(*history))
    shape = (horizon, seats)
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
    # The policy sees predicted movement probabilities, never future labels.
    # Preserve the original quarter-second velocity supervision separately.
    motion = F.smooth_l1_loss(forecast[:, :9], future[:, :9])
    intent = imitation_loss(forecast[:, 9:].reshape(-1, 5, 3), future[:, 9:].long())
    return imitation_loss(logits, targets) + .4 * motion + .55 * intent


@torch.inference_mode()
def intent_accuracy(agent, data, device):
    """Score every labelled other-car slot once per held-out observation."""
    sample = data.intent_check()
    if sample is None:
        return None
    x, future = sample
    actual = future[:, 9:]
    forecasts = agent(torch.as_tensor(x, device=device))[2]
    predicted = forecasts[:, 9:].reshape(-1, 5, 3).argmax(-1).cpu().numpy()
    # Compare with assuming each car just keeps driving at its current
    # velocity for 0.5 s. Positions and velocities use the observer's team axes.
    cars = x[:, 38:133].reshape(-1, 5, 19)
    delta = cars[:, :, 3:6] * (2300 * .5)
    toward = x[:, None, 9:12] - cars[:, :, :3]
    projected = (delta * toward).sum(-1) / np.maximum(1 / 5200, np.linalg.norm(toward, axis=-1))
    threshold = np.maximum(150., .4 * np.linalg.norm(delta, axis=-1))
    baseline = np.where(projected >= threshold, 0, np.where(projected <= -threshold, 2, 1))
    results = {}
    for name, slots in (("teammates", slice(0, 2)), ("opponents", slice(2, 5))):
        known = actual[:, slots] >= 0
        results[name] = dict(samples=int(known.sum()),
                             correct=int(((predicted[:, slots] == actual[:, slots]) & known).sum()),
                             baseline=int(((baseline[:, slots] == actual[:, slots]) & known).sum()))
    return results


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


def calibrate(agent, optimizer, examples, device, check, batches=180):
    for step in range(batches):
        check()
        sample = examples.sample(256)
        if sample is None:
            return step
        x, y = (torch.as_tensor(a, device=device) for a in sample)
        optimize(agent, optimizer, imitation_loss(agent(x)[0], y))
    return batches


def objective(agent, inputs, action, old, returns, adv, teacher, targets, future, weights, verified=None):
    policy, values, forecasts = agent(inputs)
    count = len(action)
    logits = policy[:count]
    logp, entropy = log_probs(logits, action)
    change = logp - old
    ratio = change.exp()
    drift = ((ratio - 1) - change).mean()
    surrogate = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
    actor = -surrogate - .0008 * entropy.mean()
    critic = .5 * F.mse_loss(values[:count], returns)
    loss = actor + critic + weights[0] * imitation_loss(logits, teacher[:count])
    # Successful trajectories are off-policy. Give them no advantage,
    # return, value target or vote in the policy drift estimate.
    if len(teacher) > count:
        loss = loss + .32 * imitation_loss(policy[count:len(teacher)], teacher[count:])
    if targets is not None:
        block = slice(len(teacher), len(teacher) + len(targets))
        expert = replay_loss(policy[block], targets, forecasts[block], future)
        loss = loss + weights[1] * expert
    if verified is not None:
        # A bounded auxiliary loss only. Never replace on-policy actions,
        # old probabilities, returns or advantages.
        weight = .04 * min(1., len(verified) / 12)
        loss = loss + weight * imitation_loss(policy[-len(verified):], verified)
    return loss, drift


class CudaGradients:
    """Capture repeated fixed-size gradient work. Keep optimizer decisions outside."""
    def __init__(self, agent):
        self.agent = agent
        self.graph = None
        self.disabled = False

    def _backward(self):
        self.agent.zero_grad(set_to_none=True)
        loss, drift = objective(self.agent, *self.inputs)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.agent.parameters(), .5)
        return torch.stack((loss.detach(), drift.detach(), norm))

    def capture(self, inputs):
        self.inputs = tuple(t.clone() for t in inputs)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._backward()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.diagnostics = self._backward()
        self.grads = [p.grad for p in self.agent.parameters()]
        self.graph = graph

    def run(self, inputs):
        if self.graph is not None and any(a.shape != b.shape for a, b in zip(self.inputs, inputs, strict=True)):
            self.graph = None
        if self.graph is None:
            try:
                self.capture(inputs)
            except RuntimeError as error:
                self.disabled = True
                self.agent.zero_grad(set_to_none=True)
                print(f"CUDA gradient capture unavailable ({type(error).__name__}). Using regular updates.", flush=True)
                return None
        else:
            for dst, src in zip(self.inputs, inputs, strict=True):
                dst.copy_(src)
            # Variable-sized supervision may have used eager backward since
            # the previous replay. Restore the captured output buffers.
            for param, grad in zip(self.agent.parameters(), self.grads, strict=True):
                param.grad = grad
        self.graph.replay()
        loss, drift, norm = self.diagnostics.tolist()
        if not all(map(isfinite, (loss, drift, norm))):
            raise ValueError("Nonfinite CUDA gradient update")
        return drift


def learn(agent, optimizer, rollout, data, rng, generation, device, check, minibatch=256, epochs=4,
          practice=None, gradients=None, examples=None):
    x, action, old, returns, adv, teacher = (torch.as_tensor(a, device=device) for a in
                                            (rollout.states, rollout.actions, rollout.old_logp,
                                             rollout.returns, rollout.advantage, rollout.teacher))
    steps = imitated = 0
    # Upload replay rows in one batch. LayerNorm acts per example, so
    # simulated and recorded observations can share one forward pass.
    batches = epochs * ((len(x) + minibatch - 1) // minibatch)
    demos = examples.sample(64 * batches) if examples is not None else None
    if demos is not None:
        paths, controls = (torch.as_tensor(a, device=device) for a in demos)
    samples = data.sample(128 * batches, rng)
    if samples is not None:
        replay, targets, future = (torch.as_tensor(a, device=device) for a in samples)
    if practice is not None:
        approaches, verified = (torch.as_tensor(a, device=device) for a in practice)
    # Keep rare human mechanics and reliable steering in the mix even
    # after thousands of generations of noisy exploration.
    teacher_weight = max(.16, .22 / (1 + generation / 150))
    replay_weight = max(.08, .18 / (1 + generation / 500))
    weights = torch.tensor((teacher_weight, replay_weight), device=device)
    for _ in range(epochs):
        for index, ids in enumerate(torch.randperm(len(x), device=device).split(minibatch)):
            check()
            inputs, teachers = x[ids], teacher[ids]
            if demos is not None:
                rows = slice(64 * steps, 64 * (steps + 1))
                inputs = torch.cat((inputs, paths[rows]))
                teachers = torch.cat((teachers, controls[rows]))
            labels = prediction = None
            if samples is not None:
                rows = slice(imitated, imitated + 128)
                inputs = torch.cat((inputs, replay[rows]))
                labels, prediction = targets[rows], future[rows]
            teach = practice is not None and index == 0
            if teach:
                inputs = torch.cat((inputs, approaches))
            batch = (inputs, action[ids], old[ids], returns[ids], adv[ids], teachers, labels, prediction, weights)
            drift = None
            if (gradients is not None and not gradients.disabled and not teach
                    and len(ids) == 256 and labels is not None and len(labels) == 128):
                drift = gradients.run(batch)
            captured = drift is not None
            if not captured:
                loss, drift = objective(agent, *batch, verified if teach else None)
            # Stop the update if this rollout has become too stale.
            if steps and drift > .045:
                return steps, imitated
            if captured:
                optimizer.step()
            else:
                optimize(agent, optimizer, loss)
                # Do not retain default-stream autograd nodes when the next
                # batch records a backward pass on the CUDA capture stream.
                del loss, drift
            if labels is not None:
                imitated += len(labels)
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
