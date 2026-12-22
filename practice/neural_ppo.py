"""On-policy RocketSim rollouts, clipped actor/critic updates and replay supervision."""
from dataclasses import dataclass, fields
from math import isfinite

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from neural_features import POSITION, V3_WIDTH, commands
from neural_model import imitation_loss, log_probs
from neural_play import GAMMA
from neural_replay_quality import IMITATE, SOURCE, TRAIN_COLUMNS, account, reconsider
from neural_sequences import reinforce
from neural_transfer import recover, reinforce_entry


DEFAULT_TRACE_DECAY = .96


def _check_trace_decay(decay):
    if not 0 <= decay <= 1:
        raise ValueError("GAE trace decay must be in [0, 1]")


def advantages(rewards, values, terminals, bootstrap, gamma=GAMMA, decay=DEFAULT_TRACE_DECAY):
    """Carry credit across rollout boundaries via the critic, never across resets."""
    trace = np.zeros_like(bootstrap)
    result = np.empty_like(rewards)
    for t in reversed(range(len(rewards))):
        live = gamma * (1 - terminals[t])
        trace = rewards[t] - values[t] + live * (bootstrap + decay * trace)
        result[t] = trace
        bootstrap = values[t]
    return result


def device_advantages(rewards, values, terminals, bootstrap, gamma=GAMMA, decay=DEFAULT_TRACE_DECAY):
    """Parallel backward credit scan over time, independently for every seat."""
    live = (~terminals).to(values.dtype) * gamma
    following = torch.cat((values[1:], bootstrap.unsqueeze(0)))
    trace = torch.addcmul(rewards - values, live, following)
    # Each block maps the remaining credit to trace + carry * remaining.
    # Join adjacent blocks, doubling their span. A reset anywhere in the
    # first block zeroes its carry, cutting off the second block entirely.
    carry = live[:-1] * decay
    span = 1
    while span < len(trace):
        joined = torch.addcmul(trace[:-span], carry, trace[span:])
        trace = torch.cat((joined, trace[-span:]))
        if 2 * span < len(trace):
            carry = carry[:-span] * carry[span:]
        span *= 2
    return trace


class _Sampling:
    """Keep the behavior policy's temperature with each action, including after shuffling."""
    def __post_init__(self):
        if self.temperature is None:
            self.temperature = np.ones(len(self.states), dtype=np.float32)


@dataclass
class Rollout(_Sampling):
    states: np.ndarray
    actions: np.ndarray
    old_logp: np.ndarray
    returns: np.ndarray
    advantage: np.ndarray
    teacher: np.ndarray
    temperature: np.ndarray | None = None


@dataclass
class Experience(_Sampling):
    """Raw decisions while the trainer still owns the unchanged policy."""
    states: np.ndarray
    actions: np.ndarray
    logits: np.ndarray
    rewards: np.ndarray
    terminals: np.ndarray
    teacher: np.ndarray
    last: np.ndarray
    temperature: np.ndarray | None = None

    @torch.no_grad()
    def targets(self, agent, x, actions, *, trace_decay=DEFAULT_TRACE_DECAY):
        _check_trace_decay(trace_decay)
        # Workers save the exact, already tempered sampling logits. Do not
        # reconstruct them with a CUDA forward pass or divide a second time.
        logits = torch.as_tensor(self.logits, device=x.device)
        old = logits.log_softmax(-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1).sum(-1)
        # No optimizer step is allowed between sampling and this batched
        # critic pass. Bootstrap each field from its own final observation.
        last = torch.as_tensor(self.last, device=x.device)
        states = torch.cat((x, last))
        values = agent.value(agent.encode(states)).squeeze(-1)
        seats = len(last)
        rewards = torch.as_tensor(self.rewards, device=x.device).view(-1, seats)
        done = torch.as_tensor(self.terminals, device=x.device).view_as(rewards)
        adv = device_advantages(rewards, values[:-seats].view_as(rewards), done, values[-seats:],
                                decay=trace_decay).flatten()
        std, mean = torch.std_mean(adv, correction=0)
        return old, adv + values[:-seats], (adv - mean) / (std + 1e-6)


@torch.inference_mode()
def collect(agent, arenas, horizon, reset, check, noise=None, *, match_temperature=1.,
            trace_decay=DEFAULT_TRACE_DECAY, contact_log=None):
    """Sample one immutable policy. Batched workers defer GAE to learn()."""
    _check_trace_decay(trace_decay)
    history = []
    seats = sum(arena.learner_count for arena in arenas)
    if not 0 < match_temperature <= 1:
        raise ValueError("Match temperature must be in (0, 1]")
    # A field retains its lane across resets. Keep full exploration for
    # isolated mechanics, including those without an explicit instruction.
    scale = torch.ones(seats, 1, 1)
    if match_temperature != 1.:
        offset = 0
        for arena in arenas:
            end = offset + arena.learner_count
            if arena.lane in ("matches", "situations"):
                scale[offset:end] = match_temperature
            offset = end
    temperature = np.tile(scale.numpy().ravel(), horizon)

    def observe_all():
        return np.stack([row for arena in arenas for row in arena.observations()])

    for tick in range(horizon):
        if tick % 8 == 0:
            check()
        states = observe_all()
        if noise is not None:
            # Subtracting logsumexp cannot change the argmax. The trainer
            # drew independent log-exponentials for every seat and tick.
            logits = agent.action_logits(torch.from_numpy(states))
            logits = (logits / scale if match_temperature != 1. else logits).numpy()
            actions = (logits - noise[tick]).argmax(-1)
            record = (logits,)
        else:
            logits, values, _ = agent(torch.from_numpy(states))
            if match_temperature != 1.:
                logits = logits / scale
            log = F.log_softmax(logits, dim=-1)
            sampled = (log - torch.empty_like(log).exponential_().log_()).argmax(-1)
            old_logp = log.gather(-1, sampled.unsqueeze(-1)).squeeze(-1).sum(-1)
            actions = sampled.numpy()
            record = old_logp.numpy(), values.numpy()
        controls = [commands(a) for a in actions.tolist()]
        rewards, done, teachers = [], [], []
        if contact_log is not None:
            contact_log.append([])
        for arena in arenas:
            offset, count = len(rewards), arena.learner_count
            credit, terminal, targets = arena.act_team(controls[offset:offset + count])
            if contact_log is not None:
                contact_log[-1].extend(arena.field_contacts)
            for seat, age in getattr(arena, "confirmed", ()):
                reinforce(history, offset + seat, age)
            if getattr(arena, "entry", None):
                seat, launch, contact = arena.entry
                reinforce_entry(history, offset + seat, launch, contact)
            for seat, age in getattr(arena, "setbacks", ()):
                reconsider(history, offset + seat, age, arena.stats, arena.size)
            if terminal and getattr(arena, "retry_actions", None):
                changed = recover(history, offset, arena.retry_actions, arena.ticks,
                                  (states[offset], actions[offset], targets[0]))
                arena.stats[f"transfer_{arena.size}_retryRows"] += changed
            if len(credit) != count or len(targets) != count:
                raise ValueError("Lost a learner in a team rollout")
            rewards.extend(credit)
            done.extend([terminal] * count)
            teachers.extend(targets)
            if terminal:
                reset(arena)
        history.append((states, actions, *record, rewards, done, teachers))
    if noise is not None:
        states, actions, logits, rewards, done, teacher = map(np.concatenate, zip(*history))
        return Experience(states, actions, logits, rewards.astype(np.float32), done, teacher,
                          observe_all(), temperature)
    last = torch.from_numpy(observe_all())
    _, bootstrap, _ = agent(last)
    states, actions, logp, values, rewards, done, teacher = map(np.concatenate, zip(*history))
    shape = (horizon, seats)
    adv = advantages(rewards.astype(np.float32).reshape(shape), values.reshape(shape),
                     done.astype(np.float32).reshape(shape), bootstrap.numpy(), decay=trace_decay).flatten()
    return Rollout(states, actions, logp, adv + values, adv, teacher, temperature)


def combine(batches, horizon):
    """Rejoin independent fields in time-major order. Normalize only once."""
    def join(name):
        rows = [getattr(batch, name) for batch in batches]
        if name == "last":
            return np.concatenate(rows)
        if len(rows) == 1:
            return rows[0]
        grid = [row.reshape(horizon, -1, *row.shape[1:]) for row in rows]
        return np.concatenate(grid, axis=1).reshape(-1, *rows[0].shape[1:])

    if isinstance(batches[0], Experience):
        return Experience(*(join(field.name) for field in fields(Experience)))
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


def _timing_scale(inputs, targets):
    """Emphasize measured transitions, with the same weight on letting go.

    Never infer a dodge from a replay. The three button channels contain
    only observed controls. Air roll can share the handbrake button.
    """
    prior = inputs[:, V3_WIDTH + 5:V3_WIDTH + 8]
    changed = prior == 1 - 2 * targets[:, 5:]
    jump, boost, slide = changed.split(1, dim=1)
    ground = inputs[:, 35:36] == 1
    return torch.cat((torch.ones_like(inputs[:, :5]), 1. + jump, 1. + .25 * boost,
                      ground * (1. + slide)), dim=1)


def replay_loss(logits, targets, forecast, future, inputs=None):
    # Keep the original denominator of observed labels so a batch from
    # just one source still receives that source's full discount.
    if future.size(1) not in (14, 15, TRAIN_COLUMNS):
        raise ValueError("Expected replay labels with optional source and decision weights")
    weight = future[:, SOURCE:SOURCE + 1] if future.size(1) > SOURCE else 1.

    def classification(scores, labels, scale):
        loss = F.cross_entropy(scores.reshape(-1, 3), labels.flatten(), ignore_index=-1, reduction="none")
        return (loss.view_as(labels) * scale).sum() / (labels >= 0).sum().clamp_min(1)

    # A bad decision is still a valid example of how players and the ball
    # actually move. Only the controller loss sees the imitation discount.
    trust = future[:, IMITATE:IMITATE + 1] if future.size(1) == TRAIN_COLUMNS else 1.
    scale = weight * trust
    if inputs is not None:
        scale = scale * _timing_scale(inputs, targets)
    controls = classification(logits, targets, scale)
    motion = (F.smooth_l1_loss(forecast[:, :9], future[:, :9], reduction="none") * weight).mean()
    intent = classification(forecast[:, 9:], future[:, 9:14].long(), weight)
    return controls + .4 * motion + .55 * intent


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
    sample = data.training_sample if hasattr(type(data), "training_sample") else data.sample
    for _ in range(batches):
        check()
        samples = sample(256, rng)
        if samples is None:
            break
        x, targets, future = (torch.as_tensor(a, device=device) for a in samples)
        logits, _, forecast = agent(x)
        loss = replay_loss(logits, targets, forecast, future, x)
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


def pace_loss(logits, inputs, teacher):
    """Reinforce steering and boost on clear ground runs in actual play."""
    # Use the covering or support lane when assigned, otherwise the intercept.
    # Only amplify existing labels that fit the visible route. A close touch,
    # takeoff, powerslide or change of direction needs its ordinary supervision.
    routes = inputs[:, POSITION]
    route = torch.where(routes[:, 17:18] > 0, routes[:, 14:19], routes[:, 8:13])
    forward, _, turn, gap, closing = route.unbind(1)
    run = ((inputs[:, 3] == 0) & (inputs[:, 35] == 1) & (inputs[:, 36] == 0)
           & (inputs[:, 21] <= 45/5200) & (teacher[:, 0] == 2)
           & (teacher[:, 5] != 1) & (teacher[:, 7] != 1)
           & (gap > 480/3200) & (forward > .5))
    steer, boost = teacher[:, 1], teacher[:, 6]
    # turn is the yaw-rate-corrected error in radians times five. Keep
    # both turn directions as counterexamples to centering the wheel.
    center = (steer == 1) & (turn.abs() <= .60)
    turning = ((steer == 0) & (turn < 0)) | ((steer == 2) & (turn > 0))
    burn = (boost == 1) & (forward > .96) & (closing > -.05) & (closing < .96)
    fuel = inputs[:, 34] > 0
    scales = torch.stack((2. * center + turning, fuel * (1.5 * burn + (boost == 0))), 1)
    scores = torch.stack((logits[:, 1], logits[:, 6]), 1)
    labels = torch.stack((steer, boost), 1)
    loss = F.cross_entropy(scores.flatten(0, 1), labels.flatten(), ignore_index=-1, reduction="none")
    # Fixed per-decision cap on gradient weight, even for a single rare
    # label. Avoid variable-length indexing and device reads during capture.
    return (loss.view_as(labels) * scales * run[:, None]).sum() / len(inputs)


def objective(agent, inputs, action, old, returns, adv, teacher, targets, future, weights,
              verified=None, temperature=None, contact_targets=None):
    if contact_targets is None:
        policy, values, forecasts = agent(inputs)
    else:
        policy, values, forecasts = agent(inputs, with_contact=True)
    count = len(action)
    logits = policy[:count]
    # Match the distribution that produced each action for the PPO ratio,
    # entropy and drift. The critic and all imitation use the original model.
    sampling = logits if temperature is None else logits / temperature[:, None, None]
    logp, entropy = log_probs(sampling, action)
    change = logp - old
    ratio = change.exp()
    drift = ((ratio - 1) - change).mean()
    surrogate = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
    actor = -surrogate - .0008 * entropy.mean()
    critic = .5 * F.mse_loss(values[:count], returns)
    loss = actor + critic + weights[0] * imitation_loss(logits, teacher[:count])
    if contact_targets is not None:
        contact_loss = F.cross_entropy(forecasts[:count, 24:], contact_targets, ignore_index=-1, reduction="sum")
        loss = loss + .08 * contact_loss / (contact_targets >= 0).sum().clamp_min(1)
        forecasts = forecasts[:, :24]
    if len(weights) > 4:
        loss = loss + weights[4] * pace_loss(logits, inputs[:count], teacher[:count])
    # Successful trajectories are off-policy. Give them no advantage,
    # return, value target or vote in the policy drift estimate.
    if len(teacher) > count:
        scale = weights[3] if len(weights) > 3 else .32
        if len(weights) > 4:
            # Gameplay corrections are padded for CUDA. Never let a single
            # labelled action take the share reserved for a whole batch.
            scale = scale * (teacher[count:] >= 0).any(1).float().mean()
        loss = loss + scale * imitation_loss(policy[count:len(teacher)], teacher[count:])
    if targets is not None:
        block = slice(len(teacher), len(teacher) + len(targets))
        expert = replay_loss(policy[block], targets, forecasts[block], future, inputs[block])
        loss = loss + weights[1] * expert
    if verified is not None and len(verified):
        # A bounded auxiliary loss only. Never replace on-policy actions,
        # old probabilities, returns or advantages. The weight counts the
        # actual verified rows, excluding any ignored CUDA padding.
        loss = loss + weights[2] * imitation_loss(policy[-len(verified):], verified)
    return loss, drift


class _GradientGraph:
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
        if self.graph is not None and (len(self.inputs) != len(inputs) or
                                       any(a.shape != b.shape for a, b in zip(self.inputs, inputs, strict=True))):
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
            # Another graph or an eager update may have replaced these
            # gradients since the previous replay. Restore the output buffers.
            for param, grad in zip(self.agent.parameters(), self.grads, strict=True):
                param.grad = grad
        self.graph.replay()
        loss, drift, norm = self.diagnostics.tolist()
        if not all(map(isfinite, (loss, drift, norm))):
            raise ValueError("Nonfinite CUDA gradient update")
        return drift


class CudaGradients(_GradientGraph):
    """Keep the ordinary and verified minibatches in separate fixed graphs."""
    VERIFIED_ROWS = 24  # Up to 16 ground and eight team proposals per generation.

    def __init__(self, agent):
        super().__init__(agent)
        self.verified = _GradientGraph(agent)


def learn(agent, optimizer, rollout, data, rng, generation, device, check, minibatch=256, epochs=4,
          practice=None, gradients=None, examples=None, library=None, replay_metrics=None, choices=None,
          repairs=None, lessons=None, actor=None, gameplay=False, *, trace_decay=DEFAULT_TRACE_DECAY,
          contacts=None):
    """Use the same trace decay as collect() for any deferred targets."""
    x, action, teacher = (torch.as_tensor(a, device=device) for a in
                          (rollout.states, rollout.actions, rollout.teacher))
    temperature = torch.as_tensor(rollout.temperature, device=device)
    if contacts is not None:
        contacts = torch.as_tensor(contacts, device=device)
        if contacts.shape != (len(x),):
            raise ValueError("Expected one future contact label per local rollout decision")

    if isinstance(rollout, Experience):
        old, returns, adv = rollout.targets(agent, x, action, trace_decay=trace_decay)
    else:
        _check_trace_decay(trace_decay)
        old, returns, adv = (torch.as_tensor(a, device=device) for a in
                             (rollout.old_logp, rollout.returns, rollout.advantage))
    steps = imitated = 0
    # Upload replay rows in one batch. LayerNorm acts per example, so
    # simulated and recorded observations can share one forward pass.
    batches = epochs * ((len(x) + minibatch - 1) // minibatch)
    demos = examples.sample(64 * batches) if examples is not None else None
    if demos is not None and choices is not None:
        choices.mix(demos, rng)
    # Keep each source's quota in *every* minibatch, including the first
    # one if PPO stops early. Hypothetical controls have no policy ratio.
    sources = [("demo", 64, demos)]
    if repairs is not None:
        sources.append(("repair", 8, repairs.sample(8 * batches, rng)))
    if lessons is not None:
        sources.extend(lessons.sample(batches, rng, actor))
    active = [(name, size, rows) for name, size, rows in sources if rows is not None]
    if active:
        demo_size = sum(size for _, size, _ in active)
        def merged(col):
            groups = [rows[col].reshape(batches, size, -1) for _, size, rows in active]
            block = groups[0] if len(groups) == 1 else np.concatenate(groups, axis=1)
            return torch.as_tensor(block.reshape(batches * demo_size, -1), device=device)
        paths, controls = merged(0), merged(1)
    sample = data.training_sample if hasattr(type(data), "training_sample") else data.sample
    samples = sample(128 * batches, rng)
    if library is not None:
        samples = library.mix(samples, 128 * batches)
    if samples is not None:
        replay, targets, future = (torch.as_tensor(a, device=device) for a in samples)
    verified_count = 0
    if practice is not None:
        approaches, verified = (torch.as_tensor(a, device=device) for a in practice)
        verified_count = len(verified)
        if len(approaches) != verified_count:
            raise ValueError("Each verified approach needs one target")
        if gradients is not None and 0 < verified_count < gradients.VERIFIED_ROWS:
            # LayerNorm is per row. Ignore all controls for the extra rows so
            # neither the imitation numerator nor its denominator changes.
            padding = (0, 0, 0, gradients.VERIFIED_ROWS - verified_count)
            approaches = F.pad(approaches, padding)
            verified = F.pad(verified, padding, value=-1)
    # Keep rare human mechanics and reliable steering in the mix even
    # after thousands of generations of noisy exploration.
    teacher_weight = max(.16, .22 / (1 + generation / 150))
    replay_weight = max(.08, .18 / (1 + generation / 500))
    verified_weight = .04 * min(1., verified_count / 12)
    # A handful of match corrections mustn't inherit the full weight of
    # the paused specialist archive. Keep their contribution per row bounded.
    demo_weight = min(.32, .004 * sum(size for _, size, _ in active)) if gameplay else .32
    coefficients = (teacher_weight, replay_weight, verified_weight, demo_weight)
    if gameplay:
        coefficients += (.04,)
    weights = torch.tensor(coefficients, device=device)
    def completed():
        if samples is not None:
            account(replay_metrics, samples[2], imitated)
        if replay_metrics is not None:
            for name, size, rows in active:
                if name != "demo":
                    consumed = (rows[1][:steps * size] >= 0).any(1)
                    key = name + "_used"
                    replay_metrics[key] = replay_metrics.get(key, 0) + int(consumed.sum())
        return steps, imitated

    for _ in range(epochs):
        for index, ids in enumerate(torch.randperm(len(x), device=device).split(minibatch)):
            check()
            inputs, teachers = x[ids], teacher[ids]
            if active:
                rows = slice(demo_size * steps, demo_size * (steps + 1))
                inputs = torch.cat((inputs, paths[rows]))
                teachers = torch.cat((teachers, controls[rows]))
            labels = prediction = None
            if samples is not None and imitated < len(replay):
                rows = slice(imitated, imitated + 128)
                inputs = torch.cat((inputs, replay[rows]))
                labels, prediction = targets[rows], future[rows]
            teach = verified_count > 0 and index == 0
            if teach:
                inputs = torch.cat((inputs, approaches))
            # A zero-length target keeps all captured inputs tensors. Pass
            # temperatures as data so graph replay sees each new permutation.
            batch = (inputs, action[ids], old[ids], returns[ids], adv[ids], teachers, labels, prediction,
                     weights, verified if teach else teachers[:0], temperature[ids])
            if contacts is not None:
                batch += (contacts[ids],)
            drift = None
            if (gradients is not None and len(ids) == 256 and labels is not None and len(labels) == 128
                    and (not teach or verified_count <= gradients.VERIFIED_ROWS)):
                graph = gradients.verified if teach else gradients
                if not graph.disabled:
                    drift = graph.run(batch)
            captured = drift is not None
            if not captured:
                loss, drift = objective(agent, *batch)
            # Stop the update if this rollout has become too stale.
            if steps and drift > .045:
                return completed()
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
    return completed()


@torch.inference_mode()
def agreement(agent, data, rng, device):
    sample = data.sample(1024, rng, held=True)
    if sample is None:
        return None
    x, y = (torch.as_tensor(a, device=device) for a in sample[:2])
    pred = agent(x)[0].argmax(-1)
    mask = y >= 0
    return (pred[mask] == y[mask]).float().mean().item() if mask.any() else None
