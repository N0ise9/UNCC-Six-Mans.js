"""Check the active learner, rollout inputs and driver math without updating either policy."""
import numpy as np
import torch

from neural_live import logits


PARTS = ("trunk", "context", "actor", "value", "future")


@torch.no_grad()
def validate(agent, optimizer):
    """Keep broken weights or Adam accumulators out of the next checkpoint."""
    checks = [torch.isfinite(p).all() for p in agent.parameters()]
    for p, state in optimizer.state.items():
        if not state:
            continue  # Adam creates the state only after the first gradient.
        for key in ("exp_avg", "exp_avg_sq"):
            value = state.get(key)
            if not isinstance(value, torch.Tensor) or value.shape != p.shape:
                raise ValueError("Invalid Adam state shape")
            checks.append(torch.isfinite(value).all())
        checks.append((state["exp_avg_sq"] >= 0).all())
    if not torch.stack(checks).all():
        raise ValueError("Invalid neural update or optimizer state")


@torch.inference_mode()
def probe(agent, actor, rollout, device):
    """Compare equal weights and inputs before optimization, never the sampled buttons.

    Use small blocks spread across time to include adjacent seats in all modes.
    Avoid sampling training RNG or moving the learner to another device.
    """
    states = rollout.states
    count = min(len(states), 96)
    ids = (np.arange(count) if count < 96 else
           (np.linspace(0, len(states)-24, 4, dtype=int)[:, None] + np.arange(24)).ravel())
    rows = states[ids]
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite match observation")
    x = torch.as_tensor(rows, device=device)
    hidden = agent.encode(x)
    policy, values, future = agent(x)
    if not all(torch.isfinite(t).all() for t in (hidden, policy, values, future)):
        raise ValueError("Nonfinite neural output")
    expected = policy.cpu().numpy().argmax(-1)
    if hasattr(rollout, "logits"):
        worker = rollout.logits[ids].argmax(-1)  # positive temperature leaves argmax unchanged
    else:
        worker = actor.action_logits(torch.from_numpy(rows)).argmax(-1).numpy()
    weights = {k: v.numpy() for k, v in actor.state_dict().items()}
    live = np.stack([logits(weights, row).argmax(-1) for row in rows])
    return dict(decisions=count, workerMatches=int((expected == worker).all(1).sum()),
                driverMatches=int((expected == live).all(1).sum()), units=hidden.shape[1],
                varying=int((hidden.std(0, correction=0) > 1e-5).sum()))


@torch.no_grad()
def changed(agent, actor):
    """Measure actual parameter movement, including any optimizer momentum."""
    result = {}
    for name in PARTS:
        pairs = zip(getattr(agent, name).parameters(), getattr(actor, name).parameters(), strict=True)
        result[name] = any(not torch.equal(p.cpu(), old) for p, old in pairs)
    return result
