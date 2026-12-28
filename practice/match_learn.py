"""Small categorical skill selector with an independent value estimate.

Only this model is trained. Academy motors and frozen opponents are read-only.
"""
import numpy as np
import torch
from torch import nn

from match_policy import INDEX, N, WIDTH, HIDDEN, read


def network():
    net = nn.Sequential(nn.Linear(WIDTH, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, HIDDEN),
                        nn.Tanh(), nn.Linear(HIDDEN, N+1))
    with torch.no_grad():
        # Start from feasible tactical priors with near-tied residuals.
        net[-1].weight.mul_(.05)
        net[-1].bias.zero_()
    return net


def frozen(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def export(state):
    return tuple(state[f"{i}.{name}"].detach().cpu().numpy().copy()
                 for i in (0, 2, 4) for name in ("weight", "bias"))


def advantages(paths, gamma=.992, lam=.993):
    """Credit delayed results across variable duration decisions per seat."""
    samples = []
    for rows in paths:
        following = trace = 0.
        for obs, prior, key, old_log, value, reward, ticks in reversed(rows):
            if ticks <= 0:
                raise ValueError("Empty tactical decision")
            trace = reward + gamma**ticks*following - value + (gamma*lam)**ticks*trace
            following = value
            samples.append((obs, prior, key, old_log, trace, value+trace))
    if not samples:
        raise ValueError("No decisions played")
    return tuple(np.asarray(c) for c in zip(*samples))


def teaching_examples(examples):
    # Human decisions are weak labels. Do not learn impossible choices
    # or use the outcome/future frames as selector inputs.
    x, y, weights = [], [], []
    for f, key, weight in examples:
        if key not in INDEX or not np.isfinite(weight) or weight <= 0 or f.me.demolished:
            continue
        obs = read(f)
        if obs.bias[INDEX[key]] < -100 or not np.isfinite(obs.state).all():
            continue
        x.append(obs.state)
        y.append(INDEX[key])
        weights.append(min(float(weight), 3.))
    return x, y, weights


def update(model, opt, paths, examples, epochs=4):
    device = next(model.parameters()).device

    def tensor(a, kind=torch.float32):
        return torch.as_tensor(np.asarray(a), dtype=kind, device=device)

    x, bias, ids, old, adv, targets = advantages(paths)
    x, bias, ids = tensor(x), tensor(bias), tensor(ids, torch.long)
    old, adv, targets = tensor(old), tensor(adv), tensor(targets)
    adv = (adv-adv.mean()) / adv.std(unbiased=False).clamp_min(.03)
    replay, labels, weight = teaching_examples(examples)
    if replay:
        replay_x, replay_y, replay_w = tensor(replay), tensor(labels, torch.long), tensor(weight)
    for _ in range(epochs):
        out = model(x)
        values = out[:, N]
        logits = out[:, :N]+bias
        logp = torch.log_softmax(logits, 1)
        ratio = torch.exp(logp.gather(1, ids[:, None]).squeeze(1) - old)
        policy = -torch.min(ratio*adv, ratio.clamp(.82, 1.18)*adv).mean()
        critic = nn.functional.smooth_l1_loss(values, targets)
        entropy = -(logp.exp()*logp).sum(1).mean()
        loss = policy + .6*critic - .012*entropy
        if replay:
            # Supervise raw preferences, not the role and feasibility constraints.
            replay_loss = nn.functional.cross_entropy(model(replay_x)[:, :N], replay_y, reduction="none")
            loss = loss + .035*(replay_loss*replay_w).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), .75, error_if_nonfinite=True)
        opt.step()
    return dict(loss=round(loss.item(), 6), entropy=round(entropy.item(), 6),
                valueLoss=round(critic.item(), 6), examples=len(ids), replayUsed=len(replay))


def retention(root, generation, index):
    """Exercise a different frozen certificate on a disjoint stream each time."""
    from academy_audit import starts
    from academy_feedback import measures
    from academy_mechanics import _simulate
    from academy_recall import Certificate, _load
    from academy_suite import ORDER, curriculum
    from academy_train import load, controller, Driver, examine_course

    key = ORDER[index % len(ORDER)]
    seed = (1 << 242) + generation*100 + index % len(ORDER)
    if key == "driving":
        source = load(root/"ground-7.pt")
        with torch.random.fork_rng(devices=[]):
            model = Driver(precision=True)
        model.load_state_dict(source["model"])
        drive = controller(model.eval())

        def test(n):
            # The same benchmark, timing and brake semantics as graduation.
            return int(examine_course(seed+n, n, 7, 3, drive)["passed"])
    else:
        folder = root/"mechanics"/key
        if key == "air_bump" and (folder/"course-2").is_dir():
            folder = folder/"course-2"
        path = folder/"level-7.pt"
        source = torch.load(path, map_location="cpu", weights_only=True)
        cert = Certificate(path, source["run"], source["report"]["generation"])
        actor = _load(key, cert, path.stat().st_mtime_ns)
        skill = curriculum(key)
        stage = dict(level=len(skill.levels), practiceRadius=skill.levels[-1].radius)

        def test(n):
            cases = starts(key, stage["level"], seed+n, n)
            rows = _simulate(actor, cases, practice=None)
            return int(measures(skill, stage, rows)[0]["passed"])
    checked = 18
    passed = test(checked)
    if passed < checked:
        # A short sample is a screen, not a new certificate. Recheck a
        # larger fresh sample before blocking a match promotion.
        checked = 108
        passed = test(checked)
    return dict(skill=key, passed=passed, checked=checked)
