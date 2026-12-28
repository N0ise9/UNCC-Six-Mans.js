"""Joint tactical and motor learning on top of read-only Academy policies."""
import numpy as np
import torch
from torch import nn

from match_execution import AXES, HIDDEN_GAIN, PLAN_GAIN, SIGMA, MOTION, motion
from match_plans import PLAN_WIDTH
from match_choices import recorded_choice
from match_routes import ROUTE_WIDTH
from match_policy import INDEX, N, WIDTH, BASE_WIDTH, HIDDEN, CONTEXT_WIDTH, CONTEXT_SCALE
from match_rotation import SIGNALS
from match_touch import WIDTH as TOUCH_WIDTH


class Selector(nn.Sequential):
    """Preserve the original six parameters and their Adam history in order."""

    def __init__(self):
        super().__init__(nn.Linear(BASE_WIDTH, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, HIDDEN),
                         nn.Tanh(), nn.Linear(HIDDEN, N+1))
        # A separate projection starts with no influence or stale momentum.
        # The smaller scale keeps a wide field from overwhelming the original
        # state on the first few updates. Both actor and critic train it.
        self.field = nn.Linear(CONTEXT_WIDTH, HIDDEN, bias=False)
        self.execution = nn.Linear(HIDDEN+N+PLAN_WIDTH, AXES)
        self.rotation = nn.Linear(SIGNALS, HIDDEN, bias=False)
        # The selector can learn which lane is safe before it picks a skill.
        # The existing motor already receives these forecasts after selection.
        self.lanes = nn.Linear(PLAN_WIDTH, HIDDEN, bias=False)
        self.routes = nn.Linear(ROUTE_WIDTH, HIDDEN, bias=False)
        self.motion = nn.Linear(MOTION, AXES, bias=False)
        self.touch = nn.Linear(TOUCH_WIDTH, 1, bias=False)
        with torch.no_grad():
            self[4].weight.mul_(.05)
            self[4].bias.zero_()
            self.field.weight.zero_()
            self.execution.weight.zero_()
            self.execution.bias.zero_()
            self.rotation.weight.zero_()
            self.lanes.weight.zero_()
            self.routes.weight.zero_()
            self.motion.weight.zero_()
            self.touch.weight.zero_()

    def forward(self, x, ids=None, plans=None):
        base = self[0](x[..., :BASE_WIDTH])
        base = base + CONTEXT_SCALE * self.field(x[..., BASE_WIDTH:WIDTH])
        if x.shape[-1] > WIDTH:
            base = base + CONTEXT_SCALE * self.rotation(x[..., WIDTH:WIDTH+SIGNALS])
        if x.shape[-1] > WIDTH+SIGNALS:
            base = base + CONTEXT_SCALE * self.lanes(x[..., WIDTH+SIGNALS:WIDTH+SIGNALS+PLAN_WIDTH])
        if x.shape[-1] > WIDTH+SIGNALS+PLAN_WIDTH:
            base = base + CONTEXT_SCALE * self.routes(x[..., WIDTH+SIGNALS+PLAN_WIDTH:])
        hidden = self[1](base)
        hidden = self[3](self[2](hidden))
        output = self[4](hidden)
        if ids is None:
            return output
        skills = nn.functional.one_hot(ids, N).to(hidden.dtype)
        controls = self.execution(torch.cat((hidden*HIDDEN_GAIN, skills, plans*PLAN_GAIN), -1))
        if hasattr(self, "motion"):
            controls = controls + self.motion(torch.stack(motion(x), -1).clamp(-1., 1.))
        return output, controls.tanh()


def network():
    return Selector()


def restore(model, opt, data):
    """Read the original checkpoint without modifying any stored tensors."""
    weights, optimizer = data["model"], data["optimizer"]
    if data["format"] in (1, 2, 3, 4, 5, 6, 7):
        missing = {1: 8, 2: 7, 3: 5, 4: 4, 5: 3, 6: 2, 7: 1}[data["format"]]
        expected = model.state_dict()
        if list(weights) != list(expected)[:-missing]:
            raise ValueError("Unexpected legacy model layout")
        weights = {k: weights[k] if k in weights else torch.zeros_like(v) for k, v in expected.items()}
        group, = optimizer["param_groups"]
        indices = opt.state_dict()["param_groups"][0]["params"]
        if group["params"] != indices[:-missing]:
            raise ValueError("Unrecognized legacy optimizer layout")
        optimizer = dict(optimizer, param_groups=[dict(group, params=indices)])
    model.load_state_dict(weights)
    opt.load_state_dict(optimizer)


def frozen(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def export(state):
    names = [f"{i}.{name}" for i in (0, 2, 4) for name in ("weight", "bias")]
    # Old frozen opponents continue to use precisely their original inputs.
    if "field.weight" in state:
        names.append("field.weight")
    if "execution.weight" in state:
        names.extend(("execution.weight", "execution.bias"))
    if "rotation.weight" in state:
        names.append("rotation.weight")
    if "lanes.weight" in state:
        names.append("lanes.weight")
    if "routes.weight" in state:
        names.append("routes.weight")
    if "motion.weight" in state:
        names.append("motion.weight")
    if "touch.weight" in state:
        names.append("touch.weight")
    return tuple(state[k].detach().cpu().numpy().copy() for k in names)


def advantages(paths, gamma=.992, lam=.993):
    """Credit delayed results across variable duration decisions per seat."""
    samples = []
    for rows in paths:
        following = trace = 0.
        for row in reversed(rows):
            obs, prior, key, old_log, value, reward, ticks = row[:7]
            if ticks <= 0:
                raise ValueError("Empty tactical decision")
            trace = reward + gamma**ticks*following - value + (gamma*lam)**ticks*trace
            following = value
            samples.append((obs, prior, key, old_log, trace, value+trace))
    if not samples:
        raise ValueError("No decisions played")
    return tuple(np.asarray(c) for c in zip(*samples))


def teaching_examples(examples, *, include_bias=False):
    # Human decisions are weak labels. Do not learn impossible choices
    # or use the outcome/future frames as selector inputs.
    x, y, weights, bias = [], [], [], []
    for example in examples:
        if len(example) == 3:
            f, key, weight = example
            context = None
        else:
            f, key, weight, context = example
        if key not in INDEX or not np.isfinite(weight) or weight <= 0 or f.me.demolished:
            continue
        obs = recorded_choice(f, context, key)
        if obs is None or not np.isfinite(obs.state).all():
            continue
        x.append(obs.state)
        bias.append(obs.bias)
        y.append(INDEX[key])
        weights.append(min(float(weight), 3.))
    return (x, y, weights, bias) if include_bias else (x, y, weights)


def _pressure_mask(paths, pressure_paths):
    # A seat's whole trajectory belongs to the same opponent. Reversing its
    # decisions in advantages() therefore leaves this mask in the same order.
    selected = {id(path) for path in pressure_paths}
    lengths = [len(path) for path in paths]
    flags = [id(path) in selected for path in paths]
    if (len(selected) != len(pressure_paths) or sum(flags) != len(selected)
            or not selected.issubset(map(id, paths))):
        raise ValueError("Pressure paths must occur exactly once in this rollout")
    return np.repeat(flags, lengths)


def actor_targets(advantages, bias, valid=None, *, pressure=None, full_speed=False):
    """Keep forced commands in the value targets but outside the actor statistics."""
    possible = (bias > -100.).sum(1) > 1
    if valid is not None:
        possible = possible | valid.bool().any(1)
    weight = possible.float()
    if pressure is not None:
        # Group Nexto's main field with any paired replays. Target a share of the
        # policy loss, without magnifying tiny samples or reducing a larger
        # natural share. A forced command never earns policy weight.
        target = .20 if full_speed else .13
        count = (possible & pressure).sum()
        others = possible.sum() - count
        gain = (target/(1-target)*others/count.clamp_min(1)).clamp(1., 4.)
        weight = weight * torch.where(pressure & (count >= 24), gain, 1.)
    weight = weight/weight.sum().clamp_min(1)
    centered = advantages-(advantages*weight).sum()
    scale = (centered.square()*weight).sum().sqrt().clamp_min(.03)
    return centered/scale, weight


def update(model, opt, paths, examples, epochs=4, *, demonstrations=None, contacts=(),
           pressure_paths=(), full_speed=False, discoveries=()):
    from match_coach import demonstration_loss
    device = next(model.parameters()).device

    def tensor(a, kind=torch.float32):
        return torch.as_tensor(np.asarray(a), dtype=kind, device=device)

    x, bias, ids, old, adv, targets = advantages(paths)
    x, bias, ids = tensor(x), tensor(bias), tensor(ids, torch.long)
    old, adv, targets = tensor(old), tensor(adv), tensor(targets)
    # Same reverse order as advantages. The sampled pre-tanh controls and
    # plan must be the ones used by the worker, never a replanned trajectory.
    moves = [row[7] for rows in paths for row in reversed(rows) if len(row) > 7]
    active = 0
    valid = None
    if moves:
        if len(moves) != len(ids):
            raise ValueError("Incomplete motor rollout")
        samples, valid, motor_old, plans = map(tensor, zip(*moves))
        active = int(valid.any(1).sum().item())
        old = old + motor_old
    pressure = tensor(_pressure_mask(paths, pressure_paths), torch.bool) if pressure_paths else None
    adv, actor_weight = actor_targets(adv, bias, valid, pressure=pressure, full_speed=full_speed)
    replay, labels, weight, priors = teaching_examples(examples, include_bias=True)
    if replay:
        replay_x, replay_y, replay_w = tensor(replay), tensor(labels, torch.long), tensor(weight)
        replay_prior = tensor(priors)
    demo = None
    if demonstrations is not None and len(demonstrations):
        demo = tensor(demonstrations)
    if len(discoveries) > 8:
        raise ValueError("Too many independent demonstrations")
    transfer = tensor(discoveries) if len(discoveries) else None
    if contacts:
        options, outcomes = map(tensor, zip(*contacts))
    for _ in range(epochs):
        if moves:
            out, means = model(x, ids, plans)
            # One joint action per tactical decision. The Gaussian constants
            # and tanh Jacobian cancel for the same sample in the PPO ratio.
            motor_log = -.5*((((samples-means)/SIGMA)**2)*valid).sum(1)
        else:
            out, motor_log = model(x), 0.
        values = out[:, N]
        logits = out[:, :N]+bias
        logp = torch.log_softmax(logits, 1)
        log_ratio = logp.gather(1, ids[:, None]).squeeze(1) + motor_log - old
        ratio = torch.exp(log_ratio)
        policy = -(torch.min(ratio*adv, ratio.clamp(.82, 1.18)*adv)*actor_weight).sum()
        critic = nn.functional.smooth_l1_loss(values, targets)
        entropy = -((logp.exp()*logp).sum(1)*actor_weight).sum()
        loss = policy + .6*critic - .012*entropy
        if moves:
            loss = loss + .002*(means.square()*valid).mean()
        if replay:
            replay_loss = nn.functional.cross_entropy(model(replay_x)[:, :N]+replay_prior,
                                                       replay_y, reduction="none")
            loss = loss + .035*(replay_loss*replay_w).mean()
        if demo is not None:
            # A small auxiliary loss. Match outcomes still drive PPO, even
            # when the observed opponent's tactics differ from Norm's.
            lesson_loss = demonstration_loss(model, demo)
            loss = loss + .045*(len(demo)/64.)*lesson_loss
        if transfer is not None:
            # Independent play provides verified tactical targets only.
            # Never reuse its control samples as the selector's own PPO data.
            loss = loss + .006*(len(transfer)/8.)*demonstration_loss(model, transfer)
        if contacts:
            # Train only the small ranking layer on this auxiliary task. PPO
            # still evaluates the sampled tactic by the actual match result.
            contact_loss = nn.functional.binary_cross_entropy_with_logits(
                model.touch(options).squeeze(1), outcomes)
            loss = loss + .04*contact_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), .75, error_if_nonfinite=True)
        opt.step()
    pressure_weight = actor_weight*pressure if pressure is not None else None
    return dict(loss=round(loss.item(), 6), entropy=round(entropy.item(), 6),
                valueLoss=round(critic.item(), 6), examples=len(ids), replayUsed=len(replay),
                pressureDecisions=int((pressure_weight > 0).sum().item()) if pressure is not None else 0,
                pressureShare=round(pressure_weight.sum().item(), 6) if pressure is not None else 0.,
                pressureNative=bool(pressure_paths and full_speed),
                executionSamples=active, executionRms=round(float(
                    ((means.detach().square()*valid).sum()/valid.sum().clamp_min(1)).sqrt().item()), 6)
                if moves else 0., clippedFraction=round(float(
                    (((ratio-1.).abs() > .18).float()*actor_weight).sum().item()), 5),
                contactExamples=len(contacts), discoverySamples=len(discoveries),
                contactLoss=round(contact_loss.item(), 5) if contacts else None,
                demonstrated=len(demo) if demo is not None else 0,
                demonstrationLoss=round(lesson_loss.item(), 5) if demo is not None else None)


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
