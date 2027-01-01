"""Replay learning and direct reinforcement for the large driver."""
import math
import warnings

import torch
from torch import nn
import torch.nn.functional as F

import league_imitation as imitation
import league_play_targets as play
import league_large_targets as sequence
import league_second_jump
from league_large_accuracy import LargeAccuracy
from league_design_lessons import Student, control_loss, joint_raw
from league_design_sim import Step, distribution, advantage
from league_execution import second_jump_choice, transition_loss
from league_fuel import DEMO
from match_freedom import _parameters, PRESSES


def initiation_loss(logits, x, previous, target):
    """Rank a fresh press above tempting waits on the same surface.

    Raising all scores for one button equally cannot improve its ranking.
    Ground takeoffs get their own comparison so easy airborne second jumps
    cannot stand in for them. Keep pre-landing slides in the airborne group.
    """
    floor = x[:, 11] > .5
    active = (x[:, 13] < .5) & (x[:, DEMO] < .5)
    usable = torch.stack((floor | (x[:, -9] > .5), x[:, 10] > 0, torch.ones_like(floor)), 1)
    ready = active[:, None] & usable & (previous == 0.) & (x[:, -12:-9] == 0.)
    groups = torch.stack((floor, ~floor), 1)[:, :, None] & ready[:, None, :]
    press = groups & (target[:, None, :] == 1.)
    wait = groups & (target[:, None, :] == 0.)

    # Log-mean-exp concentrates the comparison on the most confusable
    # waits without a pairwise matrix. Policy logits are bounded. Use FP32
    # and finite reductions even on empty CUDA graph warmups and short tails.
    score = logits.float()[:, None, :]
    count = wait.sum(0)
    negative = ((score.exp()*wait).sum(0)/count.clamp_min(1)).clamp_min(1e-12).log()
    contrast = F.softplus(.55 + negative - score)
    # At full batch size, taper groups with fewer than eight starts.
    # Never train a comparison without both a real start and a real wait.
    weight = (count > 0)/press.sum(0).clamp_min(8)
    rank = ((contrast*press).sum(0)*weight).sum()
    # Ordering alone permits both scores to stay below the press threshold.
    # Give real starts a small margin above it. This stops at ~56% and
    # supplements the ordinary loss on waits, releases and holds. A second
    # jump already has a strong signal and gets no extra upward pressure.
    shortfall = ((.25-score).relu()*press).sum(0)*weight
    return (.0125*rank + .006*shortfall[0, 0] + .0125*shortfall[:, 1].sum()
            + .020*shortfall[:, 2].sum())


class Reference(nn.Module):
    """Frozen previous design, used only where a recorded control agrees."""
    def __init__(self, state, device):
        from league_design import Policy
        super().__init__()
        self.driver = Policy("residual")
        self.driver.load_state_dict(state)
        self.driver.requires_grad_(False).eval().to(device)
        self.bias_offset = torch.as_tensor(PRESSES, device=device)

    def forward(self, x):
        return self.driver(x, x.new_zeros(len(x), 6, 32))[0]


class LargeStudent(Student):
    batch_size = 2048

    def __init__(self, device, saved=None):
        super().__init__("large", device)
        # Jump, boost, powerslide. Keep these on device outside CUDA capture.
        self.start_weight = self.bias.new_tensor([2., 4., 3.])
        self.stop_weight = self.bias.new_tensor([2., 3., 2.])
        self.replay_scale = 1.
        self.validation = LargeAccuracy(saved["metrics"] if saved else ())
        self.ppo_graph = None
        if not saved:
            self.ppo.param_groups[0]["lr"] = .000004
        else:
            self._restore(saved)

    def _restore(self, saved):
        weights = saved["model"]
        # Only accept complete generations. Missing individual memory tensors
        # in a v3 checkpoint must never silently reset a learned branch.
        names = tuple(name for name, _ in self.model.named_parameters())
        planner = ("plan.weight", "plan.bias", "feedback.weight")
        memory = tuple(k for k in names if k.startswith("memory"))
        additions = ()
        for keys, label in ((planner, "planning"), (memory, "memory")):
            if all(k not in weights for k in keys):
                additions += keys
            elif additions or any(k not in weights for k in keys):
                raise ValueError(f"Incomplete {label} weights")
        if additions:
            old = len(names)-len(additions)
            if names[old:] != additions:
                raise ValueError("Unexpected controller parameter order")
            if planner[0] in additions:
                nn.init.zeros_(self.model.feedback.weight)
            current = self.model.state_dict()
            weights = dict(weights, **{k: current[k] for k in additions})
        self.model.load_state_dict(weights)
        self.aux.load_state_dict(saved["aux"])
        for key, optimizer in (("optimizer", self.optimizer), ("ppo", self.ppo)):
            state = saved[key]
            if additions:
                group, = state["param_groups"]
                ids = group["params"]
                if ids != list(range(old+(2 if key == "optimizer" else 0))):
                    raise ValueError("Invalid legacy optimizer layout")
                # Existing moment tensors retain their IDs, including the
                # auxiliary head. New tensors start at their own Adam step 0.
                new = list(range(len(ids), len(ids)+len(additions)))
                state = dict(state, param_groups=[dict(group, params=ids[:old]+new+ids[old:])])
            optimizer.load_state_dict(state)

    def build(self, name):
        from league_large import Policy
        policy = Policy()
        width = imitation.FORECAST + play.WIDTH + sequence.WIDTH
        return policy, nn.Linear(policy.width, width)

    def rate(self, examples):
        # Ease in on a fresh trunk. Decay imitation after the initial motor
        # lessons to leave room for independent, on-policy improvements.
        warm = min(1., .1+.9*examples/1_000_000)
        return self.replay_scale*warm*max(.000006, .00012*(8_000_000/max(examples, 8_000_000))**.7)

    def button_weights(self, x, previous, target):
        """Emphasize real transitions only when the presented prior agrees.

        Ordinary replay augmentation preserves buttons. A missing or
        disputed prior still cannot teach a transition. At a midpoint
        the immediate command supersedes the main tick's copy.
        """
        aligned = x[:, -12:-9] == previous
        start = aligned & (previous == 0.) & (target == 1.)
        # A ready dodge is a choice between waiting and spending it. Keep
        # equal likelihood weights here, while still emphasizing takeoffs.
        start[:, 0] &= ~second_jump_choice(x)
        stop = aligned & (previous == 1.) & (target == 0.)
        return torch.where(start, self.start_weight, torch.where(stop, self.stop_weight, 1.))

    def objective(self, data, teacher, guide, *, rehearsal=False):
        x, h, y, z, labels = data
        raw, hidden, intent = self.model(x, h, planning=True)
        buttons = torch.where(y[:, 5:].isfinite(), y[:, 5:],
                              (_parameters(raw, torch.tanh)[2]+self.bias >= 0).float())
        raw = joint_raw(self.model, hidden, raw, buttons)
        terms = control_loss(raw, y, self.bias)
        # Give verified decisive maneuvers more voice than coasting. The
        # direction still has to match, and missing axes never earn credit.
        air = y[:, 2:5].nan_to_num().abs().square()
        stick = (terms[:, 2:5]*(1.+1.5*air)).sum(1)
        boundary = play.LABELS+play.WIDTH+sequence.WIDTH
        planning = 0.
        execution = 0.
        initiation = 0.
        second = 0.
        measured = None
        if labels.shape[1] > boundary:
            import league_intent
            targets, previous = labels[:, boundary:].split((league_intent.WIDTH, 3), 1)
            planning = league_intent.objective(intent, targets)
            buttons_loss = (terms[:, 5:]*self.button_weights(x, previous, y[:, 5:])).sum(1)
            execution = transition_loss(raw, self.bias, x[:, -12:-9], y[:, 5:], previous, state=x)
            logits = _parameters(raw, torch.tanh)[2]+self.bias
            initiation = initiation_loss(logits, x, previous, y[:, 5:])
            # Coach the stick that would accompany a press with the driver's
            # own other buttons, even when it missed that press. The normal
            # supervision for all other actions remains teacher-conditioned.
            choices = logits >= 0.
            choices[:, 0] = True
            pressed = joint_raw(self.model, hidden, raw, choices)
            axes = _parameters(pressed, torch.tanh)[0][:, 2:5]
            second, measured = league_second_jump.objective(x, previous[:, 0], y, logits[:, 0], axes)
            # The same dodge can be made with yaw, roll, or both. Do not
            # teach a fictitious exact yaw/roll split from the unit heading.
            stick = stick.masked_fill(measured, 0.)
        else:
            buttons_loss = terms[:, 5:].sum(1)
        controls = terms[:, :2].sum(1)+.4*stick+.65*buttons_loss+.35*execution
        priority = labels[:, play.PRIORITY]
        loss = controls*(.6+.4*priority/priority.mean().clamp_min(.01))
        if teacher is not None:
            mean, _, shift = _parameters(raw, torch.tanh)
            output = torch.cat((mean, (shift+self.bias).sigmoid()), 1)
            distance = (teacher-y).abs()
            trust = distance < .2
            if measured is not None:
                trust[:, 2:5] &= ~measured[:, None]
            if rehearsal:
                trust = trust & (distance < (output.detach()-y).abs())
            loss += guide*((output-teacher).square()*trust).sum(1)
        future, tactical, plan = self.aux(hidden).split((imitation.FORECAST, play.WIDTH, sequence.WIDTH), 1)
        motion = F.smooth_l1_loss(future, z.nan_to_num(), beta=.2, reduction="none")*z.isfinite()
        anticipate = play.objective(tactical, labels[:, play.LABELS:play.LABELS+play.WIDTH])
        actions = sequence.objective(plan, labels[:, boundary-sequence.WIDTH:boundary])
        return (loss+.25*motion.mean(1)+.08*anticipate+.35*actions+.55*planning).mean()+initiation+second


def _objective(student, x, mid, past, a, b, refined, old, advantage, returns):
    model, prior = student.model, student.bias
    _, main, value = distribution(model, prior, x, past, a)
    _, second, _ = distribution(model, prior, mid, past, b)
    log_ratio = main + second*refined - old
    ratio = log_ratio.clamp(-10, 10).exp()
    divergence = (ratio-1.-log_ratio).mean().detach()
    loss = -torch.minimum(advantage*ratio, advantage*ratio.clamp(.82, 1.18)).mean()
    return loss+.5*F.smooth_l1_loss(value, returns), divergence


class _PPOGraph:
    """Record only the likelihood and gradient. Adam always waits for approval."""

    @classmethod
    def create(cls, student, rows):
        device = rows[0].device
        if torch.cuda.mem_get_info(device)[0] < 2*2**30:
            return False
        try:
            return cls(student, rows)
        except (RuntimeError, MemoryError, NotImplementedError) as exc:
            warnings.warn(f"Large PPO using ordinary gradients after capture failed: {exc}")
            return False

    def __init__(self, student, rows):
        self.batch = tuple(torch.zeros_like(v[:student.batch_size]) for v in rows)
        self.params = tuple(student.model.parameters())
        self.bias = student.bias
        self.owner = torch.cuda.current_stream(self.bias.device)
        stream = torch.cuda.Stream(self.bias.device)
        stream.wait_stream(self.owner)
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._record(student)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self._record(student)
                # Eager tails and imitation replace .grad on these same weights.
                self.gradients = [p.grad for p in self.params]
        finally:
            self.owner.wait_stream(stream)
            student.ppo.zero_grad(set_to_none=True)

    def _record(self, student):
        student.ppo.zero_grad(set_to_none=True)
        loss, divergence = _objective(student, *self.batch)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.params, .5)
        self.status = torch.stack((divergence, loss.detach(), norm))

    def compatible(self, student, rows):
        return (self.owner == torch.cuda.current_stream(rows[0].device)
                and self.bias is student.bias
                and all(a is b for a, b in zip(self.params, student.model.parameters(), strict=True))
                and all(out.shape == (student.batch_size, *v.shape[1:]) and out.dtype == v.dtype
                        for out, v in zip(self.batch, rows, strict=True)))

    def compute(self, rows, index):
        with torch.no_grad():
            for v, out in zip(rows, self.batch, strict=True):
                torch.index_select(v, 0, index, out=out)
        self.graph.replay()
        return self.status.tolist()

    def step(self, student):
        for parameter, grad in zip(self.params, self.gradients, strict=True):
            parameter.grad = grad
        student.ppo.step()


def reinforce(student, rollout, bootstrap, *, adjustment=None, competitive=None):
    """Keep real optimization counts separate from the number of available decisions."""
    student.check_fit()
    with torch.no_grad():
        a = advantage(rollout, bootstrap, gamma=.996, trace=.98)
        data = Step(*(torch.cat(v) for v in zip(*rollout, strict=True)))
        eligible = data.active
        if competitive is not None:
            if (competitive.shape != bootstrap.shape or competitive.dtype != torch.bool
                    or competitive.device != bootstrap.device):
                raise ValueError("Mismatched competitive roster")
            # A seat keeps its policy across the entire rollout. The
            # deterministic side never supplies a PPO ratio or a baseline
            # for advantage normalization, even on the half-step.
            eligible = eligible & ~competitive.repeat(len(rollout))
        ids = eligible.nonzero().flatten()
        if len(ids) < 2:
            return 0, 0, 0
        returns = a + data.value
        if adjustment is not None:
            if adjustment.shape != a.shape or adjustment.device != a.device:
                raise ValueError("Mismatched alternative decisions")
            # Only the policy compares alternative executions. The critic,
            # reward ledger and match evaluations keep the real returns.
            a = a+adjustment
        a = (a-a[ids].mean())/a[ids].std().clamp_min(.001)
    rows = data.x, data.mid, data.past, data.a, data.b, data.refined, data.old, a, returns
    graph = None
    if student.capture and ids.is_cuda and len(ids) >= student.batch_size:
        if student.ppo_graph is None:
            student.ppo_graph = _PPOGraph.create(student, rows)
        graph = student.ppo_graph
        if graph and not graph.compatible(student, rows):
            graph = None
    optimized = steps = 0
    for _ in range(2):
        for index in ids[torch.randperm(len(ids), device=ids.device)].split(student.batch_size):
            captured = graph and len(index) == student.batch_size
            if captured:
                divergence, cost, norm = graph.compute(rows, index)
            else:
                loss, divergence = _objective(student, *(v[index] for v in rows))
            if not math.isfinite(divergence):
                raise FloatingPointError("Nonfinite large driver likelihood")
            if divergence > .04:
                if not steps:
                    raise ValueError("First PPO action differs from simulated policy")
                return len(ids), optimized, steps
            if captured:
                if not math.isfinite(cost) or not math.isfinite(norm):
                    raise FloatingPointError("Nonfinite large driver PPO gradient")
                graph.step(student)
            else:
                student.reinforce(loss)
            optimized += len(index)
            steps += 1
    return len(ids), optimized, steps
