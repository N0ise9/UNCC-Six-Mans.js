"""Learn short action-conditioned trajectories for training and observation."""
from collections import deque
from copy import deepcopy
import math

import torch
from torch import nn
import torch.nn.functional as F

from league_branches import COPIES
from league_large_cpu import WIDTH
from league_planner import Planner
import league_impact
from league_planning_review import Review
from league_play_lessons import PlayLessons
from league_sequences import SequenceLessons
from league_skill_schedule import SkillSchedule
from league_world_data import HORIZONS, Samples
from league_ball_blend import Blender
from league_interactions import Interactions, WARMUP as INTERACTION_WARMUP


WINDOW = 64
WARMUP = 64
FULL = 256
COUNTERS = ("updates", "replaySamples", "simulationSamples", "trainingGroups", "transfers")


class Dynamics(nn.Module):
    """Roll a latent state forward from a short control sequence, then coast
    under the learned continuation. Both networks see identical initial states.
    """

    def __init__(self):
        super().__init__()
        self.scene = nn.Linear(WIDTH+97, 192)
        self.controls = nn.Sequential(nn.Linear(6*16, 128), nn.SiLU(), nn.Linear(128, 128))
        self.advance = nn.GRUCell(128, 192)
        self.time = nn.Parameter(torch.randn(len(HORIZONS), 128)*.1)
        self.read = nn.Sequential(nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 17))
        self.impact = league_impact.Impact()
        self.register_buffer("seconds", torch.tensor(HORIZONS).view(1, -1, 1))

    def forward(self, x, hidden, commands, *, trace=None):
        state = self.scene(torch.cat((hidden, x[:, :97]), 1)).tanh()
        # Unknown replay axes are distinct from observed neutral inputs.
        known = commands.isfinite()
        cmd = self.controls[1](self.controls[0](torch.cat((commands.nan_to_num(), known), -1).flatten(1)))
        action = self.controls[2](cmd)
        if trace is not None:
            trace.update(scene=state, cmd=cmd, action=action)
        states = []
        for i, token in enumerate(self.time.unbind()):
            signal = action+token if i == 0 else token.expand(len(x), -1)
            state = self.advance(signal, state)
            states.append(state)
        states = torch.stack(states, 1)
        decoded = self.read[1](self.read[0](states))
        y = self.read[2](decoded)
        if trace is not None:
            trace.update(states=states, decoded=decoded, read=y)
        correction = self.impact(x, states, action, trace)
        # Predict residuals around constant velocity in team-relative units.
        # Velocity changes, boost changes and contact probabilities are learned.
        t = self.seconds
        motion = torch.cat(((x[:, None, 3:6]+y[..., :3])*t, y[..., 3:7],
                            (x[:, None, 18:21]+y[..., 7:10]+correction[..., :3])*t,
                            y[..., 10:13]+correction[..., 3:]), -1)
        return motion, y[..., 13:]


def objective(output, batch, *, grouped=False):
    motion, scores = output
    y = batch.motion
    valid = y.isfinite()
    cost = F.smooth_l1_loss(motion, y.nan_to_num(), beta=.05, reduction="none")
    loss = cost.masked_fill(~valid, 0.).sum()/valid.sum().clamp_min(1)
    labels = batch.touch.flatten().long()
    contact = F.cross_entropy(scores.flatten(0, 1), labels, ignore_index=-1, reduction="sum")
    loss = loss+.08*contact/(labels >= 0).sum().clamp_min(1)
    if grouped:
        # Remove the common starting trajectory. Penalize getting the
        # differences between alternatives wrong even on fast, straight plays.
        def center(v):
            v = v.view(-1, COPIES, *v.shape[1:])
            return v-v.mean(1, keepdim=True)
        common = valid.view(-1, COPIES, *valid.shape[1:]).all(1, keepdim=True)
        delta = F.smooth_l1_loss(center(motion), center(y.nan_to_num()), beta=.025, reduction="none")
        loss = loss+delta.masked_fill(~common, 0.).sum()/(COPIES*common.sum()).clamp_min(1)
    return loss


def pair_score(predicted, batch):
    """At one second, assign two predicted paths to their actual endpoints.

    Only compare distinctly different outcomes within the same reset. Positive
    dot product means matching the paths costs less squared error than swapping.
    A state-only forecast is tied by construction.
    """
    actual = batch.motion[:, 1, 7:10].reshape(-1, COPIES, 3)*6000.
    guess = predicted[:, 1, 7:10].reshape_as(actual)*6000.
    commands = batch.actions.view(-1, COPIES, 6*8)
    i, j = torch.triu_indices(COPIES, COPIES, offset=1, device=actual.device)
    difference = actual[:, i]-actual[:, j]
    eligible = ((difference.norm(dim=-1) >= 100.) &
                ((commands[:, i]-commands[:, j]).abs() > 1e-5).any(-1))
    margin = ((guess[:, i]-guess[:, j])*difference).sum(-1)
    return eligible.sum(), ((margin.sign()+1.)*.5).masked_fill(~eligible, 0.).sum()


class Validation:
    """Roll up held-out sums by horizon. A cut invalidates only affected targets."""

    def __init__(self, rows=()):
        self.rows = deque(rows, maxlen=WINDOW)

    @torch.no_grad()
    def observe(self, outputs, batch, grouped):
        valid = batch.motion.isfinite().all(-1)
        known = batch.touch >= 0
        truth = F.one_hot(batch.touch.clamp_min(0).long(), 4)
        totals = [valid.sum(0), known.sum(0)]
        for motion, logits in outputs:
            error = (motion-batch.motion).masked_fill(~valid[..., None], 0.)
            brier = (logits.softmax(-1)-truth).square().sum(-1)
            totals.extend((error[..., 7:10].norm(dim=-1).sum(0)*6000.,
                           error[..., :3].norm(dim=-1).sum(0)*2300.,
                           brier.masked_fill(~known, 0.).sum(0)))
        scores = torch.stack(totals, 1).flatten()
        pairs = torch.stack(pair_score(outputs[0][0], batch)) if grouped else scores.new_zeros(2)
        row = torch.cat((scores, pairs)).tolist()
        if not all(map(math.isfinite, row)):
            raise FloatingPointError("Invalid held-out world predictions")
        self.rows.append(row)

    def result(self):
        if not self.rows:
            return None
        totals = [sum(column) for column in zip(*self.rows, strict=True)]
        horizons = []
        for i, t in enumerate(HORIZONS):
            n, k, ball, car, touch, ball0, car0, touch0 = totals[8*i:8*i+8]
            horizons.append(dict(ms=round(1000*t), samples=int(n), touches=int(k),
                                 ball=ball/n if n else None, car=car/n if n else None,
                                 ballBase=ball0/n if n else None, carBase=car0/n if n else None,
                                 touch=touch/k if k else None, touchBase=touch0/k if k else None))
        return dict(batches=len(self.rows), horizons=horizons,
                    pairs=int(totals[-2]), correct=totals[-1])


def _restore(models, optimizer, saved):
    """Migrate only the pre-impact layout. Keep both models' Adam moments by name."""
    weights, state = saved["models"], saved["optimizer"]
    if "impact" not in saved:
        expected = models.state_dict()
        legacy = {k for k in expected if ".impact." not in k}
        if set(weights) != legacy or len(state["param_groups"]) != 1:
            raise ValueError("Unrecognized legacy dynamics layout")
        weights = {**expected, **weights}
        group, = state["param_groups"]
        names = [i for i, (k, _) in enumerate(models.named_parameters()) if k in legacy]
        moved = dict(zip(group["params"], names, strict=True))
        state = dict(state, param_groups=[dict(group, params=list(range(len(list(models.parameters())))))],
                     state={moved[i]: value for i, value in state["state"].items()})
    models.load_state_dict(weights)
    optimizer.load_state_dict(state)


class World:
    """One action-conditioned model and an independently fitted control model."""

    def __init__(self, device, saved=None):
        # CPU initialization must not change replay shuffle or simulation draws.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(389321)
            model = Dynamics()
            self.models = nn.ModuleList((model, deepcopy(model))).to(device)
        self.optimizer = torch.optim.AdamW(self.models.parameters(), lr=.0005, weight_decay=.0001,
                                            fused=torch.device(device).type == "cuda")
        self.pending = None
        self.pending_interactions = None
        self.interactions = Interactions(device, saved and saved.get("interactions"))
        self.counts = dict.fromkeys(COUNTERS, 0)
        if saved is not None:
            if saved["version"] != 1 or set(saved["counts"]) != set(COUNTERS):
                raise ValueError("Incompatible world model checkpoint")
            _restore(self.models, self.optimizer, saved)
            self.counts.update(saved["counts"])
        self.blender = Blender(device, saved and saved.get("blender"))
        # The old windows measured a single model. Archive them once so the
        # first comparison of the new forecast contains only fresh results.
        migrating = saved is not None and "blender" not in saved
        unbounded = saved is not None and not migrating and not saved.get("boundedPaths")
        self.before_blend = saved.get("beforeBlend") if saved else None
        self.before_bounds = saved.get("beforeBounds") if saved else None
        archive = None
        if migrating or unbounded:
            archive = {k: saved.get(k) for k in ("replay", "alternatives", "impact")}
            if unbounded:
                self.before_bounds = archive
                archive["situations"] = list(self.blender.tests)
                self.blender.tests.clear()
            else:
                self.before_blend = archive
        current = saved if archive is None else None
        self.replay = Validation(current["replay"] if current else ())
        self.alternatives = Validation(current["alternatives"] if current else ())
        if saved and "previousShadow" in saved and "planner" not in saved:
            raise ValueError("Missing saved advisory model")
        self.planner = Planner(device, saved and saved.get("planner"))
        if archive is not None:
            archive["calibration"] = list(self.planner.calibration)
            self.planner.calibration.clear()
            if unbounded:
                archive["responses"] = list(self.planner.responses)
                self.planner.responses.clear()
        self.review = Review(saved and saved.get("review"))
        self.lessons = PlayLessons(saved and saved.get("lessons"))
        self.sequences = SequenceLessons(saved and saved.get("sequences"))
        self.adaptive = SkillSchedule(saved and saved.get("adaptive"))
        self.impact = league_impact.Tests(current.get("impact") if current else None)
        self.shadow = dict(version=1, origins=0, changed=0, won=0, lost=0, tied=0)
        # Old comparisons used the hand-written ranking. Keep those results
        # separately, so they cannot affect the learned planner's record.
        if saved:
            prior = saved.get("previousShadow") if "planner" in saved else saved.get("shadow")
            if prior is not None:
                self.record_shadow(prior)
        self.previous_shadow = self.shadow
        self.shadow = dict.fromkeys(self.previous_shadow, 0)
        self.shadow["version"] = 1
        if saved and "planner" in saved and "shadow" in saved:
            self.record_shadow(saved["shadow"])
        # Preserve the previous audit separately. Its scoreboard stopped
        # at demos, and it sampled no attacking or pre-shot replay starts.
        self.prior_review = saved.get("priorReview") if saved else None
        if saved and "review" in saved and "lessons" not in saved:
            self.prior_review = dict(review=self.review.state(), shadow=self.shadow.copy())
            self.review = Review()
            self.shadow = dict(version=1, origins=0, changed=0, won=0, lost=0, tied=0)

    def record_shadow(self, result):
        keys = ("origins", "changed", "won", "lost", "tied")
        if (result.get("version", 1) != 1 or
                any(type(result.get(k)) is not int or result[k] < 0 for k in keys) or
                result["changed"] > result["origins"] or
                result["changed"] != result["won"]+result["lost"]+result["tied"]):
            raise ValueError("Invalid shadow comparison counts")
        for key in keys:
            self.shadow[key] += result[key]

    def state(self):
        return dict(version=1, counts=dict(self.counts), models=self.models.state_dict(),
                    blender=self.blender.state(), beforeBlend=self.before_blend,
                    interactions=self.interactions.state(),
                    boundedPaths=True, beforeBounds=self.before_bounds,
                    optimizer=self.optimizer.state_dict(), replay=list(self.replay.rows),
                    alternatives=list(self.alternatives.rows), shadow=dict(self.shadow),
                    previousShadow=dict(self.previous_shadow), planner=self.planner.state(),
                    review=self.review.state(), impact=self.impact.state(),
                    priorReview=self.prior_review, lessons=self.lessons.counts.copy(),
                    sequences=self.sequences.counts.copy(), adaptive=self.adaptive.state())

    def report(self):
        return dict(version=1, **self.counts, replay=self.replay.result(),
                    ballForecast=self.blender.report(), interactions=self.interactions.report(),
                    alternatives=self.alternatives.result(), shadow=dict(self.shadow),
                    previousShadow=dict(self.previous_shadow), planner=self.planner.report(),
                    review=self.review.state(), impact=self.impact.report(), lessons=self.lessons.counts.copy(),
                    sequences=self.sequences.report(), adaptive=self.adaptive.report())

    @staticmethod
    def embedding(student, batch):
        # Neither the command sequence nor any future state is visible to
        # the driver. Control labels are applied only during training.
        return student.model(batch.x, batch.past)[1]

    def _raw(self, hidden, batch, events):
        outputs = []
        for model, commands in zip(self.models, (batch.actions, torch.zeros_like(batch.actions)), strict=True):
            trace = {}
            outputs.append(model(batch.x, hidden, commands, trace=trace))
            events.append(trace["contact"])
        return tuple(outputs)

    def _blend(self, x, hidden, commands, action, base, contact, *, trace=None, train=False,
               other=None, audit=None, prior_only=False):
        if other is None and self.planner.forecast_updates:
            with torch.no_grad():
                other = self.planner.model.cars(x, hidden, commands)[:2]
        motion = self.blender.combine(x, action[0], base[0], contact, other, trace=trace, train=train)
        output = motion, action[1]
        # Fit to full errors even outside the arena. Evaluation and planning
        # share the physically bounded path of each predictor.
        if train:
            return output
        prior, logits = self.blender.project(x, output)
        if prior_only or not self.interactions.updates:
            return prior, logits
        refined, result = self.interactions.model(x, hidden, commands, prior, other,
                                                  trace=trace, updates=self.interactions.updates)
        if audit is not None:
            audit.update(prior=prior, output=refined, result=result)
        return refined, logits

    def forecast(self, x, hidden, commands, *, trace=None, other=None):
        """Same ball estimate for proposals, matched planner fitting and Brain."""
        trace = {} if trace is None else trace
        action = self.models[0](x, hidden, commands, trace=trace)
        base = self.models[1](x, hidden, torch.zeros_like(commands))
        return self._blend(x, hidden, commands, action, base, trace["contact"], trace=trace, other=other)

    def predict(self, hidden, batch, events=None):
        if events is None:
            events = []
        action, base = self._raw(hidden, batch, events)
        mixed = self._blend(batch.x, hidden, batch.actions, action, base, events[0])
        return mixed, self.blender.project(batch.x, base)

    @torch.no_grad()
    def validate(self, student, batch, *, grouped=False, cars=None, impact=None, rebound=None,
                 interactions=None):
        if len(batch.x):
            hidden = self.embedding(student, batch)
            events = []
            action, base = self._raw(hidden, batch, events)
            audit = {}
            mixed = self._blend(batch.x, hidden, batch.actions, action, base, events[0], audit=audit)
            if interactions is not None and audit and not grouped:
                self.interactions.observe(batch, interactions, events[0], **audit)
            base = self.blender.project(batch.x, base)
            output = mixed, base
            if impact is not None and not grouped:
                self.impact.observe(batch, impact, output, events)
                if rebound is not None:
                    action = self.blender.project(batch.x, action)
                    self.blender.observe(batch, impact, rebound, mixed[0], action[0], base[0])
            (self.alternatives if grouped else self.replay).observe(output, batch, grouped)
            if self.planner.forecast_updates:
                self.planner.validate(batch, hidden, output[0], cars)

    @torch.no_grad()
    def validate_matched(self, student, batch, labels, copies):
        if len(batch.x):
            hidden = self.embedding(student, batch)
            events = []
            output = self.predict(hidden, batch, events)
            # The reactive driver's later prefix commands were not known at
            # the decision. Test only the seven precommitted alternatives.
            impacts = labels["impact"].clone()
            impacts[::copies, :, 0] = -1
            self.impact.observe(batch, impacts, output, events, matched=True)
            self.planner.validate_responses(batch, hidden, labels["cars"], copies=copies)

    @torch.enable_grad()
    def learn(self, student, batch, *, simulation=False, grouped=False, cars=None, forecast_only=False,
              impact=None, rebound=None, interactions=None):
        if not len(batch.x):
            return
        if grouped and (not simulation or len(batch.x) % COPIES):
            raise ValueError("Expected complete alternative groups")
        with torch.no_grad():
            usable = batch.motion.isfinite().any((1, 2)) | (batch.touch >= 0).any(1)
            count = int(usable.sum())
            if not count:
                return
            hidden = self.embedding(student, batch)
        self.optimizer.zero_grad(set_to_none=True)
        events = []
        outputs = self._raw(hidden, batch, events)
        # Fit the mixture to the experts' pre-update errors. Never allow
        # the action path to train the independent no-command comparison.
        action = tuple(v.detach() for v in outputs[0])
        other = None
        if self.planner.forecast_updates:
            with torch.no_grad():
                other = self.planner.model.cars(batch.x, hidden, batch.actions)[:2]
        mixed = self._blend(batch.x, hidden, batch.actions, action, outputs[1], events[0],
                            train=True, other=other)
        self.blender.learn(mixed[0], batch.motion, grouped)
        with torch.no_grad():
            mixed = self.blender.project(batch.x, mixed)
        refined = self.interactions.learn(batch, hidden, mixed[0], other, interactions)
        mixed = refined, mixed[1]
        losses = [objective(out, batch, grouped=grouped) for out in outputs]
        if impact is not None:
            losses.extend(league_impact.loss(event, out[0], batch.motion, impact, grouped)
                          for event, out in zip(events, outputs, strict=True))
        sum(losses).backward()
        # Clip each separately so neither expert changes the other's updates.
        for model in self.models:
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.planner.learn(batch, hidden, mixed, cars, imitate=not forecast_only,
                           grouped=grouped, paired=forecast_only)
        self.counts["updates"] += 1
        self.counts["simulationSamples" if simulation else "replaySamples"] += count
        if grouped:
            self.counts["trainingGroups"] += int(usable.view(-1, COPIES).any(1).sum())
        # Forced alternatives can teach physics even when they lose. Preserve
        # the original rehearsal sample and never imitate an unscored choice.
        if forecast_only:
            return
        # Only a bounded training sample survives until the same game's
        # rehearsal. Keep all four members of every selected alternative.
        self.pending = Samples(*(v[:256].detach().clone() for v in batch)), grouped
        self.pending_interactions = interactions[:256].detach().clone() if interactions is not None else None

    def supervision(self, student):
        """Teach the driver through a small auxiliary loss on the real outcome.

        No predicted rewards or imagined goals enter PPO. The controller's
        normal rehearsal update clips the combined gradient and uses its usual
        learning rate. The model parameters stay frozen during this operation.
        """
        updates = self.counts["updates"]
        if self.pending is None or updates <= WARMUP:
            return None
        batch, grouped = self.pending
        hidden = self.embedding(student, batch)
        model = self.models[0]
        frozen = {k: v.detach() for k, v in model.named_parameters()}
        trace = {}
        action = torch.func.functional_call(model, frozen, (batch.x, hidden, batch.actions), {"trace": trace})
        with torch.no_grad():
            base = self.models[1](batch.x, hidden, torch.zeros_like(batch.actions))
            other = (self.planner.model.cars(batch.x, hidden, batch.actions)[:2]
                     if self.planner.forecast_updates else None)
        output = self._blend(batch.x, hidden, batch.actions, action, base, trace["contact"],
                             other=other, prior_only=True)
        weight = .1*min(1., (updates-WARMUP)/(FULL-WARMUP))
        loss = objective(output, batch, grouped=grouped)
        if self.pending_interactions is not None and self.interactions.updates > INTERACTION_WARMUP:
            ramp = min(1., (self.interactions.updates-INTERACTION_WARMUP)/FULL)
            loss = loss+.12*ramp*self.interactions.supervision(
                batch, hidden, output[0], other, self.pending_interactions)
        return weight*loss
