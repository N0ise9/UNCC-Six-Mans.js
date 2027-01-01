"""Persistent regulation games for the large policy, plus replay handovers."""
from types import SimpleNamespace
from functools import partial
from time import monotonic
import warnings

import torch

import gpu_observations as obs
from gpu_fields import Fields
from gpu_match import Clock, HZ, SECONDS
from league_brain import MatchFeed
import league_memory
import league_execution as execution
import league_decision_review as review
import league_launch
from league_design_sim import Practice, Step, distribution, settle_demos, starts
from league_large_lessons import reinforce
from league_sequences import TICKS
from league_precision import device_midpoint
from league_rewards import Reward
import league_reward_diagnostics as diagnostics
from league_senses import DeviceSenses
import league_branches as branches
import league_planning_starts
import league_shadow
import league_shadow_check
import league_world_data


SEATS = 192
HANDOVER = 4
GROUP = 3


def branch_sources(info, device):
    """Couple corresponding cars during exploration and then during follow-up."""
    cars = info.mode*2
    if not info.actors or any(not 0 <= seat < cars for seat in info.actors):
        raise ValueError("Expected one focal car per replay group")
    # Order is origin, copy, seat. Corresponding cars in other origins
    # remain independent. Only the selected driver draws fresh alternatives.
    explore, follow = [], []
    for group, actor in enumerate(info.actors):
        base = group*branches.COPIES*cars
        for copy in range(branches.COPIES):
            for seat in range(cars):
                explore.append(base+seat+(copy*cars if seat == actor else 0))
                follow.append(base+seat)
    return torch.tensor([explore, follow], device=device, dtype=torch.long)


def block(replays, pending):
    """Each 21 replays yield seven full batches and up to six practice sets."""
    # Start special practice on the first allocation of a new group. Use
    # the other two for imitation and regulation without stacking rollouts.
    if pending != 0:
        return None
    return ("alternatives", "targeted", "alternatives", None,
            "alternatives", "targeted", "alternatives")[(replays//GROUP) % 7]


def schedule(pending, regulation, handover):
    """One 192-seat allowance per replay without an actual handover."""
    if handover:
        return 0, pending
    if pending+1 < GROUP:
        return None, pending+1
    return 1+regulation%3, 0


class Regulation:
    """A fixed number of concurrent fields. Clock and history cross PPO windows."""
    def __init__(self, size, student, seed, seats=SEATS, capture=True):
        if seats % (2*size):
            raise ValueError("Training seats must form complete teams")
        self.size, self.student, self.seed = size, student, seed
        self.graph = None
        f = self.f = Fields(seats//(2*size), size, seed)
        try:
            self.timer = Clock(f)
            self.context = obs.History(f.cars)
            self.extra = DeviceSenses(f.cars)
            self.reward = Reward(f)
            self.reward_tally = diagnostics.buffer(f.ball)
            self.previous = f.ball.new_zeros(f.n, f.c, 8)
            self.history = f.ball.new_zeros(seats, *student.model.history_shape)
            self.exploring, lineup = execution.lineups(f.n, size, f.device)
            self.competitive = lineup.flatten()
            self.sides = lineup[:, ::size]
            reference = getattr(student, "launch_reference", None)
            self.launch = league_launch.Launch(*reference, self.sides, size, mirror=True) if reference else None
            self.comparison = self.history.new_zeros(4, dtype=torch.long)
            self.opening = obs.spawn_role(f.cars)
            self.constants = obs._constants(f.device, f.c)
            self.x = self.observe()
            self.totals = f.ball.new_zeros(7, dtype=torch.int64)
            if capture:
                # Dry runs never enter saved scores, credit, exploration draws
                # or gradients. Graph replays draw new samples from the real RNG.
                with torch.random.fork_rng(devices=[f.device]):
                    self.step()
                    self.step()
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph, stream=f.stream):
                        self.output = self.step()
            self.restart()
        except Exception:
            self.close()
            raise

    def observe(self, forecast=None):
        f, t = self.f, self.timer
        x = obs.observe(f.cars, f.ball, f.pads, self.previous, scores=f.scores,
                        remaining=t.left/HZ, touched=f.touched, kickoff=t.kickoff,
                        opening=self.opening, history=self.context, forecast=forecast)
        self.extra.write(x, f.cars, f.ball)
        return x

    def restart(self):
        f, t = self.f, self.timer
        t.seeds.copy_(torch.arange(f.n, device=f.device)+self.seed)
        all_fields = torch.ones_like(t.kickoff)
        f.reset(all_fields.byte()*2, t.seeds)
        t.left.fill_(SECONDS*HZ)
        t.kickoff.fill_(True)
        t.last_ball.copy_(f.ball)
        for v in (t.wait, t.paused, t.air, t.extra, t.overtime, t.scores,
                  self.previous, self.history, self.totals, self.comparison, self.reward_tally):
            v.zero_()
        self.reward.reset()
        if self.launch is not None:
            self.launch.reset()
        self.context.reset(all_fields)
        self.context.cursor.zero_()
        self.extra.reset(all_fields)
        self.opening.copy_(obs.spawn_role(f.cars))
        self.x.copy_(self.observe())

    def step(self):
        f, t = self.f, self.timer
        x, h = self.x.clone(), self.history.clone()
        alive = ~f.cars[..., 18].bool()
        def sample(observation):
            return distribution(self.student.model, self.student.bias, observation.flatten(0, 1), h,
                                competitive=self.competitive)
        a, first, value = sample(x)
        controls = a.view(f.n, f.c, 8).clamp(-1, 1)
        if self.launch is not None:
            controls, assisted = self.launch.command(x, self.opening, controls)
            a = torch.where(assisted.flatten()[:, None], controls.flatten(0, 1), a)
        f.half_step(controls, False)
        dodged = f.events[..., 4].bool()
        refined = alive & ~f.cars[..., 18].bool() & (f.scores == t.scores).all(-1, keepdim=True)
        if self.launch is not None:
            refined &= ~assisted
        mid = device_midpoint(x, f, controls, self.constants[0])
        b, second, _ = sample(mid)
        final = self.final = torch.where(refined[..., None], b.view_as(controls).clamp(-1, 1), controls)
        f.half_step(final, True)
        late = f.events[..., 4].bool() & ~dodged
        used = torch.cat((torch.where(late[..., None], final[..., :5], controls[..., :5]),
                          torch.maximum(controls[..., 5:], final[..., 5:])), -1)
        delta, winner, restart, done, events = t.advance(f)
        if self.launch is not None:
            taker = x[..., 13].bool() & (self.opening == 0) & self.launch.fields[:, None]
            self.launch_mark = torch.stack((assisted, assisted & f.touched.bool(),
                                           taker & ~assisted & f.touched.bool()), -1).flatten(0, 1)
            self.launch.advance(restart)
        self.totals.add_(events.sum(0).long())
        self.match_done, self.goal_delta = done, delta
        touches = f.touched.view(f.n, 2, self.size).sum(-1)
        self.comparison.add_(execution.comparison(self.sides, delta, touches))
        self.events, self.cars = f.events.clone(), f.cars.clone()
        post = SimpleNamespace(n=f.n, c=f.c, cars=self.cars, ball=f.ball.clone(),
                               touched=f.touched.clone(), events=self.events,
                               touch_tick=f.touch_tick.clone() if f.touch_tick is not None else None)
        scoreboard = f.scores.clone()
        f.reset(restart.byte()+done.byte(), t.seeds)
        earned = self.reward.step(post, delta, winner, restart, t.kickoff, x, used,
                                  late_pitch=final[..., 2], first_dodge=dodged, next_fields=f,
                                  boost_commands=(controls, final, mid), scoreboard=scoreboard)
        diagnostics.tally(self.reward_tally, self.reward.credits,
                          alive & ~self.competitive.view_as(alive), self.reward.blocked)
        self.mark = execution.evidence(post, self.reward.credits, restart)
        self.context.reset(restart)
        self.extra.reset(restart)
        self.opening.copy_(torch.where(restart[:, None], obs.spawn_role(f.cars), self.opening))
        # A goal changes the scene but the same match carries on. A demo or
        # full time ends the credit chain for that car.
        lost = self.cars[..., 18].bool()
        clear = restart[:, None] | lost | ~alive
        self.previous.copy_(final)
        self.previous[..., 0].copy_(f.pedal)
        self.previous.masked_fill_(clear[..., None], 0.)
        self.history.copy_(league_memory.advance(
            h, x.flatten(0, 1), clear.flatten(),
            done=done[:, None].expand_as(alive).flatten(), active=alive.flatten()))
        # The reward has already projected the post-reset fields at the
        # driver's exact sampling times, including the next kickoff on a goal.
        self.x.copy_(self.observe(self.reward.attack.forecast))
        refined = refined.flatten()
        return Step(x.flatten(0, 1), mid.flatten(0, 1), h, a, b, first+second*refined,
                    value, earned.flatten(), alive.flatten(), refined, (lost | done[:, None]).flatten())

    @torch.no_grad()
    def play(self, ticks, trace):
        self.reward_tally.zero_()
        self.score_events = []
        rows, cuts, scores, settlements = [], [], [], []
        totals = self.totals.clone()
        before = self.comparison.clone()
        self.marks = []
        self.launch_marks = []
        for _ in range(ticks):
            if trace:
                i = trace.field
                trace.states.append(torch.cat((self.f.scores[i], self.f.ball[i], self.f.cars[i].flatten())))
                trace.overtime.append(self.timer.overtime[i].clone())
            if self.graph is None:
                row = self.step()
            else:
                self.graph.replay()
                row = Step(*(v.clone() for v in self.output))
            self.marks.append(self.mark.clone())
            self.score_events.append(self.goal_delta[:, 0]-self.goal_delta[:, 1])
            if self.launch is not None:
                self.launch_marks.append(self.launch_mark.clone())
            settlements.append(self.reward.settlement.clone())
            if trace:
                trace.after(self, self.reward, self.final)
                cuts.append(self.match_done[i].clone())
                # Frame scores are pre-action. Preserve the final result
                # even when a winning goal reset the scoreboard this tick.
                scores.append(trace.states[-1][:2]+self.goal_delta[i])
            rows.append(row)
        bootstrap = self.student.model(self.x.flatten(0, 1), self.history)[0][:, -1]
        if trace:
            ends = torch.stack(cuts).nonzero()
            # Only a true match end can truncate the displayed window.
            # All later actions still contribute to the training rollout.
            n = int(ends[0, 0])+1 if len(ends) else ticks
            trace.match.update(done=bool(len(ends)), score=scores[n-1].int().tolist())
            if trace.recording:
                trace.end = n if len(ends) else None
                trace.final_score = scores[-1].int().tolist()
            trace.publish(self.student, rows if trace.recording else rows[:n])
        self.reward_sample = self.reward_tally.tolist()
        self.outcomes = dict(zip(("competitiveGoals", "explorationGoals", "competitiveTouches",
                                  "explorationTouches"), (self.comparison-before).tolist(), strict=True))
        return settle_demos(rows, settlements), bootstrap, (self.totals-totals).tolist()

    def close(self):
        self.graph = self.output = None
        self.f.__exit__(None, None, None)


class LeaguePractice:
    def __init__(self, recording_folder=None):
        self.pool, self.stream, self.handovers = {}, None, Practice()
        self.feed = MatchFeed(recording_folder)

    def approved_launches(self, student, cleared):
        if not hasattr(student, "launch_reference"):
            return
        student.launch_reference = student.launch_reference[0], cleared
        for game in self.pool.values():
            if game.launch is not None:
                game.launch.set_allowed(cleared)

    def close(self):
        self.feed.close()
        self.handovers.close()
        for game in self.pool.values():
            game.close()
        self.pool.clear()

    @torch.no_grad()
    def regulation(self, student, mode, seed, scene, viewer):
        caller = torch.cuda.current_stream()
        if self.stream is None:
            self.stream = torch.cuda.Stream()
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            try:
                if mode not in self.pool:
                    try:
                        self.pool[mode] = Regulation(mode, student, seed, seats=SEATS*GROUP)
                    except (RuntimeError, NotImplementedError, MemoryError) as exc:
                        warnings.warn(f"Running ordinary GPU self-play after capture failed: {exc}")
                        self.pool[mode] = Regulation(mode, student, seed, seats=SEATS*GROUP, capture=False)
                game = self.pool[mode]
                # Keep the recording on an existing deterministic-vs-deterministic
                # field. The exploratory fields and their PPO masks are untouched.
                arena = game.f.n-1 if game.exploring < game.f.n else None
                trace = self.feed.select(viewer, mode, game.timer, scene, competitive_arena=arena)
                result = game.play(TICKS, trace)
                if trace:
                    self.feed.advance(trace)
                return result
            finally:
                self.stream.synchronize()

    @torch.no_grad()
    def validate_world(self, student, probe, world, seed):
        if probe.prepared is None:
            return
        initial, info = probe.prepared
        prior, previous = probe.seats()
        device = student.bias.device
        # Observe the full four seconds on the held-out starts. The separate
        # eight-way reward comparison below retains its two-second window.
        with torch.random.fork_rng(devices=[device]), torch.cuda.device(device):
            torch.cuda.manual_seed(seed)
            scores, labels = [], {}
            rows, _ = self.handovers.play({"large": student}, info.mode, initial, seed, 4*HZ+1,
                                          prior=prior, previous=previous, sources=branch_sources(info, device),
                                          scores=scores)
            data = league_world_data.sim(rows, info.mode, info, capture=labels, goals=scores)
            world.validate(student, data, grouped=True, cars=labels["cars"], tactics=labels["tactics"])
            del rows
            if world.planner.ready:
                self._audit(student, world, probe, seed)

    def _audit(self, student, world, probe, seed):
        def observe(rows, keep, mode, actors):
            info = SimpleNamespace(mode=mode, actors=actors)
            data, labels = self._matched(rows, keep, info, league_shadow.PLAYS)
            world.validate_matched(student, data, labels, league_shadow.PLAYS)

        kinds, choice, totals, goals = league_shadow_check.evaluate_all(
            self.handovers, student, probe, seed, partial(league_shadow.rank, world),
            with_goals=True, observe=observe)
        world.record_shadow(world.review.assess(kinds, choice, totals, goals=goals))

    @staticmethod
    def _matched(rows, keep, info, copies, goals=None):
        # Preserve complete groups. Every seat starts in the same state and
        # drives reactively after the focal car's 200 ms intervention.
        labels = {}
        observed = league_world_data.sim(rows, info.mode, info, capture=labels, copies=copies, goals=goals)
        use = keep.repeat_interleave(copies).nonzero().flatten()
        data = league_world_data.Samples(*(t.index_select(0, use) for t in observed))
        return data, {k: t.index_select(0, use) for k, t in labels.items()}

    @torch.no_grad()
    def check_scenarios(self, student, world, index):
        device = student.bias.device
        seed = 3800061+index
        with torch.random.fork_rng(devices=[device]), torch.cuda.device(device):
            torch.cuda.manual_seed(seed)
            probe = league_planning_starts.build(1+index%3, seed, device, held_out=True)
            self._audit(student, world, probe, seed)

    @torch.no_grad()
    def train_scenarios(self, student, world, mode, seed):
        probe = league_planning_starts.build(mode, seed, student.bias.device, held_out=False)
        self._train_pairs(student, world, probe, seed)

    @torch.no_grad()
    def _train_pairs(self, student, world, probe, seed):
        capture = {}
        pairs = league_shadow_check.train_pairs(self.handovers, student, probe, seed,
                                                world.planner.propose, capture=capture, lessons=True)
        if pairs is None:
            return
        info = probe.prepared[1]
        # This rollout starts *after* the common setup. Preserve complete
        # four-way groups so a failed launch never contributes a partial label.
        keep = capture["keep"]
        data, labels = self._matched(capture["rows"], keep, info, branches.COPIES,
                                     goals=capture.get("score_events"))
        measured = world.lessons.collect(probe, capture, pairs)
        kinds = info.kinds if getattr(probe, "warmup", None) is not None else info.review_kinds
        trained = tuple(k for k, ok in zip(kinds, keep.tolist(), strict=True) if ok)
        world.planner.fit_pairs(world.forecast, measured, kinds=trained, mode=info.mode)
        world.learn(student, data, simulation=True, grouped=True, forecast_only=True, **labels)
        world.review.train(trained)

    def run(self, student, frames, seed, scene, regulation, pending, viewer=None, *, planning=None,
            handover=None, world=None):
        began = monotonic()
        initial = info = adjustment = game = None
        if planning is not None:
            kind = block(planning["replay"], pending)
            planning["replay"] += 1
            if kind:
                prepared = handover.prepared if handover is not None else branches.prepare(
                    frames, seed, student.bias.device, targeted=kind == "targeted", focus=planning["focus"],
                    defense=True)
                if prepared is None:
                    planning["unavailable"] += 1
                else:
                    initial, info = prepared
        elif scene % HANDOVER == HANDOVER-1:
            initial = starts(frames, 64, seed, student.bias.device)
        mode, pending = schedule(pending, regulation, planning is None and initial is not None)
        if mode is None and initial is None:
            return None, {}, 0., pending
        if mode:
            rows, bootstrap, events = self.regulation(student, mode, seed, regulation, viewer)
            game = self.pool[mode]
            scores = game.score_events
            stats = dict(regulation=1, touches=events[0], goals=events[1]+events[2],
                         finished=events[5], draws=events[6])
            if planning is not None:
                planning["regulation"] += 1
        else:
            mode = int(frames[0, 1])
            # Replay-start practice and short interventions must never
            # replace the ongoing regulation match in the Brain feed.
            prior, previous = handover.seats() if handover is not None else (None, None)
            sources = branch_sources(info, student.bias.device) if info is not None else None
            scores = [] if world is not None else None
            capture = {}
            if world is not None and info is not None and handover is not None:
                if handover.held_out is not False:
                    raise ValueError("Only training handovers may teach the driver")
                capture = dict(credits=[], trajectory={})
            rows, ends = self.handovers.play({"large": student}, mode, initial, seed, TICKS,
                                             prior=prior, sources=sources, previous=previous, scores=scores, **capture)
            if capture:
                world.sequences.collect(handover, rows, scores=scores, **capture)
                del capture
            bootstrap = ends["large"][1]
            stats = dict(handovers=1)
            if info is not None:
                adjustment, evidence = branches.analyze(rows, info)
                planning[kind] += 1
                for name, value in evidence.items():
                    planning[name] = planning.get(name, 0)+value
        # Use the same pre-PPO driver for every branch. Reuse the existing
        # fields, including their CUDA graphs, on one in three handovers.
        lesson = None
        if (info is not None and handover is not None and handover.held_out is False
                and planning[kind] % 3 == 0):
            lesson = review.compare(self.handovers, student, handover, rows, seed)
        samples, optimized, steps = reinforce(student, rows, bootstrap, adjustment=adjustment,
                                              competitive=game.competitive if game else None)
        if lesson is not None:
            stats.update(review.teach(student, lesson))
        if game:
            # Keep the playtime counter inclusive of all live seats. Optimizer
            # totals still report only the stochastic actions actually fitted.
            measured = int((torch.stack([r.active for r in rows]) & game.competitive).sum())
            samples += measured
            stats.update(game.outcomes, competitiveDecisions=measured)
            stats.update(execution.rehearse(student, rows, game.marks, game.competitive))
            if game.launch_marks:
                stats.update(league_launch.rehearse(student, rows, game.launch_marks))
        if world is not None:
            labels = {}
            data = league_world_data.sim(rows, mode, info, capture=labels, phase=regulation, goals=scores,
                                         competitive=game.competitive if game else None)
            world.learn(student, data, simulation=True, grouped=info is not None, **labels)
            # Only training handovers enter this path. The separate validation
            # probe is never used for training, replay buffers or model updates.
            if info is not None and handover is not None:
                self._train_pairs(student, world, handover, seed)
            elif planning is not None and initial is None:
                # A small independent batch per regulation window. Use the
                # existing mode rotation without replacing any full-game play.
                self.train_scenarios(student, world, mode, seed)
        torch.cuda.synchronize()
        return mode, dict(stats, decisions=samples, optimized=optimized, steps=steps), monotonic()-began, pending


class Handover:
    """Keep only selected pre-action windows as replay chunks pass through."""
    def __init__(self, frames, seed, device, kind, focus, *, held_out=None):
        self.held_out = held_out
        self.prepared = branches.prepare(frames, seed, device, targeted=kind == "targeted", focus=focus,
                                         defense=True)
        self.context = {}

    def collect(self, history, x, start):
        if self.prepared is None:
            return
        _, info = self.prepared
        width = 2*info.mode
        # The replay decoder and GPU reset both order blue seats before orange.
        for i in info.origins:
            index = i*width-start
            if 0 <= index < len(history):
                # The pre-action observation already resolves which earlier
                # command this seat can see, including refinement packets.
                seat = slice(index, index+width)
                self.context[i] = history[seat].clone(), x[seat, -17:-9].clone()

    def seats(self):
        _, info = self.prepared
        # Each alternative gets the same pre-action context for every car.
        histories, commands = zip(*(self.context[i] for i in info.origins), strict=True)
        prior = torch.stack(histories).repeat_interleave(branches.COPIES, dim=0)
        previous = torch.stack(commands).repeat_interleave(branches.COPIES, dim=0)
        return prior.flatten(0, 1), previous
