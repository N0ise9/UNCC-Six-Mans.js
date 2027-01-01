"""Rolling full matches and on-demand clips from the learner's GPU rollouts."""
from dataclasses import dataclass, field
from math import atan2, hypot
from time import time, time_ns

import numpy as np
import torch

from gpu_match import HZ, SECONDS
from gpu_observations import _constants, _flight
from match_brain import _activity, _attitude, _axes
from match_moves import Decision, STATE, center
from policy import save_snapshot


# RocketGPU's default CarConfig uses the published dimensions plus the
# collision margin of 2.5 units per full dimension. The offset is local.
GPU_HITBOX = (120.50738, 86.69941, 38.659073, 13.87566, 0., 20.754988)


def watch(home, generation, update, *, record=False):
    folder = home / "match"
    visible = False
    try:
        age = time_ns() - (folder / "brain-training-watch").stat().st_mtime_ns
        visible = 0 <= age < 12_000_000_000
    except OSError:
        pass
    if visible or record:
        viewer = Trace(folder, generation, update)
        viewer.previewing = visible
        return viewer


class Trace:
    def __init__(self, folder, generation, update):
        self.folder, self.base, self.update = folder, generation, update
        self.states = []

    def capture(self, game):
        # Enqueue on the simulation stream before physics, without a host
        # synchronization. Observations and executed controls are in the PPO buffer.
        field = game.viewer[0]
        f = game.f
        if len(self.states) < 180:
            self.states.append(torch.cat((f.scores[field], f.ball[field], f.cars[field].flatten())))

    @torch.no_grad()
    def packet(self, game, batch):
        _, side, seat = game.viewer
        size = game.size
        states = torch.stack(self.states)
        # Every decision has its own reward, including single-tick goals.
        take = slice(len(states))
        x = batch.x[take, seat]
        # Replay only deterministic layers, before the optimizer changes them.
        # Never resample, rerun physics or replay the move state machine.
        actor = game.actor
        h1 = actor.model[:2](x)
        h2 = actor.model[2:4](h1)
        output = actor.model[4](h2)
        axes, buttons = actor._distribution(output, jump=actor._jump_temperature(x),
                                             quiet=batch.quiet[take, seat])
        policy = torch.cat((axes.loc.clamp(-1, 1), buttons.probs), -1)
        path, valid, _ = _flight(states[:, 2:11], _constants(x.device, size*2)[5])
        # Never splice the following game onto the end of this one.
        done = batch.done[:, seat].nonzero()
        end = min(len(states), int(done[0, 0])+1) if done.numel() else len(states)
        def host(data):
            return data[:end].cpu().numpy()
        states, x, h1, h2, policy, path, valid = map(host, (states, x, h1, h2, policy, path, valid))
        value, reward, raw, moves, actions = (
            host(t[take, seat]) for t in (batch.value, batch.reward, batch.policy, batch.movements, batch.executed))
        credits = host(batch.credits[take, seat])
        # An input may change halfway through the decision. The simulator
        # can also keep firing after release or collect a pad while firing.
        # Use its actual pre-reset events rather than a fuel difference.
        boost = host(torch.stack((batch.mid_executed[take, seat, 6], batch.burn[take, seat],
                                  batch.pickup[take, seat], batch.boost_end[take, seat]), -1))
        return self._render(side, size, states, x, h1, h2, policy, path, valid,
                            value, reward, actions, credits, boost, raw, moves)

    def _render(self, side, size, states, x, h1, h2, policy, path, valid,
                value, reward, actions, credits, boost, raw=None, moves=None):
        frames = []
        me = getattr(self, "car", size*side)
        roster = (me, *(j for j in range(2*size) if j != me))
        for i, state in enumerate(states):
            cars = state[11:].reshape(-1, 19)
            def car(j):
                c = cars[j]
                return [j//size, *map(round, c[:3]), round(atan2(c[10], c[9]), 4), int(c[18])]

            p = policy[i].tolist()
            if raw is not None and not raw[i]:
                row = moves[i]
                features = np.concatenate((x[i, :STATE], row[1:12]))
                command, odds = center(Decision(features, row[12:26], True, row[26:]))
                p = _axes(command)+odds.tolist()
            y, act = x[i], actions[i]
            mid, burn, pickup, fuel = boost[i]
            last = int(valid[i].sum())-1
            route = [list(map(round, path[i, min(t, last), :3])) for t in range(6, last+6, 6)]
            frames.append(dict(tick=i, clock=round(float(y[29])*300, 2), score=state[:2].astype(int).tolist(),
                inputs=_activity(y), h1=_activity(h1[i]), h2=_activity(h2[i]),
                action=[*map(float, act[:5]), *map(int, act[5:])], policy=p,
                boost=dict(mid=int(mid), burn=bool(burn), pickup=round(float(pickup), 3),
                           end=round(float(fuel), 3)),
                value=round(float(value[i]), 4), reward=round(float(reward[i]), 5),
                credits=[round(float(v), 6) for v in credits[i]],
                ball=list(map(round, state[2:8])), path=route,
                cars=[car(j) for j in roster],
                attitude=[None if cars[j, 18] else _attitude(cars[j, 9:15]) for j in roster],
                hitboxes=[GPU_HITBOX]*len(roster),
                read=[round(float(cars[me, 15]), 3), round(hypot(*cars[me, 3:6])),
                      round(float(y[21])*3, 3), round(float(y[21])*3+float(y[25])*4, 3),
                      int(y[27]), int(y[13]), round(float(y[26])*2)]))
        return dict(version=1, source="training", precision=True, contactCredit=True,
                    driver="autonomous", updated=round(time()*1000),
                    generation=self.base+self.update, leagueUpdate=self.update, rival="Champion",
                    side=side, mode=size, frames=frames)

    def publish(self, game, batch):
        try:
            packet = self.packet(game, batch)
            if packet is not None:
                save_snapshot(self.folder / "brain-training.json", packet)
        except (OSError, ValueError, TypeError, IndexError, ArithmeticError):
            # A locked snapshot or invalid display sample must not interrupt training.
            return


CLIP_DECISIONS = 15 * HZ


@dataclass
class MatchClip:
    """Buffer only rendered CPU frames, never rollout tensors or model references."""
    identity: int
    arena: int
    car: int
    frames: list = field(default_factory=list)
    score: list | None = None

    def collect(self, packet):
        match, frames = packet["match"], packet["frames"]
        if self.score is not None and self.score != frames[0]["score"]:
            # A field reset between batches invalidates the unfinished clip.
            self.frames.clear()
        for frame in frames:
            frame["leagueUpdate"] = packet["leagueUpdate"]
        self.frames.extend(frames)
        self.score = match["score"]
        if len(self.frames) < CLIP_DECISIONS and not match["done"]:
            return None
        # End on the last real decision so the post-action score and any
        # overtime winner stay attached to the correct frame.
        match["start"] = max(0, len(self.frames)-CLIP_DECISIONS)
        packet["frames"] = self.frames[-CLIP_DECISIONS:]
        for tick, frame in enumerate(packet["frames"]):
            frame["tick"] = tick
        self.frames.clear()
        return packet


@dataclass
class Recording:
    """A fixed seat on a single field. Never retain the neural frames here."""
    arena: int
    car: int
    identity: int | None
    start: int = 0

    def record(self, store, packet, end, final_score, new_id):
        # A game can finish halfway through a training rollout. The next
        # decision is already a fresh kickoff, even if the scores are 0-0.
        frames = packet["frames"]
        def append(rows, score, done):
            if self.identity is None or not rows:
                return
            local = [dict(row, tick=i, leagueUpdate=packet["leagueUpdate"]) for i, row in enumerate(rows)]
            match = dict(id=self.identity, start=self.start, done=done, score=score)
            if store.append(dict(packet, match=match, frames=local)):
                self.start += len(rows)
            else:
                self.identity = None

        if end is not None:
            append(frames[:end], packet["match"]["score"], True)
            self.identity, self.start = new_id(), 0
            frames = frames[end:]
        append(frames, final_score, False)


class MatchFeed:
    """Keep one seat per mode continuous across interleaved training batches."""
    def __init__(self, folder=None):
        self.folder, self.store = folder, None
        self.recordings = {}
        self.clips = {}
        self.identity = 0
        self.preview = True

    def new_id(self):
        self.identity = max(self.identity+1, time_ns()//1_000_000)
        return self.identity

    def close(self):
        if self.store is not None:
            self.store.close()
            self.store = None
        self.recordings.clear()
        self.clips.clear()
        self.preview = True

    def select(self, viewer, mode, clock, scene, *, exploring=None, competitive_arena=None):
        if viewer is None:
            self.clips.clear()
            self.recordings.clear()
            self.preview = True
            return None
        recording = None
        if self.folder is not None:
            from league_brain_store import GameStore
            if self.store is None:
                self.store = GameStore(self.folder)
            if mode not in self.recordings:
                arena = (scene//3) % len(clock.left[:exploring]) if competitive_arena is None else competitive_arena
                # When attaching to an existing field, wait for a real reset.
                fresh = bool((clock.left[arena] == SECONDS*HZ) & (clock.paused[arena] == 0)
                             & clock.kickoff[arena] & (clock.scores[arena] == 0).all())
                self.recordings[mode] = Recording(arena, scene % (2*mode), self.new_id() if fresh else None)
            recording = self.recordings[mode]
        visible = getattr(viewer, "previewing", True)
        if not visible:
            self.clips.clear()
            self.preview = True
        clip = self.clips.get(mode)
        if clip is None:
            if recording:
                arena, car = recording.arena, recording.car
            else:
                left = clock.left[:exploring]
                candidate = (scene//9) % len(left)
                arena = int(torch.where(left[candidate] >= CLIP_DECISIONS, candidate, left.argmax()))
                if competitive_arena is not None:
                    arena = competitive_arena
                car = (scene//9) % (2*mode)
            clip = MatchClip(self.new_id(), arena, car)
            self.clips[mode] = clip
        trace = DesignTrace(viewer, "large", clip.arena, clip.car//mode, mode, car=clip.car)
        trace.competitive = competitive_arena is not None and clip.arena == competitive_arena
        if recording:
            trace.recording, trace.store, trace.new_id = recording, self.store, self.new_id
        trace.previewing = visible
        trace.match = dict(id=clip.identity, start=len(clip.frames))
        # Show the first window immediately while the longer clips warm up.
        if not self.preview:
            trace.clip = clip
        return trace

    def advance(self, trace):
        self.preview = not trace.previewing
        if trace.recording and not trace.recorded:
            # One missing batch invalidates every later frame until a reset.
            trace.recording.identity = None
        # A published clip, failed capture or game end releases the seat.
        # A missed batch must never be spliced into the next one.
        if trace.match["done"] or len(self.clips[trace.size].frames) != trace.match["start"]+len(trace.states):
            del self.clips[trace.size]


class DesignTrace(Trace):
    """Observe one actual seat before PPO updates, including match continuations."""
    def __init__(self, viewer, name, field, side, size, *, car=None):
        super().__init__(viewer.folder, viewer.base, viewer.update)
        self.world = getattr(viewer, "world", None)
        self.match = None
        self.clip = None
        self.recording = None
        self.recorded = False
        self.previewing = True
        self.overtime = []
        self.name, self.field, self.side, self.size = name, field, side, size
        self.car = size*side if car is None else car
        if self.car//size != side:
            raise ValueError("The displayed car must belong to the displayed team")
        self.seat = field*size*2+self.car
        self.credits, self.boost, self.mid_buttons = [], [], []

    def before(self, f, clock):
        i = self.field
        self.states.append(torch.cat((clock[i, 1:]+f.scores[i], f.ball[i], f.cars[i].flatten())))

    def after(self, f, score, final):
        i, j = self.field, self.car
        self.credits.append(score.credits[i, j].clone())
        self.boost.append(torch.stack((final[i,j,6], f.events[i,j,6], f.events[i,j,3], f.cars[i,j,15])))
        # Use the command that reached physics. A goal, demolition or an
        # assisted kickoff may discard the sampled second command.
        self.mid_buttons.append(final[i, j, 5:].clone())

    @torch.no_grad()
    def packet(self, student, rollout):
        from league_design_lessons import joint_raw
        from match_freedom import _parameters
        def sample(key):
            return torch.stack([getattr(row, key)[self.seat] for row in rollout])
        length = len(rollout)
        if self.match is None:
            end = sample("terminal").nonzero()
            if end.numel():
                length = int(end[0, 0])+1
        states = torch.stack(self.states)[:length]
        x, h, actions = (sample(k)[:length] for k in ("x", "past", "a"))
        activity = {} if self.name == "large" else None
        options = {"activity": activity} if activity is not None else {}
        output, second, first = student.model(x, h, inspect=True, **options)
        # In the joint design the sampled buttons determine the axis means.
        output = joint_raw(student.model, second, output, actions[:, 5:])
        mean, _, shift = _parameters(output, torch.tanh)
        policy = torch.cat((mean.clamp(-1, 1), (shift+student.bias).sigmoid()), 1)
        path, valid, _ = _flight(states[:, 2:11], _constants(x.device, self.size*2)[5])
        values = (states, x, first[:, :96], second[:, :96], policy, path, valid, sample("value"),
                  sample("earned"), actions.clamp(-1, 1), torch.stack(self.credits), torch.stack(self.boost))
        packet = self._render(self.side, self.size, *(v[:length].cpu().numpy() for v in values))
        buttons = torch.stack(self.mid_buttons[:length]).int().tolist()
        for frame, second_press in zip(packet["frames"], buttons, strict=True):
            if second_press != frame["action"][5:]:
                frame["midButtons"] = second_press
        if activity is not None:
            from league_brain_activity import capture, planning
            network, memory = capture(activity, length)
            for frame, data in zip(packet["frames"], network, strict=True):
                frame["network"] = data
            if memory is not None:
                for frame, data in zip(packet["frames"], memory, strict=True):
                    frame["memory"] = data
            supervised = student.aux(second) if hasattr(student, "aux") else None
            plans = planning(activity, supervised)
            if plans is not None:
                for frame, data in zip(packet["frames"], plans, strict=True):
                    frame["planning"] = data
            if self.world is not None and self.world.counts["updates"]:
                packet["shadowAudit"] = dict(self.world.shadow)
                packet["shadowReview"] = self.world.review.state()
                self._shadow(packet["frames"], x, second, actions)
        packet.update(architecture=self.name, hiddenWidth=student.model.width, rival="self")
        if self.match is not None:
            packet["competitive"] = getattr(self, "competitive", False)
            packet["match"] = self.match.copy()
            phases = torch.stack(self.overtime[:length]).tolist()
            for frame, extra in zip(packet["frames"], phases, strict=True):
                frame["overtime"] = extra
            if self.recording:
                self.recording.record(self.store, packet, self.end, self.final_score, self.new_id)
                self.recorded = True
                if not self.previewing:
                    return None
                if self.end is not None:
                    packet["frames"] = packet["frames"][:self.end]
            if self.clip is not None:
                return self.clip.collect(packet)
        return packet

    def _shadow(self, frames, x, hidden, actions):
        import league_shadow
        active = [i for i, frame in enumerate(frames) if not frame["cars"][0][-1]]
        if not active:
            return
        try:
            observed = x[active]
            results = league_shadow.frames(
                observed.cpu().numpy(), actions[active].clamp(-1, 1).cpu().numpy(),
                self.side, self.world.counts["updates"],
                league_shadow.predictor(self.world, observed, hidden[active], capture=True))
        except (ArithmeticError, RuntimeError, ValueError):
            # Keep the driving trace if an optional forecast is unavailable.
            return
        for index, row in zip(active, results, strict=True):
            frames[index]["shadow"] = row
