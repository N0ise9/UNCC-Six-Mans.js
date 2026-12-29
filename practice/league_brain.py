"""An opt-in view into a single learner seat in the active GPU rollout."""
from math import atan2, hypot
from time import time, time_ns

import numpy as np
import torch

from gpu_match import HZ
from gpu_observations import _constants, _flight
from match_brain import _activity, _axes
from match_moves import Decision, STATE, center
from policy import save_snapshot


def watch(home, generation, update):
    folder = home / "match"
    try:
        age = time_ns() - (folder / "brain-training-watch").stat().st_mtime_ns
        if 0 <= age < 12_000_000_000:
            return Trace(folder, generation, update)
    except OSError:
        pass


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
        take = slice(0, 2*len(states), 2)
        x = batch.x[take, seat]
        # Replay only deterministic layers, before the optimizer changes them.
        # Never resample, rerun physics or replay the move state machine.
        actor = game.actor
        h1 = actor.model[:2](x)
        h2 = actor.model[2:4](h1)
        output = actor.model[4](h2)
        axes, buttons = actor._distribution(output)
        policy = torch.cat((axes.loc.clamp(-1, 1), buttons.probs), -1)
        path, valid, _ = _flight(states[:, 2:11], _constants(x.device, size*2)[5])
        # Never splice the following game onto the end of this one.
        done = batch.done[:, seat].nonzero()
        end = min(len(states), int(done[0, 0])//2+1) if done.numel() else len(states)
        def host(data):
            return data[:end].cpu().numpy()
        states, x, h1, h2, policy, path, valid = map(host, (states, x, h1, h2, policy, path, valid))
        value, reward, raw, moves, actions = (
            host(t[take, seat]) for t in (batch.value, batch.reward, batch.policy, batch.movements, batch.executed))
        personal = host(torch.stack([t[take, seat] for t in
                                     (batch.impact, batch.preparation, batch.speed)], -1))
        frames = []
        me = size*side
        for i, state in enumerate(states):
            cars = state[11:].reshape(-1, 19)
            def car(j):
                c = cars[j]
                return [j//size, *map(round, c[:3]), round(atan2(c[10], c[9]), 4), int(c[18])]

            p = policy[i].tolist()
            if not raw[i]:
                row = moves[i]
                features = np.concatenate((x[i, :STATE], row[1:12]))
                command, odds = center(Decision(features, row[12:26], True, row[26:]))
                p = _axes(command)+odds.tolist()
            y, act = x[i], actions[i]
            last = int(valid[i].sum())-1
            route = [list(map(round, path[i, min(t, last), :3])) for t in range(6, last+6, 6)]
            frames.append(dict(tick=2*i, clock=round(float(y[29])*300, 2), score=state[:2].astype(int).tolist(),
                inputs=_activity(y), h1=_activity(h1[i]), h2=_activity(h2[i]),
                action=[*map(float, act[:5]), *map(int, act[5:])], policy=p,
                value=round(float(value[i]), 4), reward=round(float(reward[i]), 5),
                credits=[round(float(v), 5) for v in (reward[i]-personal[i].sum(), *personal[i])],
                ball=list(map(round, state[2:8])), path=route,
                cars=[car(me), *(car(j) for j in range(2*size) if j != me)],
                read=[round(float(cars[me, 15]), 1), round(hypot(*cars[me, 3:6])),
                      round(float(y[21])*3, 3), round(float(y[21])*3+float(y[25])*4, 3),
                      int(y[27]), int(y[13]), round(float(y[26])*2)]))
        return dict(version=1, source="training", precision=True, contactCredit=True,
                    driver="autonomous", updated=round(time()*1000),
                    generation=self.base+self.update, leagueUpdate=self.update, rival="Nexto",
                    side=side, mode=size, frames=frames)

    def publish(self, game, batch):
        try:
            save_snapshot(self.folder / "brain-training.json", self.packet(game, batch))
        except (OSError, ValueError, TypeError, IndexError, ArithmeticError):
            # A locked snapshot or invalid display sample must not interrupt training.
            return
