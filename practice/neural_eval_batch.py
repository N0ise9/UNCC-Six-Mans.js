"""Run independent reference matches together. Share only frozen network calls."""
from collections import defaultdict
from time import monotonic

import numpy as np
import torch

from neural_eval_cuda import EvalCuda
from neural_model import NeuralTeam
from neural_play import ScriptedTeam
from neural_trials import match_requests


FIELDS = 12


def _fresh(team):
    if isinstance(team, NeuralTeam):
        return NeuralTeam(team.agent)
    # The only batched scripts are the two fixed rivals. Never share a
    # driver's history, or recreate a teacher from changing local weights.
    if not isinstance(team, ScriptedTeam) or team.style not in ("aggressive", "defensive"):
        raise ValueError("Expected a frozen team or fixed reference opponent")
    return ScriptedTeam(team.style)


class MatchBatch:
    def __init__(self, cuda):
        self.accelerator = None
        self.fallback = False
        self.calls = self.rows = self.rechecks = 0
        if cuda:
            try:
                self.accelerator = EvalCuda()
            except (RuntimeError, MemoryError) as error:
                self._disable(error)

    def _disable(self, error):
        print(f"Assessment continuing on CPU ({error}).", flush=True)
        self.fallback = True
        self.accelerator = None

    def _predict(self, agent, rows):
        x = torch.from_numpy(np.stack(rows))
        if self.accelerator is not None:
            try:
                actions = self.accelerator.actions(agent, x)
                self.calls, self.rows, self.rechecks = (
                    self.accelerator.calls, self.accelerator.rows, self.accelerator.rechecks)
                return actions.tolist()
            except (RuntimeError, MemoryError) as error:
                # No action has been applied yet. Use the same observations
                # on the CPU for this decision and the remaining matches.
                self._disable(error)
        return agent.action_logits(x).argmax(-1).tolist()

    def report(self, fields, ticks):
        return dict(device="cuda" if self.accelerator is not None else "cpu", fallback=self.fallback,
                    fields=fields, seconds=ticks // 15, gpuCalls=self.calls,
                    gpuRows=self.rows, rechecks=self.rechecks)

    @torch.inference_mode()
    def play(self, fixtures, stop, heartbeat, *, seconds=300, overtime=60, stable_pickups=False):
        """Return a complete prefix in schedule order, never partial scores."""
        games, teams, requests = {}, {}, {}
        scores = [None] * len(fixtures)
        for i, (size, seed, blue, orange, scene) in enumerate(fixtures):
            teams[i] = _fresh(blue), _fresh(orange)
            games[i] = match_requests(size, seed, scene=scene, stop=stop, seconds=seconds, overtime=overtime,
                                      stable_pickups=stable_pickups)
            requests[i] = next(games[i])
        deadline = tick = 0
        while requests:
            choices = {}
            groups = defaultdict(list)
            for i, (views, reset) in requests.items():
                choices[i] = [None, None]
                for side, policy in enumerate(teams[i]):
                    if isinstance(policy, NeuralTeam):
                        rows, context = policy.prepare(views[side], reset)
                        groups[policy.agent].append((i, side, policy, rows, context))
                    else:
                        choices[i][side] = policy(views[side], reset)
            for agent, group in groups.items():
                rows = [row for _, _, _, inputs, _ in group for row in inputs]
                actions = []
                for start in range(0, len(rows), 24):
                    actions.extend(self._predict(agent, rows[start:start+24]))
                offset = 0
                for i, side, policy, inputs, context in group:
                    end = offset + len(inputs)
                    choices[i][side] = policy.apply(context, actions[offset:end])
                    offset = end
            for i, controls in choices.items():
                try:
                    requests[i] = games[i].send(controls)
                except StopIteration as end:
                    scores[i] = end.value
                    del requests[i]
            tick += 1
            if heartbeat and requests and monotonic() >= deadline:
                heartbeat(self.report(len(requests), tick))
                deadline = monotonic() + 3
        return scores
