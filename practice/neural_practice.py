"""Send short approach proposals through paired physics before supervision."""
from collections import OrderedDict
from random import Random

import numpy as np
import torch

from neural_features import observe
from neural_search import PATHS, ROOTS, STEPS, Search, eligible, ground_actions, single_change
from neural_trials import reset_skill
from neural_verify import GroundVerifier
from simulation import Simulation


def metrics(counts, practice):
    active = practice is not None and practice.rows is not None
    return dict(active=active, branches=counts["paths"], used=counts["verified"],
                batches=counts["searches"], batchSize=PATHS, horizonMs=round(STEPS * 1000 / 15),
                elapsedMs=round(practice.search.ms, 2) if active else 0.)


def verified(rows, scores, baseline, verifier, limit=16):
    """Spend the verification budget on the largest predicted improvements."""
    # Keep the best isolated change even when a simultaneous turn and
    # boost scores higher. One input could be masking a harmful second one.
    isolated = single_change(np.arange(scores.shape[1]), baseline[:, None])
    best = np.where(isolated, scores, -np.inf).argmax(axis=1)
    predicted = scores[np.arange(len(rows)), best]
    gain = predicted - scores[np.arange(len(rows)), baseline]
    accepted, targets = [], []
    checked = 0
    for i in np.argsort(-gain):
        if checked >= limit:
            break
        if (not np.isfinite(scores[i]).all() or predicted[i] < 1.5 or gain[i] < .008
                or best[i] == baseline[i]):
            continue
        proposal = (int(best[i] // 2) - 1, bool(best[i] % 2))
        previous = (int(baseline[i] // 2) - 1, bool(baseline[i] % 2))
        checked += 1
        if not verifier.verify(rows[i], proposal, previous):
            continue
        # Never credit unchanged controls, or teach any untested channel.
        target = [-1] * 8
        if proposal[0] != previous[0]:
            target[1] = proposal[0] + 1
        if proposal[1] != previous[1]:
            target[6] = int(proposal[1])
        accepted.append(rows[i])
        targets.append(target)
    if not targets:
        return None
    return np.stack(accepted), np.asarray(targets, dtype=np.int64)


class Starts:
    def __init__(self, *, gameplay=False):
        self.rng = Random()
        self.bank = OrderedDict() if gameplay else None
        if not gameplay:
            self.sim = {size: Simulation(self.rng.getrandbits(63), size) for size in (1, 2, 3)}

    def _gameplay(self, previous, clips):
        # Safe uncontested runs can be sparse in a single generation. Retain
        # complete observations, never references into a mutable rollout.
        for source in (previous, clips[0] if clips is not None else None):
            if source is None:
                continue
            for row in source[eligible(source)]:
                key = row.tobytes()
                if key not in self.bank:
                    self.bank[key] = row.copy()
                    if len(self.bank) > 8 * ROOTS:
                        self.bank.popitem(last=False)
        if len(self.bank) < ROOTS:
            return None
        return np.stack(self.rng.sample(list(self.bank.values()), ROOTS))

    def sample(self, previous, data):
        if self.bank is not None:
            return self._gameplay(previous, data.sample(1024, self.rng, held=False))
        rows = []
        # Do not join consecutive rows here. Adjacent rows in a rollout
        # usually belong to different fields. Each row has its own history.
        if previous is not None:
            candidates = previous[eligible(previous)]
            rows.extend(self.rng.sample(list(candidates), min(ROOTS // 2, len(candidates))))
        clips = data.sample(1024, self.rng, held=False)
        if clips is not None:
            replay = clips[0]
            rows.extend(np.unique(replay[eligible(replay)], axis=0)[:ROOTS // 4])
        # Fill the remainder with fresh, already supported mechanics drills.
        # Use the initial observation twice just as at the start of a play.
        for _ in range(4):
            if len(rows) == ROOTS:
                break
            added = []
            for _ in range(ROOTS - len(rows) + 4):
                size = self.rng.randrange(1, 4)
                sim = self.sim[size]
                seat = self.rng.randrange(2 * size)
                reset_skill(sim, size, seat, "ground", self.rng, self.rng.random())
                now = observe(sim.neural_frame(seat, 5.))
                added.append(np.concatenate((now, now)))
            starts = np.stack(added)
            rows.extend(starts[eligible(starts)][:ROOTS - len(rows)])
        if len(rows) != ROOTS:
            return None
        self.rng.shuffle(rows)
        return np.stack(rows)


class Practice:
    def __init__(self, *, gameplay=False):
        self.starts = Starts(gameplay=gameplay)
        self.verifier = GroundVerifier()
        self.search = Search()
        self.rows = None
        self.previous = None
        self.window = 350.

    @torch.inference_mode()
    def begin(self, actor, data, team_done=None):
        self.rows = self.starts.sample(self.previous, data)
        if self.rows is not None:
            # Sample the next starts while the GPU handles the team search.
            # Sleep on its completion event before the synchronous control
            # readback. The two timed search windows must not double-count
            # the same GPU time when sizing the next generation.
            if team_done is not None:
                team_done.synchronize()
            # Compare the same two axes under a common throttle, with no
            # jumps or slides. Neither policy's live game is modified.
            self.controls = actor.action_logits(torch.as_tensor(self.rows, device="cuda")).argmax(-1).cpu().numpy()
            self.search.begin(self.rows, self.window * .93)

    def remember(self, rollout, elapsed):
        self.previous = rollout.states
        self.window = .6 * self.window + .4 * max(0., min(650., elapsed))

    def finish(self):
        if self.rows is None:
            return None, 0
        scores = self.search.finish()
        valid = ground_actions(self.controls)
        baseline = 2 * self.controls[valid, 1] + self.controls[valid, 6]
        return verified(self.rows[valid], scores[valid], baseline, self.verifier), self.search.rounds
