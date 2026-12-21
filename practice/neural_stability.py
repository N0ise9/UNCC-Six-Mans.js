"""Keep the optimizer and its current policy together. Smooth only the playing copy."""
from copy import deepcopy

import torch
from lan_models import recent_milestones


MATCH_TEMPERATURE = .72
HALF_LIFE = 3500
START = 10_000


def rate(generation):
    """Retain the original warm start and cool mature policies gradually."""
    progress = min(1., max(0., (generation - START) / 90_000))
    return 2e-4 * (.25 ** progress)


class PlayingPolicy:
    def __init__(self, learner, checkpoint, root=None):
        self.model = deepcopy(learner).eval().requires_grad_(False)
        self.samples = 0
        self.milestones = ()
        if checkpoint is not None and "playing" in checkpoint:
            samples = checkpoint.get("playing_steps")
            if type(samples) is not int or not 1 <= samples <= checkpoint["generation"]:
                raise ValueError("Invalid playing average age")
            self.model.load_state_dict(checkpoint["playing"], strict=True)
            self.samples = samples
            self.milestones = tuple(checkpoint.get("playing_milestones", ()))
        elif root is not None and checkpoint is not None and checkpoint["generation"] > START:
            # One-time migration. Don't mix unrelated runs, champions or
            # quarantined exports. Missing history simply starts a fresh EMA.
            since = checkpoint["counts"].get("revision_start", 0)
            if since > 0:
                records = list(recent_milestones(root, checkpoint["generation"], since))
                if len(records) == 5:
                    self.seed(records)

    def seed(self, records):
        states = [{k: torch.from_numpy(t) for k, t in w.items()} for _, w in records]
        if any(not torch.equal(t["prior"], self.model.prior.cpu()) for t in states):
            return
        average = {k: torch.stack([s[k] for s in states]).mean(0) if k != "prior" else states[0][k]
                   for k in states[0]}
        if not all(torch.isfinite(t).all() for t in average.values()):
            return
        self.model.load_state_dict(average, strict=True)
        self.milestones = tuple(g for g, _ in records)
        self.samples = len(records)

    @torch.no_grad()
    def update(self, learner, generation):
        if generation <= START:
            self.model.load_state_dict(learner.state_dict())
            return
        # An old checkpoint supplies one observation, not an entire window
        # of evidence. Give new updates equal votes during the short warmup.
        self.samples += 1
        weight = 1. - .5 ** (1. / HALF_LIFE)
        if not self.milestones:
            weight = max(1. / (1 + self.samples), weight)
        for dst, src in zip(self.model.parameters(), learner.parameters(), strict=True):
            dst.lerp_(src, weight)

    def checkpoint(self):
        if not self.samples:
            return {}
        return dict(playing=self.model.state_dict(), playing_steps=self.samples,
                    playing_milestones=self.milestones)

    def candidate(self, learner):
        return self.model if self.samples else learner
