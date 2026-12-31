"""Rehearse past, labeled player decisions without retaining raw replay files."""
from math import prod

import numpy as np
import torch

from league_design_lessons import Examples
from league_imitation import BASE_WIDTH, V3_WIDTH, FORECAST, SOURCE_WEIGHT
from league_large_cpu import HISTORY, EXTENDED_HISTORY, INPUTS
import league_intent as intent
import league_large_targets as sequence
import league_play_targets as play


_KEYS = tuple((source, size) for source in SOURCE_WEIGHT for size in (1, 2, 3))
_RECENT, _ARCHIVE, _PER_GAME = 14, 28, 16
_MINIMUM, _SAMPLE = 128, 256
_CREDIT = 8
_OLD_FEATURES = INPUTS + prod(HISTORY)
_FEATURES = INPUTS + prod(EXTENDED_HISTORY)
_LABELS = (8, FORECAST, play.LABELS + play.WIDTH + sequence.WIDTH + intent.WIDTH + 3)


def _without_legacy_steering(x, labels):
    # Retained decisions are isolated samples. No adjacent packet is
    # available to realign the old command or its auxiliary forecasts.
    # Keep the physical history, other controls and all outcome labels.
    x, labels = x.clone(), labels.clone()
    recent = BASE_WIDTH + V3_WIDTH
    x[:, [INPUTS-16, recent+1, recent+9]] = 0.
    labels[:, 1] = torch.nan
    start = 8 + FORECAST + play.LABELS + play.WIDTH
    labels[:, start+1:start+8*len(sequence.HORIZONS):8] = torch.nan
    return x, labels


def _without_legacy_slide(x, labels):
    # The packet after each isolated sample is unavailable. Remove only
    # superseded slide history, labels and forecasts. The physical turn,
    # steering and evidence about the other buttons are still useful.
    x, labels = x.clone(), labels.clone()
    x[:, [INPUTS-10, BASE_WIDTH+V3_WIDTH+7]] = 0.
    labels[:, [7, -1]] = torch.nan  # target and previous button
    start = 8 + FORECAST + play.LABELS + play.WIDTH
    labels[:, start+7:start+8*len(sequence.HORIZONS):8] = torch.nan
    plan = start + sequence.WIDTH
    # Each intent horizon records three starts followed by three releases.
    labels[:, plan+2:plan+intent.COMMANDS:3] = torch.nan
    return x, labels


def _picks(batch, rng):
    """Weighted draws without replacement. Small random keys survive across chunks."""
    controls = batch.actions
    prior, buttons = batch.play[:, -3:], controls[:, 5:]
    edges = (prior.isfinite() & buttons.isfinite() & (prior != buttons)).any(1)
    air = (controls[:, 2:5].abs() > .35).any(1)
    # Give ordinary off-ball examples a chance as well as verified contacts,
    # near-term setups, decisive aerial inputs and precise button transitions.
    _, setup, contact, _, priority = batch.play[:, :play.LABELS].unbind(1)
    weight = priority + 2.*setup + 6.*contact + 3.*air + 7.*edges
    weight = weight.masked_fill(~controls.isfinite().any(1), 0.).cpu().numpy()
    valid = np.flatnonzero(weight > 0)
    if not len(valid):
        return None
    # Independent exponential clocks let a long replay compete for exactly
    # the same number of places as a short game, regardless of chunk count.
    clocks = rng.exponential(size=len(valid)) / weight[valid]
    take = np.argpartition(clocks, min(len(valid), _PER_GAME)-1)[:_PER_GAME]
    ids = torch.as_tensor(valid[take], device=controls.device)
    x, h, *labels = (part.index_select(0, ids) for part in batch)
    # Only normalized observations and history are compressed. Preserve all
    # targets, including missing controls, unknown outcomes and prior buttons.
    features = torch.cat((x, h.flatten(1)), 1).half().cpu()
    if h.shape[1:] == HISTORY:
        features = torch.nn.functional.pad(features, (0, _FEATURES-_OLD_FEATURES))
    targets = torch.cat(labels, 1).cpu()
    return torch.from_numpy(clocks[take]), features, targets


def _merge(previous, chunk):
    clocks, x, labels = chunk
    if previous:
        clocks, x, labels = (torch.cat(pair) for pair in zip(previous, chunk, strict=True))
    # Suppress duplicate observations (for example repeated kickoff packets).
    keep, seen = [], set()
    for i in clocks.argsort().tolist():
        observation = x[i].numpy().tobytes()
        if observation not in seen and x[i].isfinite().all():
            keep.append(i)
            seen.add(observation)
        if len(keep) == _PER_GAME:
            break
    return clocks[keep], x[keep], labels[keep]


class Retention:
    """Per mode and rank, retain both recent games and a reservoir of older ones."""

    def __init__(self, saved=None):
        self.rng = np.random.default_rng(938279)
        self.cursor = self.reviewed = self.rehearsals = 0
        self.banks = {k: dict(recent=[], archive=[], older=0, credit=0) for k in _KEYS}
        if saved is not None:
            if saved.get("version") not in (1, 2, 3, 4, 5) or set(saved["banks"]) != set(_KEYS):
                raise ValueError("Unknown retention checkpoint")
            self.rng.bit_generator.state = saved["rng"]
            self.cursor, self.reviewed, self.rehearsals = (saved[k] for k in ("cursor", "reviewed", "rehearsals"))
            if (not 0 <= self.cursor < len(_KEYS) or self.rehearsals < 0
                    or not _MINIMUM*self.rehearsals <= self.reviewed <= _SAMPLE*self.rehearsals):
                raise ValueError("Invalid rehearsal counters")
            for key, bank in saved["banks"].items():
                recent, archive, older = bank["recent"], bank["archive"], bank["older"]
                if (len(recent) > _RECENT or len(archive) != min(older, _ARCHIVE)
                        or not 0 <= bank["credit"] <= 2*_SAMPLE):
                    raise ValueError("Unbounded retention bank")
                checked = []
                for trained, (clocks, x, labels) in recent + archive:
                    n = len(clocks)
                    if saved["version"] == 1 and x.shape == (n, _OLD_FEATURES):
                        # Unknown past observations stay masked. No replay of
                        # the current game can reconstruct the old context.
                        x = torch.nn.functional.pad(x, (0, _FEATURES-_OLD_FEATURES))
                    if (not 0 < n <= _PER_GAME or clocks.shape != (n,) or trained < 0
                            or x.shape != (n, _FEATURES) or labels.shape != (n, sum(_LABELS))
                            or x.dtype != torch.float16 or labels.dtype != torch.float32
                            or not clocks.isfinite().all() or not x.isfinite().all() or labels.isinf().any()
                            or not labels[:, -_LABELS[2]:][..., :play.LABELS].isfinite().all()):
                        raise ValueError("Invalid retained examples")
                    if saved["version"] < 3:
                        x, labels = _without_legacy_steering(x, labels)
                    if saved["version"] < 4:
                        # Single archived decisions cannot prove an isolated
                        # impact, or reconstruct a disputed jump interval.
                        # Retain the measured motion and all other controls.
                        labels = labels.clone()
                        labels[:, 8+FORECAST-5:8+FORECAST] = torch.nan
                        prior = labels[:, -3]
                        conflict = prior.isfinite() & (x[:, INPUTS-12] != prior)
                        labels[conflict, 5] = torch.nan
                    if saved["version"] < 5:
                        x, labels = _without_legacy_slide(x, labels)
                    checked.append((trained, (clocks, x, labels)))
                self.banks[key] = dict(recent=checked[:len(recent)], archive=checked[len(recent):],
                                       older=older, credit=bank["credit"])

    @torch.no_grad()
    def observe(self, batch, mode, source, trained):
        if (not isinstance(batch, Examples) or (source, mode) not in self.banks
                or batch.x.shape[1:] != (INPUTS,) or batch.history.shape[1:] not in (HISTORY, EXTENDED_HISTORY)
                or tuple(v.shape[1] for v in batch[2:]) != _LABELS):
            raise ValueError("Expected labeled large-driver training data")
        chunk = _picks(batch, self.rng)
        if chunk is None:
            return
        bank = self.banks[source, mode]
        recent, archive = bank["recent"], bank["archive"]
        extending = bool(recent) and recent[-1][0] == trained
        kept = _merge(recent[-1][1] if extending else None, chunk)
        if not len(kept[0]):
            return
        # A sparse rank cannot keep consuming equal time when its examples
        # never change. Earn a bounded rehearsal budget from fresh additions.
        gained = len(kept[0]) - (len(recent[-1][1][0]) if extending else 0)
        bank["credit"] = min(2*_SAMPLE, bank["credit"] + _CREDIT*gained)
        if extending:
            recent[-1] = trained, kept
            return
        recent.append((trained, kept))
        if len(recent) > _RECENT:
            old = recent.pop(0)
            bank["older"] += 1
            if len(archive) < _ARCHIVE:
                archive.append(old)
            else:
                i = self.rng.integers(bank["older"])
                if i < _ARCHIVE:
                    archive[i] = old

    @torch.no_grad()
    def sample(self, device, trained):
        """Cycle available groups. Never rehearse the current game or a future one."""
        for _ in _KEYS:
            key = _KEYS[self.cursor]
            self.cursor = (self.cursor+1) % len(_KEYS)
            bank = self.banks[key]
            if bank["credit"] < _MINIMUM:
                continue
            games = [data for step, data in bank["recent"] + bank["archive"] if step < trained]
            if sum(len(g[0]) for g in games) < _MINIMUM:
                continue
            x, labels = (torch.cat([g[i] for g in games]) for i in (1, 2))
            seen, chosen = set(), []
            for i in self.rng.permutation(len(x)):
                observation = x[i].numpy().tobytes()
                if observation not in seen:
                    seen.add(observation)
                    chosen.append(i)
                if len(chosen) >= min(_SAMPLE, bank["credit"]):
                    break
            if len(chosen) < _MINIMUM:
                continue
            ids = torch.tensor(chosen, dtype=torch.long)
            x, history = x.index_select(0, ids).to(device=device, dtype=torch.float32).split(
                (INPUTS, prod(EXTENDED_HISTORY)), 1)
            targets = labels.index_select(0, ids).to(device).split(_LABELS, 1)
            self.rehearsals += 1
            self.reviewed += len(ids)
            bank["credit"] -= len(ids)
            return Examples(x, history.reshape(-1, *EXTENDED_HISTORY), *targets), *key
        return None

    def state(self):
        return dict(version=5, rng=self.rng.bit_generator.state, cursor=self.cursor,
                    rehearsals=self.rehearsals, reviewed=self.reviewed, banks=self.banks)

    def report(self):
        modes, sources = dict.fromkeys(("1", "2", "3"), 0), dict.fromkeys(SOURCE_WEIGHT, 0)
        for (source, mode), bank in self.banks.items():
            count = sum(len(data[0]) for _, data in bank["recent"] + bank["archive"])
            modes[str(mode)] += count
            sources[source] += count
        return dict(version=1, stored=sum(modes.values()), reviewed=self.reviewed,
                    rehearsals=self.rehearsals, modes=modes, sources=sources)
