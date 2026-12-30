"""Held-out changes of command, scored at the native replay packet."""
from typing import NamedTuple

import numpy as np
import torch

from league_design_lessons import Accuracy
from league_reconstruction import _links
import league_imitation as imitation
import league_intent
from match_freedom import _parameters


BUTTONS = ("jump", "boost", "handbrake")


class Validation(NamedTuple):
    x: torch.Tensor
    history: torch.Tensor
    actions: torch.Tensor
    previous: torch.Tensor
    plans: torch.Tensor | None = None
    seats: int = 0


def previous_actions(rows, actions):
    # Repeat the previous aligned *target*. The input command can be missing,
    # imputed, or still refer to the main tick on a refinement packet.
    # Shift in time before flattening seats. Never feed labels to the policy.
    prior = torch.full_like(actions, torch.nan)
    prior[1:] = torch.where(_links(rows)[..., None], actions[:-1], torch.nan)
    return prior


def held_out(data, rows, actions, scored, plans=None):
    prior = previous_actions(rows, actions)
    return Validation(data.x, data.history, data.actions, prior[scored].flatten(0, 1),
                      None if plans is None else plans[scored].flatten(0, 1), actions.shape[1])


def _rate(hits, count):
    return round(float(hits/count), 5) if count else None


def _events(presses, on, releases, off):
    return dict(presses=int(presses), pressRecall=_rate(on, presses),
                releases=int(releases), releaseRecall=_rate(off, releases))


class LargeAccuracy(Accuracy):
    """Retain the original 21 counters and add paired comparisons to new games."""
    legacy = Accuracy.width + 3 + 4*len(BUTTONS)
    width = legacy + 3*len(league_intent.HORIZONS) + 4*len(BUTTONS)

    def counts(self, data, s, mean, predicted):
        base = super().counts(data, s, mean, predicted)
        if not isinstance(data, Validation):
            return torch.cat((base, base.new_zeros(self.legacy-Accuracy.width)))
        y, prior = data.actions[s], data.previous[s]
        difference = (y[:, :2]-prior[:, :2]).abs()
        changed = difference.isfinite() & (difference > .5)
        error = (mean[:, :2].clamp(-1., 1.)-y[:, :2]).abs()
        axes = torch.stack((changed.sum(), error.masked_fill(~changed, 0.).sum(),
                            difference.masked_fill(~changed, 0.).sum()))
        # A missing packet on either end proves neither a press nor a release.
        press = (prior[:, 5:] == 0.) & (y[:, 5:] == 1.)
        release = (prior[:, 5:] == 1.) & (y[:, 5:] == 0.)
        return torch.cat((base, axes, press.sum(0), (press & predicted).sum(0),
                          release.sum(0), (release & ~predicted).sum(0)))

    @torch.no_grad()
    def measure(self, policy, data, bias):
        x = data.x.clone()
        imitation.known_controls(x)
        assess = (getattr(data, "plans", None) is not None and hasattr(policy, "plan")
                  and data.seats > 0)
        primary = x.new_zeros(self.legacy)
        forecast = x.new_zeros(len(league_intent.HORIZONS), 3)
        predictions = []
        for i in range(0, len(x), 2048):
            s = slice(i, i+2048)
            if assess:
                raw, _, plan = policy(x[s], data.history[s], planning=True)
                forecast += league_intent.metrics(plan, data.plans[s])
            else:
                raw, _ = policy(x[s], data.history[s])
            mean, _, shift = _parameters(raw, torch.tanh)
            on = shift+bias >= 0.
            primary += self.counts(data, s, mean, on)
            predictions.append(on)
        if not assess:
            return torch.cat((primary, primary.new_zeros(self.width-self.legacy)))
        on = torch.cat(predictions)
        # The prior label at t+1 is only present across a valid link. Do
        # not pair the last packet of a chunk with an unrelated next seat.
        stride = data.seats
        y, prior = data.actions[:, 5:], data.previous[:, 5:]
        eligible = (prior == 0.) & y.isfinite()
        start = eligible & (y == 1.)
        late = ((start & ~on)[:-stride] & (prior[stride:] == 1.)
                & (y[stride:] == 1.) & on[stride:])
        timing = torch.stack((start.sum(0), (start & on).sum(0),
                              (eligible & on).sum(0), late.sum(0)), 1)
        return torch.cat((primary, forecast.flatten(), timing.flatten()))

    def result(self):
        # Older checkpoints contribute to the same rolling 32-game primary
        # metrics. Never impute a missed action for an unmeasured transition.
        result = Accuracy([row[:Accuracy.width] for row in self.rows]).result()
        extra = [row[Accuracy.width:self.legacy] for row in self.rows if len(row) >= self.legacy
                 and any(row[Accuracy.width:self.legacy])]
        if extra:
            totals = np.asarray(extra, np.float64).sum(0)
            axes, error, repeat = totals[:3]
            events = totals[3:].reshape(4, len(BUTTONS))
            result["changes"] = dict(games=len(extra), axes=int(axes), mae=_rate(error, axes),
                                     repeatMae=_rate(repeat, axes), **_events(*events.sum(1)),
                                     buttons={key: _events(*v) for key, v in zip(BUTTONS, events.T)})
        assessed = [row[self.legacy:] for row in self.rows if len(row) == self.width
                    and any(row[self.legacy:])]
        if assessed:
            totals = np.asarray(assessed, np.float64).sum(0)
            horizons = []
            for seconds, (count, error, hits) in zip(league_intent.HORIZONS,
                                                     totals[:-12].reshape(-1, 3), strict=True):
                rate = hits/count if count else None
                horizons.append(dict(ms=round(seconds*1000), count=int(count), brier=_rate(error, count),
                                     base=None if rate is None else round(float(rate*(1.-rate)), 5)))
            result["planning"] = dict(games=len(assessed), horizons=horizons,
                timing={button: dict(zip(("presses", "matched", "predicted", "late"), map(int, row)))
                        for button, row in zip(BUTTONS, totals[-12:].reshape(3, 4))})
        return result
