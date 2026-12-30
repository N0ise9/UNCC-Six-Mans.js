"""Held-out changes of command, scored at the native replay packet."""
from typing import NamedTuple

import numpy as np
import torch

from league_design_lessons import Accuracy
from league_reconstruction import _links


BUTTONS = ("jump", "boost", "handbrake")


class Validation(NamedTuple):
    x: torch.Tensor
    history: torch.Tensor
    actions: torch.Tensor
    previous: torch.Tensor


def held_out(data, rows, actions, scored):
    # Repeat the previous aligned *target*. The input command can be missing,
    # imputed, or still refer to the main tick on a refinement packet.
    # Shift in time before flattening seats. Never feed labels to the policy.
    prior = torch.full_like(actions, torch.nan)
    prior[1:] = torch.where(_links(rows)[..., None], actions[:-1], torch.nan)
    return Validation(data.x, data.history, data.actions, prior[scored].flatten(0, 1))


def _rate(hits, count):
    return round(float(hits/count), 5) if count else None


def _events(presses, on, releases, off):
    return dict(presses=int(presses), pressRecall=_rate(on, presses),
                releases=int(releases), releaseRecall=_rate(off, releases))


class LargeAccuracy(Accuracy):
    """Retain the original 21 counters and add paired comparisons to new games."""
    width = Accuracy.width + 3 + 4*len(BUTTONS)

    def counts(self, data, s, mean, predicted):
        base = super().counts(data, s, mean, predicted)
        if not isinstance(data, Validation):
            return torch.cat((base, base.new_zeros(self.width-Accuracy.width)))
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

    def result(self):
        # Older checkpoints contribute to the same rolling 32-game primary
        # metrics. Never impute a missed action for an unmeasured transition.
        result = Accuracy([row[:Accuracy.width] for row in self.rows]).result()
        extra = [row[Accuracy.width:] for row in self.rows if len(row) == self.width
                 and any(row[Accuracy.width:])]
        if extra:
            totals = np.asarray(extra, np.float64).sum(0)
            axes, error, repeat = totals[:3]
            events = totals[3:].reshape(4, len(BUTTONS))
            result["changes"] = dict(games=len(extra), axes=int(axes), mae=_rate(error, axes),
                                     repeatMae=_rate(repeat, axes), **_events(*events.sum(1)),
                                     buttons={key: _events(*v) for key, v in zip(BUTTONS, events.T)})
        return result
