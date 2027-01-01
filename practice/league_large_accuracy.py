"""Held-out changes of command, scored at the native replay packet."""
from typing import NamedTuple

import numpy as np
import torch

from league_design_lessons import Accuracy
from league_reconstruction import _links
import league_imitation as imitation
import league_intent
import league_second_jump
from league_retries import omit_press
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


def _retry(policy, x, history, bias, on, missed, early, stride):
    """Re-score the next packet with just the missed press still off.

    This is a one-step sensitivity check. The car, ball and all other inputs
    still follow the replay. Score both predictions on the same set of
    verified commands, independently even when two buttons were missed.
    """
    recent = imitation.BASE_WIDTH + imitation.V3_WIDTH
    following = x[stride:]
    # A jump label may be shifted relative to the replicated button. Only
    # test an actual prior press. Midpoints retain the main tick's older
    # signed controls, so only their newer command is relevant.
    mid = following[:, 193:194] > .5
    observed = (following[:, -12:-9] == 1.) & (mid | (following[:, recent+5:recent+8] == 1.))
    eligible = missed & observed
    indices, buttons = eligible.nonzero(as_tuple=True)
    with_norm = on.new_zeros(len(BUTTONS), dtype=torch.long)
    recovered = torch.zeros_like(with_norm)
    for offset in range(0, len(indices), 2048):
        rows, keys = indices[offset:offset+2048], buttons[offset:offset+2048]
        retry = following.index_select(0, rows)
        omit_press(retry, x[rows], keys)
        raw, _, _ = policy(retry, history.index_select(0, rows+stride), planning=True)
        predicted = _parameters(raw, torch.tanh)[2]+bias >= 0.
        hit = predicted & (keys[:, None] == torch.arange(len(BUTTONS), device=x.device))
        with_norm += hit.sum(0)
        recovered += (hit & ~early.index_select(0, rows)).sum(0)
    return torch.stack((eligible.sum(0), (eligible & on[stride:]).sum(0), with_norm), 1), recovered


class LargeAccuracy(Accuracy):
    """Retain the original 21 counters and add paired comparisons to new games."""
    legacy = Accuracy.width + 3 + 4*len(BUTTONS)
    timed = legacy + 3*len(league_intent.HORIZONS) + 4*len(BUTTONS)
    windows = timed + 7*len(BUTTONS)
    channels = windows + 3*league_intent.WIDTH
    width = channels + len(league_second_jump.FIELDS)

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
        channels = x.new_zeros(league_intent.WIDTH, 3)
        second = x.new_zeros(len(league_second_jump.FIELDS))
        predictions = []
        for i in range(0, len(x), 2048):
            s = slice(i, i+2048)
            if assess:
                raw, _, plan = policy(x[s], data.history[s], planning=True)
                forecast += league_intent.metrics(plan, data.plans[s])
                truth = data.plans[s]
                valid = truth.isfinite()
                error = (plan.sigmoid()-truth).square().masked_fill(~valid, 0.)
                channels += torch.stack((valid.sum(0), (truth == 1.).sum(0), error.sum(0)), -1)
            else:
                raw, _ = policy(x[s], data.history[s])
            mean, _, shift = _parameters(raw, torch.tanh)
            on = shift+bias >= 0.
            primary += self.counts(data, s, mean, on)
            if isinstance(data, Validation):
                # The deployed actor conditions its axes on the buttons it
                # chose. Do not substitute the human buttons for the test.
                second += league_second_jump.counts(x[s], data.previous[s, 5], data.actions[s],
                                                   on[:, 0], mean[:, 2:5])
            predictions.append(on)
        if not assess:
            return torch.cat((primary, primary.new_zeros(self.channels-self.legacy), second))
        on = torch.cat(predictions)
        # The prior label at t+1 is only present across a valid link. Do
        # not pair the last packet of a chunk with an unrelated next seat.
        stride = data.seats
        y, prior = data.actions[:, 5:], data.previous[:, 5:]
        eligible = (prior == 0.) & y.isfinite()
        start = eligible & (y == 1.)
        missed = (start & ~on)[:-stride] & (prior[stride:] == 1.) & (y[stride:] == 1.)
        late = missed & on[stride:]
        timing = torch.stack((start.sum(0), (start & on).sum(0),
                              (eligible & on).sum(0), late.sum(0)), 1)
        # Count each observed start once. A frame before a missed start
        # qualifies only if the same car was also released before that frame.
        # A later prediction must survive replacing the player's prior press.
        early = torch.zeros_like(start)
        early[stride:] = ((start & ~on)[stride:] & eligible[:-stride] & on[:-stride])
        retry, recovered = _retry(policy, x, data.history, bias, on, missed, early, stride)
        adjacent = torch.stack((start.sum(0), (start & on).sum(0), early.sum(0), recovered), 1)
        return torch.cat((primary, forecast.flatten(), timing.flatten(), retry.flatten(), adjacent.flatten(),
                          channels.flatten(), second))

    def result(self):
        # Older checkpoints contribute to the same rolling 32-game primary
        # metrics. Never impute a missed action for an unmeasured transition.
        result = Accuracy([row[:Accuracy.width] for row in self.rows]).result()
        jumps = [row[self.channels:] for row in self.rows if len(row) == self.width
                 and row[self.channels] > 0]
        if jumps:
            totals = np.asarray(jumps, np.float64).sum(0)
            result["secondJump"] = dict(zip(league_second_jump.FIELDS, map(int, totals), strict=True),
                                        games=len(jumps))
        extra = [row[Accuracy.width:self.legacy] for row in self.rows if len(row) >= self.legacy
                 and any(row[Accuracy.width:self.legacy])]
        if extra:
            totals = np.asarray(extra, np.float64).sum(0)
            axes, error, repeat = totals[:3]
            events = totals[3:].reshape(4, len(BUTTONS))
            result["changes"] = dict(games=len(extra), axes=int(axes), mae=_rate(error, axes),
                                     repeatMae=_rate(repeat, axes), **_events(*events.sum(1)),
                                     buttons={key: _events(*v) for key, v in zip(BUTTONS, events.T)})
        assessed = [row[self.legacy:self.timed] for row in self.rows if len(row) >= self.timed
                    and any(row[self.legacy:self.timed])]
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
            full = [row[self.windows:self.channels] for row in self.rows if len(row) >= self.channels
                    and any(row[self.windows:self.channels])]
            if full:
                totals = np.asarray(full, np.float64).sum(0).reshape(league_intent.WIDTH, 3)
                result["planning"]["channels"] = [
                    dict(samples=int(n), positives=int(p), brier=_rate(error, n),
                         base=_rate(p*(1.-p/n), n) if n else None) for n, p, error in totals]
                result["planning"]["channelGames"] = len(full)
            measured = [row[self.timed:self.windows] for row in self.rows if len(row) >= self.windows]
            if measured:
                totals = np.asarray(measured, np.float64).sum(0)
                retries = totals[:9].reshape(len(BUTTONS), 3)
                for button, counts in zip(BUTTONS, retries):
                    if counts[0]:
                        result["planning"]["timing"][button]["retry"] = dict(
                            zip(("trials", "withPlayer", "withNorm"), map(int, counts)))
                result["planning"]["window"] = {
                    button: dict(zip(("presses", "exact", "early", "after"), map(int, counts)))
                    for button, counts in zip(BUTTONS, totals[9:].reshape(len(BUTTONS), 4))}
        return result
