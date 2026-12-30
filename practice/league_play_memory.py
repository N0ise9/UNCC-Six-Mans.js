"""Mode-specific practice proposals from standout plays, independent of promotion.

Only the starting geometry and actual controls survive. No rewards, future
observations, gradients, or exam trajectories are replayed.
"""
from copy import deepcopy
from math import isfinite

import numpy as np
import torch

from match_freedom import INPUTS
from match_retention import LENGTH, _approach, _valid


KINDS = ("save", "shot", "aerial", "challenge", "recovery", "pass", "control", "pressure")
KEEP = 3
SLOTS = KEEP * len(KINDS)
MODES = (1, 2, 3)
WIDTH = len(_approach(np.zeros(INPUTS, np.float32)))
COUNTERS = ("offers", "uses", "successes", "failures", "retired")


def _slots(kind):
    first = KEEP*KINDS.index(kind)
    return range(first, first+KEEP)


def _rank(row):
    # Protect evidence of transfer over a spectacular one-off in practice.
    return (row["proven"], row["score"])


def _validate(row, since, update):
    if (type(row["update"]) is not int or not since <= row["update"] <= update
            or type(row["proven"]) is not bool or not isfinite(row["score"]) or row["score"] <= 0.
            or type(row["misses"]) is not int or not 0 <= row["misses"] < 3):
        raise ValueError("Invalid practice play evidence")
    for key, shape in (("key", (WIDTH,)), ("controls", (LENGTH, 8))):
        t = row[key]
        if (not isinstance(t, torch.Tensor) or t.shape != shape or t.dtype != torch.float32
                or t.device.type != "cpu" or not t.isfinite().all()):
            raise ValueError("Invalid practice play data")
    cmd = row["controls"]
    if ((cmd.abs() > 1.).any() or not cmd.any() or (cmd[:, 5:] != cmd[:, 5:].bool()).any()):
        raise ValueError("Invalid practice play controls")


class PlayMemory:
    def __init__(self, update, saved=None):
        self.version = dict.fromkeys(MODES, 0)
        self.since = update
        self.rows = {m: [None]*SLOTS for m in MODES}
        self.counts = {m: {} for m in MODES}
        if saved is None:
            return
        self.since, self.rows, self.counts = saved["since"], saved["rows"], saved["counts"]
        if (saved["version"] != 1 or saved["kinds"] != KINDS
                or type(self.since) is not int or not 0 <= self.since <= update
                or set(self.rows) != set(MODES) or set(self.counts) != set(MODES)):
            raise ValueError("Invalid practice memory")
        for m, rows in self.rows.items():
            if len(rows) != SLOTS:
                raise ValueError("Invalid practice slot count")
            for kind, stats in self.counts[m].items():
                if (kind not in KINDS or (m == 1 and kind == "pass") or set(stats) != set(COUNTERS)
                        or any(type(n) is not int or n < 0 for n in stats.values())
                        or stats["successes"]+stats["failures"] > stats["uses"]
                        or stats["uses"] > stats["offers"] or 3*stats["retired"] > stats["failures"]):
                    raise ValueError("Invalid practice play counts")
            for i, row in enumerate(rows):
                if row is not None:
                    if KINDS[i//KEEP] not in self.counts[m]:
                        raise ValueError("Untracked practice play")
                    _validate(row, self.since, update)

    def state(self):
        return dict(version=1, kinds=KINDS, since=self.since, rows=deepcopy(self.rows),
                    counts=deepcopy(self.counts))

    def report(self):
        modes = {}
        for mode, records in self.counts.items():
            group = modes[str(mode)] = {}
            for kind, stats in records.items():
                kept = [self.rows[mode][i] for i in _slots(kind) if self.rows[mode][i] is not None]
                origin = max(kept, key=_rank)["update"] if kept else None
                group[kind] = dict(stats, kept=len(kept), fromUpdate=origin)
        return dict(since=self.since, modes=modes)

    def offer(self, size, update, kind, score, states, controls):
        if (size not in MODES or kind not in KINDS or (size == 1 and kind == "pass")
                or type(update) is not int or update < self.since or not isfinite(score) or score <= 0
                or states.shape != (LENGTH, INPUTS) or controls.shape != (LENGTH, 8)
                or not controls.any() or not _valid(states, controls)):
            return False
        rows, ids = self.rows[size], _slots(kind)
        key = torch.tensor(_approach(states[0]), dtype=torch.float32)
        used = [i for i in ids if rows[i] is not None]
        # Use the same compatibility radius as the live selector. A near-copy
        # competes with the old example even when other slots are still free.
        nearby = [i for i in used if (key-rows[i]["key"]).square().sum() < 1.]
        if nearby or len(used) == KEEP:
            slot = min(nearby or used, key=lambda i: _rank(rows[i]))
            # Once all three have transferred, a new best in a distinct
            # situation can still compete. Keep the two strongest proven
            # plays until it has had a chance to demonstrate transfer too.
            if rows[slot]["proven"]:
                if nearby or score <= max(rows[i]["score"] for i in used):
                    return False
            elif score <= rows[slot]["score"]:
                return False
        else:
            slot = next(i for i in ids if rows[i] is None)
        rows[slot] = dict(update=update, score=float(score), key=key, proven=False, misses=0,
                          controls=torch.tensor(controls, dtype=torch.float32))
        self.counts[size].setdefault(kind, dict.fromkeys(COUNTERS, 0))
        self.version[size] += 1
        return True

    def export(self, size):
        keys = torch.full((SLOTS, WIDTH), 1.e3)
        controls = torch.zeros((SLOTS, LENGTH, 8))
        for i, row in enumerate(self.rows[size]):
            if row is not None:
                keys[i].copy_(row["key"])
                controls[i].copy_(row["controls"])
        return keys, controls

    def review(self, size, batch, verified):
        """Score the old slot identities before admitting new examples.

        Rejections, interrupted runs, missing follow-through and unverified
        outcomes stay distinct. A failed team play alone cannot retire a move.
        """
        if not self.counts[size]:
            return
        from league_rewards import KEYS
        ids = batch.proposal
        first = (ids >= 0) & (ids < SLOTS) & batch.learner & (batch.movements[..., 11] == 0)
        starts, cars = first.nonzero(as_tuple=True)
        if not len(starts):
            return
        slots = ids[starts, cars]
        used = ~batch.policy[starts, cars]
        ticks = len(ids)
        steps = starts[:, None]+torch.arange(LENGTH, device=ids.device)
        t, c = steps.clamp_max(ticks-1), cars[:, None]
        run = ((ids[t, c] == slots[:, None]) & batch.learner[t, c] & ~batch.policy[t, c]
               & (batch.movements[t, c, 11].bool() == (steps > starts[:, None]))
               & (steps < ticks))
        # The selector stops on contact. In a new play the car can reach
        # the ball a few frames sooner. Accept that as an endpoint only if
        # the same sequence actually drove the last half or more to contact.
        # Keep the complete eight-frame verification window around the hit.
        run &= ~(batch.terminal[t, c].long().cumsum(-1) > batch.terminal[t, c].long())
        length = run.long().cumprod(-1).sum(-1)
        last = starts+(length-1).clamp_min(0)
        origin = last-LENGTH+1
        complete = ((length == LENGTH) | ((length >= LENGTH//2) & batch.touched[last, cars]
                    & (slots//KEEP != KINDS.index("recovery"))))
        won = torch.zeros_like(used)
        for kind, evidence in verified.items():
            if len(evidence):
                won |= ((slots//KEEP == KINDS.index(kind)) & (origin >= 0) & (origin < len(evidence))
                        & evidence[origin.clamp(0, len(evidence)-1), cars])
        won &= complete

        # Only count personal failures. An own goal must follow a touch by
        # this car in the sequence. A missed challenge settles 8 turns after
        # commitment, so the duel must have started inside the sequence.
        follow = last[:, None]+torch.arange(45, device=ids.device)
        f = follow.clamp_max(ticks-1)
        stop = batch.terminal[f, c] | ~batch.learner[f, c]
        live = (stop.long().cumsum(-1)-stop.long() == 0) & (follow < ticks) & batch.learner[f, c]
        own = (batch.credits[f, c, KEYS.index("ownGoal")] < 0.) & live
        missed = ((batch.credits[f, c, KEYS.index("challenge")] < 0.) & live
                  & (follow >= starts[:, None]+8) & (follow <= last[:, None]+8)
                  & ~batch.terminal[f, c])
        lost = complete & ~won & ((batch.touched[last, cars] & own.any(-1)) | missed.any(-1))
        outcomes = torch.stack((slots, used, won, lost), -1).tolist()
        for slot, chosen, success, failure in outcomes:
            stats = self.counts[size][KINDS[slot//KEEP]]
            stats["offers"] += 1
            stats["uses"] += chosen
            stats["successes"] += success
            stats["failures"] += failure
            row = self.rows[size][slot]
            if row is None:
                continue
            if success:
                row.update(proven=True, misses=0)
            elif failure:
                row["misses"] += 1
                if row["misses"] >= 3:
                    self.rows[size][slot] = None
                    stats["retired"] += 1
                    self.version[size] += 1
