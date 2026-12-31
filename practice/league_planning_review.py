"""Independent two-second comparisons, separate from optimization data."""
from collections import Counter
from sys import float_info

import torch

from league_shadow import PLAYS


KINDS = ("ground", "aerial", "defense")
DECISIONS = ("origins", "changed", "won", "lost", "tied")
COUNTS = ("training", *DECISIONS, "rejected", "better", "equal", "worse", "missed")
TOLERANCE = .001


def _record(row):
    if (not isinstance(row, dict) or row.keys() != {*COUNTS, "regret"} or
            any(type(row[k]) is not int or row[k] < 0 for k in COUNTS)):
        raise ValueError("Invalid planner review counters")
    kept = row["origins"]-row["changed"]
    rejected = (PLAYS-1)*row["origins"]-row["changed"]
    regret = row["regret"]
    if (kept < 0 or row["won"]+row["lost"]+row["tied"] != row["changed"] or
            row["rejected"] != rejected or row["better"]+row["equal"]+row["worse"] != rejected or
            row["missed"] > min(kept, row["better"]) or
            row["better"] > (PLAYS-2)*row["changed"]+(PLAYS-1)*row["missed"] or
            type(regret) not in (float, int) or not 0 <= regret <= float_info.max or
            (not row["origins"] and regret) or (not regret and (row["better"] or row["lost"]))):
        raise ValueError("Inconsistent planner review counters")
    return dict(row, regret=float(regret))


def _kinds(values):
    kinds = tuple(values)
    if any(k not in KINDS for k in kinds):
        raise ValueError("Unknown planner scenario")
    return kinds


class Review:
    def __init__(self, saved=None):
        if saved is None:
            self.rows = {k: dict.fromkeys(COUNTS, 0) | {"regret": 0.} for k in KINDS}
        elif (isinstance(saved, dict) and saved.keys() == {"version", *KINDS}
              and type(saved["version"]) is int and saved["version"] == 1):
            self.rows = {k: _record(saved[k]) for k in KINDS}
        else:
            raise ValueError("Invalid planner review checkpoint")

    def state(self):
        return dict(version=1, **{k: row.copy() for k, row in self.rows.items()})

    def train(self, kinds):
        """Count matched training origins once each, regardless of copy count."""
        for kind, count in Counter(_kinds(kinds)).items():
            self.rows[kind]["training"] += count

    @torch.no_grad()
    def assess(self, kinds, choice, returns):
        """Report only actual changes to the legacy audit. Never count a rejected
        option as the planner's decision, even when it beats the selected play.
        """
        kinds = _kinds(kinds)
        n = len(kinds)
        if (not torch.is_tensor(choice) or not torch.is_tensor(returns) or
                choice.shape != (n,) or returns.shape != (n, PLAYS) or
                choice.dtype != torch.long or returns.dtype != torch.float32 or
                choice.device != returns.device):
            raise ValueError("Expected one choice and a return for every play per origin")
        # Use a mask to keep even malformed choices from indexing outside CUDA
        # tensors. Check the entire batch before updating any saved totals.
        pick = choice[:, None] == torch.arange(PLAYS, device=choice.device)
        delta = returns-returns.masked_fill(~pick, 0.).sum(1, keepdim=True)
        valid = pick.any(1) & delta.isfinite().all(1)
        # The driver is always the reference. A rejected play must be a
        # non-driver option. Include the driver in best-achievable regret.
        better = (delta[:, 1:] > TOLERANCE).sum(1)
        worse = (delta[:, 1:] < -TOLERANCE).sum(1)
        batch = torch.stack((valid, ~pick[:, 0], delta[:, 0] < -TOLERANCE,
                             delta[:, 0] > TOLERANCE, better, worse, delta.amax(1)), 1).tolist()
        if any(not line[0] for line in batch):
            raise ValueError("Invalid planner choice or held-out return")
        audit = dict.fromkeys(DECISIONS, 0)
        for k, line in zip(kinds, batch, strict=True):
            changed, won, lost, better, worse = map(int, line[1:-1])
            rejected = PLAYS-1-changed
            row = self.rows[k]
            decisions = (1, changed, won, lost, changed-won-lost)
            for key, count in zip(DECISIONS, decisions, strict=True):
                row[key] += count
                audit[key] += count
            row["rejected"] += rejected
            row["better"] += better
            row["equal"] += rejected-better-worse
            row["worse"] += worse
            row["missed"] += int(not changed and better > 0)
            row["regret"] += line[-1]
        return audit
