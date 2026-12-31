"""Independent two-second comparisons, separate from optimization data."""
from collections import Counter
from sys import float_info

import torch

from league_shadow import PLAYS


KINDS = ("ground", "aerial", "defense", "replayDefense", "replayAttack", "replayPressure")
DECISIONS = ("origins", "changed", "won", "lost", "tied")
COUNTS = ("training", *DECISIONS, "rejected", "better", "equal", "worse", "missed")
IMPACT = ("origins", "changed", "goalsFor", "goalsAgainst", "driverFor", "driverAgainst",
          "prevented", "conceded", "created", "lost", "avoidable")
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


def _impact(row, total):
    if (not isinstance(row, dict) or row.keys() != {*IMPACT, "gain", "loss"} or
            any(type(row[k]) is not int or row[k] < 0 for k in IMPACT) or
            any(type(row[k]) not in (float, int) or not 0 <= row[k] <= float_info.max
                for k in ("gain", "loss"))):
        raise ValueError("Invalid planner impact counters")
    n, changed = row["origins"], row["changed"]
    made, allowed = row["goalsFor"], row["goalsAgainst"]
    before, against = row["driverFor"], row["driverAgainst"]
    if (changed > min(n, total["changed"]) or n-changed > total["origins"]-total["changed"] or
            (not changed and (row["gain"] or row["loss"])) or made+allowed > n or before+against > n or
            made-row["created"] != before-row["lost"] or row["created"] > made or
            allowed-row["conceded"] != against-row["prevented"] or
            not row["conceded"] <= row["avoidable"] <= allowed or
            max(row["prevented"], row["created"])+max(row["conceded"], row["lost"]) > changed):
        raise ValueError("Inconsistent planner impact counters")
    return row.copy()


class Review:
    def __init__(self, saved=None):
        self.rows = {k: dict.fromkeys(COUNTS, 0) | {"regret": 0.} for k in KINDS}
        self.impact = {k: dict.fromkeys(IMPACT, 0) | {"gain": 0., "loss": 0.} for k in KINDS}
        if saved is None:
            return
        # Older audits measured signs and regret only. Never treat them as
        # zero-goal tests when calculating the new paired rates.
        keys = set(saved) if isinstance(saved, dict) else set()
        legacy = {"version", *KINDS[:3]}
        variants = (legacy, {"version", *KINDS[:4], "impact"},
                    {"version", *KINDS, "impact"})
        if (keys not in variants
                or type(saved["version"]) is not int or saved["version"] != 1):
            raise ValueError("Invalid planner review checkpoint")
        self.rows.update({k: _record(saved[k]) for k in KINDS if k in saved})
        if "impact" in saved:
            data = saved["impact"]
            if not isinstance(data, dict) or data.keys() != keys-{"version", "impact"}:
                raise ValueError("Invalid planner impact checkpoint")
            self.impact.update({k: _impact(data[k], self.rows[k]) for k in data})

    def state(self):
        return dict(version=1, impact={k: row.copy() for k, row in self.impact.items()},
                    **{k: row.copy() for k, row in self.rows.items()})

    def train(self, kinds):
        """Count matched training origins once each, regardless of copy count."""
        for kind, count in Counter(_kinds(kinds)).items():
            self.rows[kind]["training"] += count

    @torch.no_grad()
    def assess(self, kinds, choice, returns, *, goals=None):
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
        stats = (~pick[:, 0], delta[:, 0] < -TOLERANCE,
                 delta[:, 0] > TOLERANCE, better, worse, delta.amax(1))
        if goals is not None:
            if (not torch.is_tensor(goals) or goals.shape != returns.shape or goals.device != returns.device
                    or goals.dtype != torch.long):
                raise ValueError("Expected one goal outcome per play")
            valid &= ((goals >= -1) & (goals <= 1)).all(1)
            # +1 for a goal, -1 for a concession. A rejected option can
            # reveal a missed save, never a goal saved by the chosen play.
            chosen = goals.masked_fill(~pick, 0).sum(1)
            stats += (-delta[:, 0], goals[:, 0], chosen, (chosen < 0) & (goals >= 0).any(1))
        batch = torch.stack((valid, *stats), 1).tolist()
        if any(not line[0] for line in batch):
            raise ValueError("Invalid planner choice or held-out return")
        audit = dict.fromkeys(DECISIONS, 0)
        for k, line in zip(kinds, batch, strict=True):
            changed, won, lost, better, worse = map(int, line[1:6])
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
            row["regret"] += line[6]
            if goals is not None:
                net, driver, chosen, avoidable = line[7:]
                impact = self.impact[k]
                impact["origins"] += 1
                impact["changed"] += changed
                impact["gain"] += max(net, 0.)
                impact["loss"] += max(-net, 0.)
                impact["goalsFor"] += chosen > 0
                impact["goalsAgainst"] += chosen < 0
                impact["driverFor"] += driver > 0
                impact["driverAgainst"] += driver < 0
                impact["prevented"] += driver < 0 <= chosen
                impact["conceded"] += chosen < 0 <= driver
                impact["created"] += driver <= 0 < chosen
                impact["lost"] += chosen <= 0 < driver
                impact["avoidable"] += int(avoidable)
        return audit
