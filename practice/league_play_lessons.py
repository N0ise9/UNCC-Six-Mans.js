"""Teach the driver from successful interventions in training matches only."""
from collections import deque

import torch

from league_design_lessons import control_loss, joint_raw
from league_execution import button_mask, transition_loss
from league_contact import TOUCH_SCALE
from league_rewards import KEYS
from league_shadow import SLOTS


def driving_errors(student, x, hidden, raw, target, teach):
    """One error per executed control, using only the axes that can act."""
    raw = joint_raw(student.model, hidden, raw, target[:, 5:])
    terms = control_loss(raw, target, student.bias)
    ground = x[:, 11] > .5
    steer = terms[:, 1]*ground
    air = terms[:, 2:5].sum(1)*(~ground | ((target[:, 5] > .5) & teach[:, 0]))
    buttons = (terms[:, 5:]*teach).sum(1)
    prior = x[:, -12:-9]
    margin = transition_loss(raw, student.bias, prior, target[:, 5:].masked_fill(~teach, torch.nan), prior)
    return terms[:, 0]+steer+.4*air+.65*buttons+.5*margin


def outcomes(capture, totals):
    """Return ranking targets and eligible demonstrations for the matched starts.

    Scoreboard returns already include both teams. Compare *realized* attacking
    events too, including a teammate's shot or an opponent's counterattack.
    Use the existing travel, possession, and six-tick save checks in Reward.
    Do not reward a predicted goal or treat surviving a demo as a save.
    """
    ids, keep = capture["ids"], capture["keep"]
    goals, valid, scored = (capture[k] for k in ("goals", "valid", "scored"))
    credits = capture["credits"]
    mode = credits.shape[2]//2
    # Every team keeps playing through a demo, but stop at the first goal.
    live = scored.cumsum(0) == scored.long()
    events = credits.view(len(credits), *ids.shape, 2, mode, -1)
    events = events.masked_fill(~live[..., None, None, None], 0.)
    # Record the individual mistake before summing. A prior shot or later
    # save cannot turn the car that spoiled the shot into a demonstration.
    spoiled = (events[..., KEYS.index("shot")] < 0).any(0)
    events = events.sum(0)
    groups, copies = torch.arange(len(ids), device=ids.device), torch.arange(ids.shape[1], device=ids.device)
    team = ids//mode % 2
    me = events[groups[:, None], copies, team, ids % mode]
    spoiled = spoiled[groups[:, None], copies, team, ids % mode]
    # The actual penalty is already in the offender's return. A canceled
    # shot can erase its team's shot/chance budget, never a separate pass
    # or a rival's deficit. A teammate may have taken the original shot.
    shots = events[..., KEYS.index("shot")]+events[..., KEYS.index("chance")]
    attack = sum(events[..., KEYS.index(k)] for k in ("forcedSave", "pass", "assist"))
    chances = (attack.sum(-1)+shots.sum(-1).relu()).clamp_max(.3)
    for_us = chances.gather(-1, team[..., None]).squeeze(-1)
    against = chances.sum(-1)-for_us
    # Match reward remains the independent test metric. While fitting give
    # verified opportunities more weight than incidental pickups/spacing.
    score = totals+(for_us-against)[keep]
    personal = (attack+shots.relu())[groups[:, None], copies, team, ids % mode]
    saved = me[..., KEYS.index("save")] > 0
    contributed = (me[..., KEYS.index("touch")] > 0) | (personal > 0) | saved
    goal = (goals > 0) & (goals[:, :1] <= 0) & contributed
    # Do not teach delaying an inevitable goal beyond the two-second test,
    # or copying a move simply because somebody else made a save.
    start, end = (capture["rows"][i].x[ids] for i in (0, -1))
    safe = end[..., 27] < .5
    # An early interception can erase the shot before save credit exists.
    # Require a useful touch, a real threat in the reference play and a
    # measured clearance from our end that isn't already coming back.
    def depth(x):
        return 5200.*x[..., 1]+10400.*x[..., 16]
    reference_threat = (goals[:, :1] < 0) | (against[:, :1] >= .15)
    cleared = ((depth(start) < -1000.) & (depth(end)-depth(start) >= 350.) & (end[..., 19] >= 0.) &
               (me[..., KEYS.index("touch")] > .005*TOUCH_SCALE) & (goals == 0) & (against == 0) & reference_threat)
    defense = (cleared | (saved & ((goals[:, :1] < 0) | ~saved[:, :1]))) & safe
    offense = (personal > .005) & (for_us > for_us[:, :1]+.005) & (against <= against[:, :1]) & safe
    # Every recorded main and refinement input must really have executed.
    fired = (torch.stack([row.refined[ids] for row in capture["rows"][:SLOTS//2]]).all(0) &
             valid[:SLOTS//2].all(0))
    complete = valid.all(0) | (scored & valid).any(0)
    usable = fired & complete & ~spoiled & (goals >= 0) & (goal | ((goals[:, :1] <= 0) & (defense | offense)))
    eligible = usable[keep] & (totals > totals[:, :1]+.005) & (score > score[:, :1]+.005)
    best = score.masked_fill(~eligible, -torch.inf).argmax(1)
    return score, best, defense[keep]


class PlayLessons:
    """A short, bounded rehearsal queue. Never replay evaluation decisions."""
    keys = ("attack", "defense", "generated", "updates", "uses")

    def __init__(self, saved=None):
        self.counts = dict.fromkeys(self.keys, 0)
        if saved is not None:
            if (saved.keys() != self.counts.keys() or
                    any(type(n) is not int or n < 0 for n in saved.values())):
                raise ValueError("Invalid play lesson totals")
            self.counts.update(saved)
        # Raw training observations are ephemeral. Persist the actual learned
        # policy and the counters, not another replay corpus.
        self.banks = {k: deque(maxlen=32) for k in self.keys[:3]}

    @torch.no_grad()
    def collect(self, probe, capture, pairs):
        if probe.held_out is not False:
            raise ValueError("Only matched training outcomes can teach driving")
        score, best, defense = outcomes(capture, pairs[-1])
        origins = (best != 0).nonzero().flatten()
        if len(origins):
            copies = best[origins]
            seats = capture["ids"][capture["keep"]][origins, copies]
            saved = defense[origins, copies].tolist()
            samples = capture["rows"][:SLOTS//2]
            x = torch.stack([v[seats] for row in samples for v in (row.x, row.mid)], 1)
            h = torch.stack([row.past[seats] for row in samples], 1)
            y = pairs[3][origins, copies-1]
            synthetic = getattr(probe, "warmup", None) is not None
            for i, block in enumerate(saved):
                key = "generated" if synthetic else ("defense" if block else "attack")
                self.banks[key].append((x[i].clone(), h[i].clone(), y[i].clone(), 0))
                self.counts[key] += 1
        return (*pairs[:-1], score)

    def loss(self, student):
        # Maintain varied real examples, even if a generated exercise is much
        # more plentiful. Each demonstrated choice is rehearsed at most four
        # times. There is no feedback from predicted scores or planner picks.
        a, d, generated = self.banks.values()
        n = min(8, len(a))+min(8, len(d))
        if n < 4:
            return None
        batch = []
        for bank, limit in ((a, 8), (d, 8), (generated, n//2)):
            for _ in range(min(len(bank), limit)):
                x, h, y, used = bank.popleft()
                batch.append((x, h, y))
                if used < 3:
                    bank.append((x, h, y, used+1))
        x, history, target = (torch.cat(v) for v in zip(*batch))
        # Midpoint and main tick share the same pre-action memory. Recompute
        # hidden states with the current driver, including its action heads.
        raw, hidden = student.model(x, history.repeat_interleave(2, 0))
        teach = button_mask(x.view(len(batch), SLOTS, -1), target[:, 5:].view(len(batch), SLOTS, 3))
        return driving_errors(student, x, hidden, raw, target, teach.flatten(0, 1)).mean(), len(batch)

    def applied(self, size):
        self.counts["updates"] += 1
        self.counts["uses"] += size
