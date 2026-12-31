"""Rehearse successful stretches of the driver's own replay-start practice."""
from collections import deque

import torch

from gpu_match import HZ
from league_branches import COPIES
from league_execution import button_mask
import league_intent
from league_play_lessons import driving_errors
from league_contact import TOUCH_SCALE
from league_rewards import KEYS


TICKS = 96
MAX_TICKS = 4*HZ
FOLLOW = 6


def _last(mask):
    tick = torch.arange(len(mask), device=mask.device)[:, None]
    return torch.where(mask, tick, -1).amax(0)


def _depth(x):
    return 5200.*x[..., 1]+10400.*x[..., 16]


def winners(info, rows, scores, credits, *, end, touches):
    """One winning focal seat at most per four-way matched training start.

    These are on-policy samples. Other cars share their random draws, but
    react to the changed field. No branch is a hand-scripted opponent or
    a deterministic reference. Demand an advantage in both match events and
    the driver's own realized return over a majority of the other runs.
    """
    if any(len(v) != TICKS for v in (rows, credits, scores, touches)):
        raise ValueError("Incomplete sequence comparison")
    device = end.device
    actors = torch.tensor(info.actors, device=device).repeat_interleave(COPIES)
    field = torch.arange(len(actors), device=device)
    side = actors//info.mode
    ids = field*2*info.mode+actors
    scored = torch.stack(scores)*(1-2*side)
    goal = scored.ne(0)
    live = goal.cumsum(0) == goal.long()
    result = (scored*live).sum(0)
    active, terminal, refined = (torch.stack([getattr(row, k) for row in rows]).index_select(1, ids)
                                 for k in ("active", "terminal", "refined"))
    # Never splice a respawn onto the setup or use a teammate's later result.
    # A first-half goal can suppress the final refinement command.
    intact = (~live | (active & (goal | (~terminal & refined)))).all(0)
    events = torch.stack(credits).masked_fill(~live[..., None, None], 0.)
    me = events[:, field, actors]
    total = me[..., 1:].sum((0, 2))  # Exclude shared team rewards.
    # Use affirmative actions as evidence. A rival spoiling its own shot
    # cannot create positive attacking evidence for our counterfactual.
    attack = sum(events[..., KEYS.index(k)].relu() for k in ("shot", "forcedSave", "chance", "pass", "assist"))
    # The pressure credit already requires sole control and new ground gained
    # in the attacking half. A single approach or brief touch isn't a carry.
    pressure = events[..., KEYS.index("pressure")]
    attacking = attack+pressure
    teams = attacking.view(TICKS, len(field), 2, info.mode).sum(-1)
    made, faced = teams[:, field, side], teams[:, field, 1-side]
    net = result+made.sum(0).clamp_max(.35)-faced.sum(0).clamp_max(.35)
    grouped = net.view(-1, COPIES)
    superior = ((net[:, None] > grouped.repeat_interleave(COPIES, 0)+.005) &
                (total[:, None] > total.view(-1, COPIES).repeat_interleave(COPIES, 0)+.005))
    better = (superior.sum(1) >= 2) & (net >= grouped.amax(1).repeat_interleave(COPIES))

    personal = attack[:, field, actors]
    pressing = pressure[:, field, actors] > 0
    tick = torch.arange(TICKS, device=device)[:, None]
    interrupted = torch.where(pressing, -1, tick).cummax(0).values
    carry = tick-interrupted >= 8
    attack_at = _last((personal > .005) | carry)
    # A goal alone never identifies who made it. Require the focal driver's
    # confirmed shot and last uncontested hit, or an actual assist. A team's
    # shot credit is capped, so another car's rebound might have no reward.
    hit = touches.any(-1) & live
    mine = touches[:, field, actors] & (touches.sum(-1) == 1) & live
    other = hit & ~mine
    shot_at = _last(me[..., KEYS.index("shot")] > 0)
    finish = ((shot_at >= 0) & (_last(mine) > _last(other)) & (shot_at > _last(other)) &
              (_last(goal & live)-shot_at <= 3*HZ))
    helped = (me[..., KEYS.index("assist")] > 0).any(0)
    scored_for_us = (result > 0) & (finish | helped)

    # A clearance must visibly change the ball's path out of a threatened
    # end. A save already has six safe intervals of physics confirmation.
    danger = (result < 0) | (faced.sum(0) >= .15)
    peers_in_trouble = (danger.view(-1, COPIES).sum(1) >= 2).repeat_interleave(COPIES)
    final = end[ids]
    saved_at = _last(me[..., KEYS.index("save")] > 0)
    # Measure from the hit itself, before any other car can supply the
    # clearance. A teammate moving the ball later cannot prove this touch.
    depth = _depth(torch.stack([r.x[:, :17] for r in rows]).index_select(1, ids))
    contact = _last(mine & (me[..., KEYS.index("touch")] > .005*TOUCH_SCALE) & (depth < -1000.))
    start = depth[contact.clamp_min(0), field]
    after = torch.cat((depth[1:], _depth(final)[None]))
    free = (other & (tick >= contact)).cumsum(0) == 0
    moved = (free & (tick >= contact) & (tick < contact+HZ) & (after-start >= 350.)).any(0)
    clear = (peers_in_trouble & (contact >= 0) & moved & (_depth(final)-start >= 350.) &
             (final[:, 19] >= 0.) & (faced.sum(0) == 0.))
    defense_at = torch.where(clear, torch.maximum(contact, saved_at), saved_at)
    defense = (defense_at > attack_at) & (result == 0)
    at = torch.where(defense, defense_at, attack_at)
    # A post-goal observation is already the next reset. For a non-goal,
    # reject a counterattack or an unresolved threat at the actual cutoff.
    counter = (faced > 0) | (me[..., KEYS.index("possession")] < 0.)
    sustained = ((result == 0) & (final[:, 27] < .5) & (_last(counter) < at)
                 & (at+FOLLOW < TICKS))
    stop = torch.minimum(at+FOLLOW+1, live.sum(0))
    spoiled = (me[..., KEYS.index("shot")] < 0).any(0)
    eligible = intact & better & ~spoiled & (scored_for_us | sustained) & (stop >= HZ)
    value = (net+.01*total.clamp(-1., 1.)).masked_fill(~eligible, -torch.inf)
    best = value.view(-1, COPIES).argmax(1)+field[::COPIES]
    # Transfer only a short list of indices, never the full rollout, to CPU.
    omit_mid = ~refined[stop.clamp_min(1)-1, field]
    selected = torch.stack((ids, stop, defense, omit_mid, eligible), 1)[best]
    return [(seat, stop, bool(block), bool(omit)) for seat, stop, block, omit, ok in selected.tolist() if ok]


class SequenceLessons:
    keys = ("groups", "attack", "defense", "ticks", "updates", "uses", "trainedTicks")

    def __init__(self, saved=None):
        self.counts = dict.fromkeys(self.keys, 0)
        if saved is not None:
            if (saved.keys() != self.counts.keys() or
                    any(type(n) is not int or n < 0 for n in saved.values())):
                raise ValueError("Invalid sequence lesson totals")
            self.counts.update(saved)
        # Checkpoints retain model updates and totals only. Keep a bounded,
        # short-lived queue for each role so attacks cannot crowd out saves.
        self.banks = {role: deque(maxlen=16) for role in ("attack", "defense")}

    def report(self):
        return dict(self.counts, hz=HZ, horizonMs=TICKS*1000//HZ, maxMs=MAX_TICKS*1000//HZ)

    @torch.no_grad()
    def collect(self, handover, rows, scores, credits, trajectory):
        if getattr(handover, "held_out", None) is not False or getattr(handover, "warmup", None) is not None:
            raise ValueError("Long lessons require a training replay")
        _, info = handover.prepared
        selected = winners(info, rows, scores, credits, **trajectory)
        self.counts["groups"] += len(info.actors)
        for seat, stop, block, omit in selected:
            clip = rows[max(0, stop-MAX_TICKS):stop]
            # Each command sees exactly its pre-action history. Only the final
            # midpoint can be absent, when a goal ended the first half-step.
            n = 2*len(clip)-int(omit)
            x = torch.stack([v[seat] for r in clip for v in (r.x, r.mid)][:n])
            past = torch.stack([r.past[seat] for r in clip])
            y = torch.stack([v[seat] for r in clip for v in (r.a, r.b)][:n]).clamp(-1., 1.)
            teach = button_mask(x[None], y[None, :, 5:])[0]
            # A missing state can prove neither a button event nor a quiet
            # interval. Keep the real buttons for conditioning analog inputs.
            commands = y.clone()
            commands[:, 5:].masked_fill_(~teach, torch.nan)
            timing = league_intent.simulated_commands(commands, 2*HZ)
            role = "defense" if block else "attack"
            self.banks[role].append((x, past, y, teach, timing, 0))
            self.counts[role] += 1
            self.counts["ticks"] += len(clip)

    def loss(self, student):
        batch = []
        for bank in self.banks.values():
            for _ in range(min(2, len(bank))):
                x, past, y, teach, timing, used = bank.popleft()
                batch.append((x, past.repeat_interleave(2, 0)[:len(x)], y, teach, timing))
                if used < 2:
                    bank.append((x, past, y, teach, timing, used+1))
        if not batch:
            return None
        sizes = [len(b[0]) for b in batch]
        x, history, target, teach, timing = (torch.cat(v) for v in zip(*batch))
        raw, hidden, plan = student.model(x, history, planning=True)
        controls = driving_errors(student, x, hidden, raw, target, teach)
        # Teach the timing of upcoming button presses and releases.
        # No future commands are inputs. Hide unobserved planning horizons.
        labels = torch.full_like(plan, torch.nan)
        labels[:, :league_intent.COMMANDS] = timing
        errors = controls+.55*league_intent.objective(plan, labels)
        # Equal weight per clip regardless of duration. Scale down a sparse
        # batch so a single exceptional trajectory can't dominate imitation.
        loss = sum(chunk.mean() for chunk in errors.split(sizes))/4
        return loss, len(batch), sum((size+1)//2 for size in sizes)

    def applied(self, uses, ticks):
        self.counts["updates"] += 1
        self.counts["uses"] += uses
        self.counts["trainedTicks"] += ticks
