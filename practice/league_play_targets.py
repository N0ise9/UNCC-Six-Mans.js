"""Observable replay decisions and their consequences, used only as targets.

All operations run on the learner's device with fixed shapes. An unknown
outcome is NaN, never a negative example. No target is fed to the driver.
"""
import torch
from torch.nn import functional as F


COUNTERS = ("distinct", "setups", "contacts", "outcomes")
PRIORITY = len(COUNTERS)
LABELS = PRIORITY+1
# Local destination, velocity, heading, intercept/time and outgoing ball.
REGRESSION = 9+4+4
# Next toucher (self, ally, rival), approach, retreat, cover, turn away,
# jump, dodge, boost, slide, retained next touch and threat removed.
BINARY = 3+4+4+2
WIDTH = REGRESSION+BINARY


def _next(mask, idx, n):
    """First event at or after each row. n is the missing-event sentinel."""
    return torch.where(mask, idx, n).flip(0).cummin(0).values.flip(0)


def impacts(rows, gap):
    """Only credit an impulse near a single car and away from surfaces."""
    ball = rows[:, 7:10]
    vel = rows[:, 10:13]
    dt = rows[:, 0]-rows[:, 0].roll(1)
    dv = vel-vel.roll(1, 0)
    dv[:, 2] += 650.*dt
    impulse = ((dv.norm(dim=-1) > 200) & (rows[:, 2] == rows[:, 2].roll(1))
               & (dt > 0) & (dt <= .125))
    x, y, z = ball.abs().unbind(-1)
    clear = (x < 3950) & (y < 4970) & (x+y < 7850) & (z < 1890)
    bounce = ((z < 165) & (vel[:, 2].roll(1) < -90) & (vel[:, 2] > 0)
              & (dv[:, :2].norm(dim=-1) < dv[:, 2].abs()*.55))
    near = gap.topk(2, largest=False).values
    # A second nearby car also makes a later outcome ambiguous. Never
    # attribute a contested redirect or a bounce to the nearest driver.
    possible = impulse & (near[:, 0] < 325)
    certain = possible & clear & ~bounce & (near[:, 1] > 290)
    return (gap < 240) & certain[:, None], possible


def _masked(value, valid):
    return value.float().masked_fill(~valid, torch.nan)


def targets(rows, cars, gap, direction, contact, possible, dt, soon, later):
    """One row per player, including off-ball play and the opposing team."""
    n, c = gap.shape
    t = rows[:, 0].contiguous()
    segment = rows[:, 2]
    pos = cars[..., :3]
    ball = rows[:, 7:10]
    idx = torch.arange(n, device=rows.device)
    d = direction[:, 1]
    event = _next(possible, idx, n)
    hit = event.clamp_max(n-1)
    delay = t[hit]-t
    nearby = (event < n) & (delay <= 2.) & (segment[hit] == segment)
    observed = nearby & contact[hit].any(1)
    # No next-touch label if the recording cuts or a challenge is unclear.
    _, full = later(2.)
    race_valid = (observed | (~nearby & full))[:, None]
    own = contact[hit] & observed[:, None]
    same = ((contact[hit].float()*d).sum(-1, keepdim=True)*d > 0) & observed[:, None]
    opponent = observed[:, None] & ~same
    race = torch.stack((own, same & ~own, opponent), -1)
    race = _masked(race, race_valid[..., None])

    # Location and final facing relative to the car's original orientation.
    # Use the measured quaternion instead of treating steering as a heading.
    qx, qy, qz, qw = cars[..., 6:10].unbind(-1)
    k = 2/cars[..., 6:10].square().sum(-1).clamp_min(1.e-8)
    front = torch.stack((1-k*(qy*qy+qz*qz), k*(qx*qy+qw*qz), k*(qx*qz-qw*qy)), -1)
    up = torch.stack((k*(qx*qz+qw*qy), k*(qy*qz-qw*qx), 1-k*(qx*qx+qy*qy)), -1)
    basis = torch.stack((front, torch.linalg.cross(up, front), up), -1)
    end, valid = later(.75)
    delta = pos[end]-pos
    local = torch.stack((delta/1725., cars[end, :, 3:6]/2300., front[end]), -2) @ basis
    local = _masked(local.flatten(2), valid[:, None, None])
    point = (ball[hit, None]-pos)*direction/4600.
    arrival = _masked(torch.cat((point, delay[:, None, None].expand(-1, c, 1)/2), -1),
                      observed[:, None, None])

    # These are observed motions, not assertions about a player's thoughts.
    # Measure closing against the eventual ball location. Do not mistake a
    # ball rolling toward a stationary car for an active approach.
    mid, mid_ok = later(.35)
    gained = (ball[end, None]-pos).norm(dim=-1)-gap[end]
    closing = gained > 320
    retreat = (delta[..., 1]*d < -350) & ~closing
    behind = (pos[end, :, 1]-ball[end, None, 1])*d < -250
    cover = behind & (gap[end] < 3200) & (gap[end] > 650) & ~own
    feint = ((gap-gap[mid] > 250) & (gap[mid] < 1300) & (gap[end]-gap[mid] > 200)
             & (pos[mid]-pos).norm(dim=-1).gt(180) & (pos[end]-pos[mid]).norm(dim=-1).gt(180)
             & (~nearby | (delay > .75))[:, None])
    decisions = torch.stack((closing, retreat, cover, feint), -1)
    decisions = _masked(decisions, (valid & mid_ok)[:, None, None])

    # Button edges and landing mechanics are sparse. Teach their approach
    # without turning a held jump into multiple presses.
    inputs = cars[..., 14:21]
    before = inputs.roll(1, 0)
    contiguous = (segment == segment.roll(1)) & (idx > 0)
    changed = ((inputs != before) & inputs.isfinite() & before.isfinite())
    edge = changed[..., 2:] & (inputs[..., 2:] > .5) & contiguous[:, None, None]
    edges = torch.stack((edge[..., 0], edge[..., 3:].any(-1), edge[..., 1], edge[..., 2]), -1)
    # Look ahead by time rather than assuming every recording is 30 Hz.
    at, ok = later(.25)
    total = edges.to(torch.int32).cumsum(0, dtype=torch.int32)
    ready = (total[at]-total) > 0
    available = inputs[..., 2:].isfinite()
    available = torch.stack((available[..., 0], available[..., 3:].all(-1),
                             available[..., 1], available[..., 2]), -1)
    missing = (~available).to(torch.int32).cumsum(0, dtype=torch.int32)
    mechanics = _masked(ready, ok[:, None, None] & available & (missing[at] == missing))

    # Observe actual ball travel after contact. Stop credit at any intervening
    # touch (including ambiguous challenges), cut, or score reset.
    following = event.roll(-1)
    following[-1:].fill_(n)
    isolated = mid_ok & (following > mid)
    outcome = contact & isolated[:, None]
    travel = ball[mid]-ball
    incoming = rows[:, 11].roll(1)
    swing = ((travel[:, 1] - incoming*(t[mid]-t))[:, None]*d/1800.).clamp(-1., 1.)
    response = torch.cat((travel[:, None]*direction/2100., swing[..., None]), -1)
    consequence = _masked(response[hit], own[..., None] & isolated[hit, None, None])
    danger = (ball[:, 1:2]*d < -2500) & (incoming[:, None]*d < -450)
    relieved = (rows[mid, 11:12]*d >= 0) & (travel[:, 1:2]*d > 0)
    clear = _masked(relieved[hit], own & isolated[hit, None] & danger[hit])
    follow = following.clamp_max(n-1)
    second = ((following < n) & (segment[follow] == segment) & (t[follow]-t <= 1.5)
              & contact[follow].any(1))
    next_team = (contact[follow].float()*d).sum(-1, keepdim=True)*d > 0
    kept = _masked(next_team[hit], own & second[hit, None])

    # Keep every example. Emphasize rare approaches and input transitions,
    # with a smaller extra emphasis for observed favorable consequences.
    fresh = (cars[..., :13] != cars[..., :13].roll(1, 0)).any(-1) | ~contiguous[:, None]
    active = changed.any(-1) & contiguous[:, None]
    setup = soon & (dt > 0)
    positive = (outcome & ((swing > .2) | (danger & relieved))) | (contact & second[:, None] & next_team)
    priority = torch.where(fresh | active, 1., .45)
    priority = priority + .35*edges.any(-1) + .35*feint*valid[:, None]
    priority = priority + setup*(.6+.8*(1.-dt.clamp(0., 1.))) + .4*contact
    priority = priority + .5*(own & positive[hit] & (delay[:, None] <= 1.))
    info = torch.stack((fresh, setup, contact, outcome, priority), -1)
    return torch.cat((info, local, arrival, consequence, race, decisions, mechanics,
                      kept[..., None], clear[..., None]), -1)


def objective(prediction, labels):
    """Masked per-seat losses. Rare contact targets get their own denominators."""
    y = labels.nan_to_num()
    valid = labels.isfinite()
    reg = F.smooth_l1_loss(prediction[:, :REGRESSION], y[:, :REGRESSION], beta=.2,
                           reduction="none")*valid[:, :REGRESSION]
    logits = prediction[:, REGRESSION:]
    target = y[:, REGRESSION:]
    binary = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    binary = binary*valid[:, REGRESSION:]*(1.+target)
    return (reg[:, :9].mean(1)+reg[:, 9:13].mean(1)+reg[:, 13:].mean(1)
            +binary[:, :3].mean(1)+binary[:, 3:7].mean(1)+binary[:, 7:11].mean(1)
            +binary[:, 11:].mean(1))
