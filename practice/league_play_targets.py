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


@torch.no_grad()
def emphasize_control(rows, actions, decisions):
    """Weight the approach and steering used in a proven moving possession."""
    from league_reconstruction import _links
    n, seats = actions.shape[:2]
    if n < 3:
        return
    t = rows[:, 0].contiguous()
    tick = torch.arange(n, device=rows.device)[:, None]
    seat = torch.arange(seats, device=rows.device)
    direction = 1.-2.*(seat >= seats//2).float()
    cars = rows[:, 16:].reshape(n, seats, 21)
    pos, velocity = cars[..., :3], cars[..., 3:6]
    ball, flight = rows[:, None, 7:10], rows[:, None, 10:13]
    dt = t-t.roll(1)
    linked = torch.cat((torch.zeros_like(tick[:1], dtype=torch.bool), _links(rows)))
    linked &= (ball-ball.roll(1, 0)).norm(dim=-1) <= 6100.*dt[:, None]+70.
    linked = linked & ((pos-pos.roll(1, 0)).norm(dim=-1) <= 2450.*dt[:, None]+70.)

    # Require one attributable impulse. Soft follow-up touches need no
    # minimum force. An ambiguous impulse, another nearby car, a reset or
    # losing proximity ends ownership until the next proven touch.
    hit = decisions[..., COUNTERS.index("contacts")].bool()
    incoming = flight.roll(1, 0)
    impulse = flight-incoming
    impulse[..., 2] += 650.*dt[:, None]
    event = impulse.norm(dim=-1) > 200.
    near = (pos-ball).norm(dim=-1) <= 290.
    close = (near & (near.sum(-1, keepdim=True) == 1) & linked & (rows[:, 6:7] == 0.)
             & pos.isfinite().all((1, 2))[:, None] & (flight[..., 1]*direction >= 0.)
             & ((velocity-flight).norm(dim=-1) <= 750.) & (~event | hit))
    # Do not teach a catch that diverts an existing shot on the other net.
    crossing = (5120.-ball[..., 1]*direction)/(incoming[..., 1]*direction).clamp_min(1.)
    shot = (crossing < 2.5) & ((ball[..., 0]+incoming[..., 0]*crossing).abs() < 920.)
    close &= ~(hit & shot)
    last = torch.where(hit, tick, -1).cummax(0).values
    lost = torch.where(~close, tick, -1).cummax(0).values
    owned = last > lost

    # Require both car and ball to actually advance together for 350 ms.
    # A parked car, a loop around the ball or a sideways flyby has no bonus.
    end = torch.searchsorted(t, t+.35).clamp_max(n-1)
    travel = ball[end, :, :2]-ball[..., :2]
    movement = pos[end, :, :2]-pos[..., :2]
    distance = torch.hypot((ball[..., 0].abs()-810.).relu(), 5120.-ball[..., 1]*direction)
    gain = ((travel[..., 1]*direction >= 100.) & (movement[..., 1]*direction >= 80.)
            & (distance-distance[end] >= 60.)
            & ((travel*movement).sum(-1) > .8*travel.norm(dim=-1)*movement.norm(dim=-1)))
    proven = owned & (lost[end] == lost) & ((t[end]-t >= .349)[:, None]) & gain
    carrying = torch.where(proven, end[:, None], -1).cummax(0).values > tick
    # Weight each action at most once. Include setup only if the next
    # contact is this driver's verified catch, with no intervening event.
    next_event = _next(event | ~linked, tick, n)
    at = next_event.clamp_max(n-1)
    setup = ((next_event < n) & (at > tick) & (t[at]-t[:, None] <= .4)
             & hit[at, seat] & proven[at, seat])
    decisions[..., PRIORITY].add_((1.5*carrying + .75*(setup & ~carrying))*actions.isfinite().any(-1))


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
    # Turning away is still an observed motion label. The geometry alone
    # cannot tell a useful fake challenge from repeatedly missing the ball.
    priority = priority + .35*edges.any(-1)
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
