"""Select verified demonstrations on device. Only the winning windows leave it."""
import torch

from match_policy import BASE_WIDTH, N
from match_retention import FOLLOW, LENGTH, QUALITY, _valid


AFTER = 8  # half a second at 15 Hz to confirm a clear, won ball or stable landing
SELF = BASE_WIDTH + 19  # observer's own 19-value car record in the context block


def _past(rows):
    """Windows of executed decisions, indexed by the start of the demonstration."""
    return rows.unfold(0, LENGTH, 1)


def _future(rows):
    """Consequences begin after the last decision, never part of its input."""
    return rows[LENGTH:].unfold(0, AFTER, 1)


def _commands(batch):
    """Project 30 Hz execution onto the 15 Hz proposal interface when faithful."""
    first = batch.executed
    if not hasattr(batch, "mid_active"):
        return first, torch.zeros_like(batch.policy)
    # A button edge inside a decision can't be reproduced at the lower rate.
    # Equal-duration analog inputs can be averaged if each half is within .2
    # of the proposal and neither reverses a meaningful input in the other.
    # During a sustained steering test the executed action can differ
    # from the latent PPO draw. Only reproduce what reached physics.
    second = getattr(batch, "mid_executed", batch.mid_action).clamp(-1., 1.)
    a, b = first[..., :5], second[..., :5]
    reverse = (a*b < 0.) & (a.abs() > .1) & (b.abs() > .1)
    incompatible = (((a-b).abs() > .4) | reverse).any(-1)
    jump, boost, slide = (first[..., 5:] != second[..., 5:]).unbind(-1)
    # A boost toggle with an empty tank at both ends has no effect. A pad
    # pickup would leave fuel after just four ticks, so reject that case.
    fuel = batch.x[..., 10]
    dry = torch.nn.functional.pad((fuel[:-1] == 0.) & (fuel[1:] == 0.), (0, 0, 0, 1))
    incompatible |= jump | (boost & ~dry) | slide
    incompatible |= ~torch.isfinite(batch.mid_action).all(-1)
    active = batch.mid_active.bool()
    axes = torch.where(active[..., None], .5*(a+b), a)
    buttons = torch.stack((first[..., 5], first[..., 6].masked_fill(active & boost & dry, 0.),
                           first[..., 7]), -1)
    return torch.cat((axes, buttons), -1), active & incompatible


def _challenger(x):
    """Require a live opponent actually driving at the ball, in striking range."""
    rivals = x[..., 58:97].unflatten(-1, (3, 13))
    dx = (x[..., 15, None]-rivals[..., 1])*8200.
    dy = (x[..., 16, None]-rivals[..., 2])*10400.
    dz = ((x[..., 2]+x[..., 17])[..., None]-rivals[..., 3])*2050.
    distance = (dx.square()+dy.square()+dz.square()).sqrt()
    closing = (dx*rivals[..., 4]+dy*rivals[..., 5]+dz*rivals[..., 6])*2300.
    return ((rivals[..., 0] > .5) & (rivals[..., 11] < .5)
            & (distance < 530.) & (closing > 300.*distance)).any(-1)


def _league(x, commands, clean, sole, blocked, offer):
    # Observations are pre-step. A hit at t changes velocity at t+1.
    # Only use full follow-throughs, never the beginning of the next play.
    now = slice(LENGTH-1, -AFTER)
    after = slice(LENGTH, 1-AFTER)
    later = slice(LENGTH-1+AFTER, None)
    safe = clean[:-AFTER] & ~_future(blocked | x[..., 27].bool()).any(-1)
    ground = x[..., 11].bool()
    height = x[..., 2]*2050.
    up = x[..., SELF+11]
    velocity = x[..., 19]*6000.
    ball = 5200.*x[..., 1] + 10400.*x[..., 16]
    gain = ball[later]-ball[now]
    impulse = velocity[after]-velocity[now]
    # Contact alone is insufficient. Require the car to drive into the play,
    # add speed and send the ball upfield with no intervening touch or danger.
    delta = torch.stack((x[now, :, 15]*8200., x[now, :, 16]*10400., x[now, :, 17]*2050.), -1)
    approach = (x[now, :, 3:6]*delta).sum(-1)*2300.
    drove = safe & sole[now] & (approach > 200.*delta.norm(dim=-1))
    clear = (drove & (impulse > 400.) & (velocity[after] > 600.) & (gain > 300.)
             & (velocity[later] > 0.))
    threat = x[now, :, 27].bool()
    # A keeper can also redirect a shot safely past the post. Require an
    # outward impulse and a ball still moving wide after the entire follow-up.
    across = 4100.*x[..., 0]+8200.*x[..., 15]
    side = across[later].sign()
    wide = (drove & (impulse > 300.) & (across[later].abs() > 1300.)
            & (across[later].abs()-across[now].abs() > 450.)
            & ((x[after, :, 18]-x[now, :, 18])*6000.*side > 500.)
            & (x[later, :, 18]*6000.*side > 500.) & (gain > -250.))
    save = (clear | wide) & threat & (ball[now] < -2300.) & (velocity[now] < -500.)
    offer("save", save, impulse)
    active_air = (~ground & ((commands[..., 2:5].abs().amax(-1) > .2)
                             | (commands[..., 6].bool() & (x[..., 10] > 0.))))
    aerial = (clear & ~threat & ~ground[now] & (height[now] > 250.)
              & (height[now]+2050.*x[now, :, 17] > 320.)
              & (_past(active_air)[:-AFTER].sum(-1) >= 2))
    offer("aerial", aerial, gain+height[now])
    offer("challenge", clear & ~threat & ~aerial & _challenger(x[now]), gain)

    # Recoveries are a separate non-contact event. Require a tilted flight
    # with corrective inputs followed by sustained wheels-down forward speed.
    correct = ((commands[..., 2].abs() > .2) | (commands[..., 4].abs() > .2))
    tilted = ~ground & (height > 190.) & (up < .65) & correct
    rolling = ground & (up > .9) & (height < 70.)
    speed = (x[..., 3]*x[..., 6]+x[..., 4]*x[..., 7])*2300.
    recovery = (safe & ~blocked[now] & ~ground[now] & (x[now, :, 5] < 0.)
                & (_past(tilted)[:-AFTER].sum(-1) >= 2)
                & _future(rolling & (speed > 800.)).all(-1))
    offer("recovery", recovery, _future(speed).amin(-1))


@torch.no_grad()
def remember(memory, batch, size):
    """Keep at most one example per skill per training wave, never exam data."""
    hit = batch.touched.bool()
    ticks, seats = hit.shape
    if size not in (1, 2, 3) or seats % size or ticks <= LENGTH:
        raise ValueError("Invalid practice window")
    device = hit.device
    x = batch.x
    commands, incompatible = _commands(batch)
    team = hit.reshape(ticks, -1, size).sum(-1).repeat_interleave(size, dim=1)
    sole = hit & (team == 1) & ~batch.contested
    invalid = batch.conceded | x[..., 13].bool() | x[..., SELF+17].bool()
    if hasattr(batch, "learner"):
        # A flexible seat can switch between the learner and a frozen rival.
        invalid = invalid | ~batch.learner
    active = ((commands[..., 0].abs() > .15) | commands[..., 5].bool()
              | (commands[..., 6].bool() & (x[..., 10] > 0.))
              | (~x[..., 11].bool() & (commands[..., 2:5].abs().amax(-1) > .2)))
    clean = (~_past(invalid | batch.terminal | incompatible).any(-1)
             & _past(batch.policy & active).any(-1))
    # A rival's touch on the approach may be exactly what prompted the
    # response. Simultaneous or subsequent touches invalidate attribution.
    blocked = invalid | batch.contested | batch.terminal | (team > 0)
    candidates = {}

    def offer(kind, viable, score):
        values = torch.where(viable & torch.isfinite(score), score, -1.)
        candidates[kind] = values.flatten().max(0)

    # The very next contact or reset after the strike must be a clean goal.
    # A later goal cannot validate a deflection or a shot from another play.
    clock = torch.arange(ticks, device=device)[:, None]
    event = torch.where(blocked, clock, ticks).flip(0).cummin(0).values.flip(0)
    end = event[LENGTH:]
    seat = torch.arange(seats, device=device)
    clean_goal = batch.goals & batch.terminal & ~invalid & ~batch.contested & (team == 0)
    goal = (end < ticks) & clean_goal[end.clamp_max(ticks-1), seat]
    strike = slice(LENGTH-1, -1)
    speed = x[LENGTH:, :, 19]*6000.
    added = speed-x[strike, :, 19]*6000.
    shot = (clean[:-1] & sole[strike] & goal & (end-clock[strike] <= FOLLOW)
            & (speed > 1000.) & (added > 300.))
    offer("shot", shot, added)
    if hasattr(batch, "learner") and ticks >= LENGTH+AFTER:
        _league(x, commands, clean, sole, blocked, offer)

    # One small result per category on device. Avoid synchronizing between
    # decisions, seats or kinds. Gather copies so PPO observations stay intact.
    # One strike can both save and score. Prefer the strongest label when
    # Retention deduplicates their identical starts.
    kinds = sorted(candidates, key=QUALITY.get, reverse=True)
    scores, indices = (torch.stack(rows) for rows in zip(*(candidates[k] for k in kinds)))
    starts, players = indices // seats, indices % seats
    window = starts[:, None]+torch.arange(LENGTH, device=device)
    obs = x[window, players[:, None]]
    obs[..., BASE_WIDTH-N:BASE_WIDTH] = 0
    obs[..., -8:] = 0
    actions = commands[window, players[:, None]]
    before = memory.accepted
    states = obs.half().cpu().numpy()
    controls = actions.float().cpu().numpy()
    for kind, score, states_i, controls_i in zip(kinds, scores.tolist(), states, controls):
        if score > 0. and _valid(states_i, controls_i):
            memory.admit("autonomous", kind, states_i, controls_i)
    return memory.accepted-before
