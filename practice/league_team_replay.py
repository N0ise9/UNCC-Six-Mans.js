"""Emphasize the two players' approaches to productive replay passes."""
import torch

import league_play_targets as play
from league_reconstruction import _links


@torch.no_grad()
def emphasize(rows, actions, decisions, portion, counters):
    """Future evidence may change imitation priority only, never driver inputs."""
    n, seats = actions.shape[:2]
    if seats == 2 or n < 3:
        return
    t = rows[:, 0].contiguous()
    i = torch.arange(n, device=rows.device)
    car = rows[:, 16:].view(n, seats, 21)
    ball, velocity = rows[:, 7:10], rows[:, 10:13]
    dt = t-t.roll(1)
    cut = torch.cat((torch.ones_like(i[:1], dtype=torch.bool), ~_links(rows)[:, 0]))
    cut |= (ball-ball.roll(1, 0)).norm(dim=-1) > 6100.*dt+70.
    segment = cut.long().cumsum(0)

    # Use the same unambiguous, off-surface touches as the normal replay
    # labels. Any intervening impulse, even an unattributed bounce, breaks
    # the link. Never search past an opposing touch for a convenient receiver.
    contact = decisions[..., play.COUNTERS.index("contacts")].bool()
    dv = velocity-velocity.roll(1, 0)
    dv[:, 2] += 650.*dt
    impulse = dv.norm(dim=-1) > 200.
    event = impulse | cut
    following = play._next(event, i, n).roll(-1)
    following[-1] = n
    receive = following.clamp_max(n-1)
    previous = torch.where(event, i, -1).cummax(0).values.roll(1)
    seat = (contact.long()*torch.arange(seats, device=rows.device)).sum(-1)
    team = seat//(seats//2)
    sign = 1-2*team

    # Both players must drive to the eventual contact. Reject a car that
    # merely happened to be in the path of the ball or teleported into it.
    earlier = torch.searchsorted(t, t-.22)
    now, then = car[i, seat, :3], car[earlier, seat, :3]
    distance = (ball-then).norm(dim=-1)-(ball-now).norm(dim=-1)
    active = (contact.any(-1) & (distance > 40.) & (rows[:, 6] == 0.)
              & (t-t[earlier] >= .15) & (segment[earlier] == segment)
              & ((now-then).norm(dim=-1) < 2450.*(t-t[earlier])+80.))

    # Compare the release direction to the measured flight, which must
    # travel into a teammate's path without going back toward the home net.
    flight = ball[receive, :2]-ball[:, :2]
    length = flight.norm(dim=-1)
    speed = velocity[:, :2].norm(dim=-1)
    delay = t[receive]-t
    directed = ((length > 550.) & (speed > 500.) & (flight[:, 1]*sign >= -80.)
                & ((flight*velocity[:, :2]).sum(-1) > .85*length*speed)
                & (delay >= .18) & (delay <= 2.))

    # Require observed upfield travel for 350 ms after a productive second
    # touch, plus a positive change over simply letting the ball coast.
    # The ordinary labels already mask ambiguous and incomplete outcomes.
    after = torch.searchsorted(t, t+.35).clamp_max(n-1)
    outcome = decisions[i, seat, play.LABELS+13:play.LABELS+17]
    useful = ((following > after) & (segment == segment[after])
              & (outcome[:, 1] > .10) & (outcome[:, 3] > .025))
    sent = (active & active[receive] & useful[receive] & directed & (following < n)
            & (segment == segment[receive]) & (team == team[receive]) & (seat != seat[receive]))
    caught = (previous >= 0) & sent[previous] & (following[previous] == i)

    # At most one increment per timestamp and seat, even in a quick relay.
    # Exclude collision frames and controls with no trustworthy label.
    target = contact & (sent | caught)[:, None]
    next_hit = play._next(target, i[:, None], n)
    at = next_hit.clamp_max(n-1)
    weighted = ((next_hit < n) & (i[:, None] < at) & (t[at]-t[:, None] <= .7)
                & (segment[at] == segment[:, None]) & actions.isfinite().any(-1))
    decisions[..., play.PRIORITY].add_(1.5*weighted)
    passes, frames = torch.stack((sent[portion].sum(), weighted[portion].sum())).tolist()
    counters["passes"] += passes
    counters["frames"] += frames
