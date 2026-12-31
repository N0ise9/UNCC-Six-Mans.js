"""Measured first-contact and team behavior targets for the world model.

Shape [origin, driver + 2 allies + 3 rivals, horizon, 24]. The first six
flags describe observed behavior and approximate intent.

0 Close on a contested ball.
1 Make the first touch on a direct shot line toward the opposing net.
2 Make the first touch on a non-shot line toward a moving teammate.
3 Approach a contested ball, then pull away before anyone hits it.
4 Rotate toward home and leave a teammate closer to the play.
5 Make the first unambiguous touch (including the control prefix).

Shot and pass lines estimate the initial trajectory. They do not imply a goal
or completed pass. Only the first toucher has continuous targets, all in the
observer's team frame: 6:9 outgoing ball velocity / 6000, 9:12 pre-contact
car velocity / 2300, 12:15 forward, 15:18 up, 18:21 ball minus car / 520
and 21:24 incoming ball velocity / 6000 at the last sample before the hit.
Absent seats, invalid horizons and uncertain first contacts are NaN.
Nothing here is a model input.
"""
import torch

from league_replay_air import _axes


WIDTH = 24


def replay_axes(q):
    norm = q.norm(dim=-1, keepdim=True)
    _, up, minus_front = _axes(q/norm.clamp_min(1.e-6)).unbind(-2)
    return torch.stack((-minus_front, up), 1).masked_fill(norm[:, None] < 1.e-6, torch.nan)


def _lines(cars, ball, hitter, side):
    """Project the post-hit tangent until a nearby receiver or goal plane.

    Exclude paths through the floor, roof or walls. A low rolling ball can
    follow the floor. Use only the hit frame, even for the shortest horizon.
    """
    x, y, z, vx, vy, vz = ball.unbind(-1)
    home = side[hitter]
    rolling = (z < 155.) & (vz.abs() < 220.)
    speed = (vx.square()+vy.square()).sqrt()
    t = (5120.-home*y)/(home*vy).clamp_min(1.)
    height = z+t*(vz-325.*t)
    peak = z+vz.clamp_min(0.).square()/1300.
    shot = ((home*vy > 500.) & (t > 0.) & (t <= 2.) & ((x+t*vx).abs() < 800.)
            & (rolling | ((height >= 90.) & (height < 550.) & ((vz > 650.*t) | (peak < 1955.)))))

    # Closest horizontal approach to each coasting teammate. Require
    # substantial travel toward the receiver rather than a nearby teammate
    # crossing the ball's path as it rolls away.
    offset = cars[..., :2]-ball[:, None, :2]
    relative = ball[:, None, 3:5]-cars[..., 3:5]
    eta = (offset*relative).sum(-1)/relative.square().sum(-1).clamp_min(1.)
    eta = eta.clamp(-1., 2.)
    projected = ball[:, None, :2]+eta[..., None]*ball[:, None, 3:5]
    altitude = z[:, None]+eta*(vz[:, None]-325.*eta)
    altitude = torch.where(rolling[:, None], z[:, None], altitude)
    receiver = (cars[..., 2]+eta*cars[..., 5]).clamp_min(17.)
    miss = (offset-relative*eta[..., None]).square().sum(-1)+(altitude-receiver).square()
    distance = offset.norm(dim=-1)
    ahead = (offset*ball[:, None, 3:5]).sum(-1) > .65*distance*speed[:, None]
    others = torch.arange(len(side), device=ball.device) != hitter[:, None]
    available = (others & (side == home[:, None]) & (distance > 500.) & ahead
                 & (eta > .12) & (eta < 1.6) & (miss < 325.**2)
                 & (projected[..., 0].abs() < 4003.) & (projected[..., 1].abs() < 5027.)
                 & ((vz[:, None] > 650.*eta) | (peak[:, None] < 1955.))
                 & (altitude >= 90.) & (altitude < 1955.))
    return shot, ~shot & (speed > 500.) & available.any(-1)


def _movement(start, initial_ball, middle, mid_ball, finish, final_ball, post, outgoing, label, side):
    """Use the car's own displacement to distinguish closing from waiting."""
    # Sample the halfway mark, the deadline and the actual first contact
    # if it occurred within this horizon. All coordinates are world-space.
    points = torch.stack((middle, finish, post[:, None, :, :3].expand_as(finish)), 2)
    balls = torch.stack((mid_ball, final_ball, outgoing[:, None, :3].expand_as(final_ball)), 2)
    gap = (balls[..., None, :]-points).norm(dim=-1)
    closed = (balls[..., None, :]-start[:, None, None]).norm(dim=-1)-gap
    # Native seats are contiguous by team. Compare against the nearest
    # player on the other team, including in 1v1.
    nearest = gap.unflatten(-1, (2, len(side)//2)).amin(-1)
    pressure = nearest.flip(-1).repeat_interleave(len(side)//2, -1)
    contest = (gap < 650.) & (pressure < 1000.) & (closed > 90.)
    challenge = contest[:, :, :2].any(2) | (contest[:, :, 2] & (label > 0)[..., None])

    # A near pass-through without braking or turning isn't a withdrawal.
    entered = middle-start[:, None]
    left = finish-middle
    mid_gap, end_gap = gap[:, :, 0], gap[:, :, 1]
    start_gap = (initial_ball[:, None]-start).norm(dim=-1)[:, None]
    abort = ((label == 0)[..., None] & (mid_gap < 1100.) & (pressure[:, :, 0] < 1450.)
             & (start_gap-mid_gap > 140.) & (closed[:, :, 0] > 140.)
             & (end_gap-mid_gap > 140.) & ((entered*left).sum(-1) < 0.)
             & ((finish-mid_ball[:, :, None]).norm(dim=-1)-mid_gap > 140.))
    closest = nearest[:, :, 1].repeat_interleave(len(side)//2, -1)
    rotate = ((start_gap < 2300.) & (end_gap > start_gap+150.) & (closest+200. < end_gap)
              & ((finish[..., 1]-start[:, None, :, 1])*side < -220.)
              & ((finish[..., 1]-final_ball[..., None, 1])*side < -200.)
              & ((finish-initial_ball[:, None, None]).norm(dim=-1) > start_gap+100.))
    return challenge, abort, rotate


def labels(cars, ball, field, tick, middle, finish, final_ball, axes, tokens, directions, event):
    """Gather each target from native seats, then apply the origin's slot order.

    cars and ball contain native positions and velocities [time, arena, ...].
    event gives the horizon-specific event class and one first-event index
    and hitter per origin. No event before a horizon means no contact there,
    regardless of whether (or who) the next event is after that deadline.
    """
    label, hit, hitter = event
    side = directions[:, 1]
    start = cars[tick, field, :, :3]
    post = cars[hit, field, :, :6]
    outgoing = ball[hit, field, :6]
    shot, passed = _lines(post, outgoing, hitter, side)
    challenge, abort, rotate = _movement(
        start, ball[tick, field, :3], cars[middle, field[:, None], :, :3],
        ball[middle, field[:, None], :3], finish, final_ball, post, outgoing, label, side)
    # Convert native motion flags to the same driver-relative order as the
    # observed tokens. A hit by an unmatchable car cannot become a no-touch.
    i = torch.arange(len(tick), device=tick.device)[:, None]
    moving = torch.stack((challenge, abort, rotate), -1)[i, :, tokens.clamp_min(0)]
    own = (tokens == hitter[:, None])[..., None] & (label > 0)[:, None]
    known = (label == 0) | own.any(1)
    flags = torch.stack((moving[..., 0], own & shot[:, None, None], own & passed[:, None, None],
                         moving[..., 1], moving[..., 2], own), -1).to(cars)
    flags.masked_fill_(~known[:, None, :, None] | (tokens < 0)[..., None, None], torch.nan)

    before = (hit-1).clamp_min(0)
    car = cars[before, field, hitter]
    offset = ball[before, field, :3]-car[:, :3]
    pose = torch.stack((outgoing[:, 3:6]/6000., car[:, 3:6]/2300., axes[:, 0],
                        axes[:, 1], offset/520., ball[before, field, 3:6]/6000.), 1)
    pose = (pose*directions[tokens[:, 0], None]).flatten(1)
    return torch.cat((flags, pose[:, None, None].masked_fill(~own[..., None], torch.nan)), -1)
