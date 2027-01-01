"""Offline control targets for the architecture trials.

Future packets belong only on the target side. The actor, including its
previous-control history, must always use the unmodified replay observations.
"""
import torch

from league_replay_air import _axes, _dot, solve_flight


def _clear(rows, cars, *, minimum=60.):
    """Reject ambiguous momentum changes near surfaces, vehicles and the ball."""
    p = cars[..., :3]
    x, y, z = p.abs().unbind(-1)
    near = (p[:, :, None]-p[:, None]).square().sum(-1) < 300**2
    return ((x < 3800) & (y < 4800) & (x+y < 7500) & (z < 1810)
            & (p[..., 2] > minimum) & (near.sum(-1) == 1)
            & ((p-rows[:, None, 7:10]).square().sum(-1) > 280**2)
            & ((cars[..., 6:10].square().sum(-1)-1).abs() < .002))


def _flight_mask(rows, cars, clear, linked):
    """Include lower takeoffs and ongoing free flight after a double jump.

    A neutral second jump does not lock the air controls. Its impulse still
    fails the linear acceleration test. A directional flip locks pitch for
    nearly a second. Block the torque window and allow for network delay.
    """
    active = cars[..., 20] > .5
    start = active.clone()
    start[1:] &= ~active[:-1] | ~linked
    tick = rows[:, :1]
    prior = torch.where(start, tick, -torch.inf).T.contiguous().cummax(1).values.T
    future = torch.where(start, tick, torch.inf).T.contiguous().flip(1).cummin(1).values.flip(1).T
    return (clear & (tick-prior > 1.) & (future-tick > .1)
            & (cars[..., 10:13].square().sum(-1) < 5.2**2))


def _links(frames, *, allow_kickoff_end=False):
    dt = frames[1:, :1]-frames[:-1, :1]
    same_kickoff = frames[1:, 6:7] == frames[:-1, 6:7]
    if allow_kickoff_end:
        # The first touch ends the kickoff inside the same physical play.
        # A new kickoff always starts a separate scene.
        same_kickoff |= (frames[:-1, 6:7] == 1.) & (frames[1:, 6:7] == 0.)
    return ((dt > 0.) & (dt <= .055)
            & (frames[1:, 2:3] == frames[:-1, 2:3])
            & (frames[1:, 4:6] == frames[:-1, 4:6]).all(-1, keepdim=True)
            & same_kickoff)


def steering_intervals(rows):
    """Replicated steer for the interval *ending* at each measured pose.

    At an observed turn onset the replicated yaw rate generally already
    reflects the new steer. Use this byte as the completed command, just
    as for the boost flag. Cuts and missing controls have no signed prior.
    """
    steer = rows[:, 16:].view(len(rows), -1, 21)[..., 15]
    observed = torch.full_like(steer, torch.nan)
    observed[1:] = torch.where(_links(rows) & (steer[1:].abs() <= 1.), steer[1:], torch.nan)
    return observed


def _presses(cars, actions, clear, linked, dt):
    """Find a second press and its *effective* stick direction.

    A dodge heading depends on -pitch and yaw+roll, not their individual
    magnitudes. Return one equivalent command in the unit disc with roll
    neutral. Never infer a direction from a button alone. The result is a
    target only on the single aligned press, never the following flip.
    """
    a, b = cars[:-1], cars[1:]
    marker = cars[..., 19:21]
    rise = (marker[1:] == 1) & (marker[:-1] == 0) & linked[..., None]
    # A late flag was moved back by league_replay_mechanics.align. A flag
    # on the starting packet can also precede the visible impulse.
    event = rise.clone()
    event[1:] |= rise[:-1]
    eligible = (linked & clear[:-1] & clear[1:]
                & (a[..., 16] == 0) & (b[..., 16] == 0)
                & (a[..., 10:13].square().sum(-1) < 3.5**2)
                & (b[..., 3:6].square().sum(-1) < 2275**2))
    press = actions[:-1, :, 5] == 1
    press[:1] = False
    press[1:] &= linked[:-1] & (actions[:-2, :, 5] == 0)

    # Remove gravity and typical airborne acceleration, then invert the
    # simulator's yaw-plane impulse with its speed and reverse modifiers.
    axes = _axes(a[..., 6:10])
    front, up = -axes[..., 2, :], axes[..., 1, :]
    plane = front[..., :2]
    length = plane.norm(dim=-1)
    facing = plane / length.clamp_min(.01)[..., None]
    right = torch.stack((-facing[..., 1], facing[..., 0]), -1)
    drive = b[..., 14].nan_to_num() * (200./3.) + (b[..., 17] > .5) * (2975./3.)
    delta = b[..., 3:6]-a[..., 3:6] - (dt*drive)[..., None]*front
    delta[..., 2] += 650.*dt
    speed = _dot(a[..., 3:6], front)
    ratio = speed.abs()/2300.
    along = _dot(delta[..., :2], facing)
    backwards = torch.where(speed.abs() < 100., along < 0., (along >= 0.) != (speed >= 0.))
    forward = along / torch.where(backwards, (500.*16./15.)*(1.+1.5*ratio), 500.)
    lateral = _dot(delta[..., :2], right)/(500.*(1.+.9*ratio))
    norm = torch.hypot(forward, lateral)
    # Independently require angular acceleration in the expected direction.
    # Contacts, stall inputs, clipped velocities and uncertain cancels are
    # preferable as missing labels to training on a guessed stick direction.
    turn = b[..., 10:13]-a[..., 10:13]
    torque = -front*lateral[..., None]-axes[..., 0, :]*forward[..., None]
    consistent = _dot(turn, torque) > .88*norm*turn.norm(dim=-1).clamp_min(2.)
    dodge = (eligible & (a[..., 19] == 0) & (b[..., 19] == 0) & (length > .8)
             & (delta[..., 2].abs() < 100.) & (norm > .84) & (norm < 1.16)
             & consistent)
    neutral = (eligible & (a[..., 20] == 0) & (b[..., 20] == 0)
               & ((delta-up*(875./3.)).norm(dim=-1) < 65.))
    direction = torch.stack((-forward, lateral, torch.zeros_like(norm)), -1)
    command = direction/norm.clamp_min(.01)[..., None]
    # A car body can repeat while its dodge bit has already arrived. Read
    # the first distinct body's impulse, never a later one after a change.
    # Preserve the original decision timestamp and its recorded orientation.
    repeat = (eligible & (a[..., :13] == b[..., :13]).all(-1)
              & (actions[1:, :, 5] == 0) & (marker[1:] == marker[:-1]).all(-1))
    physical = (neutral.clone(), dodge.clone())
    measured_command = command.clone()
    elapsed = dt.clone()
    for lag in (1, 2):
        if len(a) <= lag:
            break
        elapsed[:-lag] += dt[lag:]
        if lag > 1:
            repeat[:-lag] = repeat[:-lag] & repeat[lag-1:-1]
        valid = repeat[:-lag] & (elapsed[:-lag] <= .12)
        for kind, measured in enumerate((neutral, dodge)):
            extra = (valid & physical[kind][lag:] & (a[lag:, :, 19+kind] == 1)
                     & (b[lag:, :, 19+kind] == 1))
            measured[:-lag] |= extra
            if kind == 1:
                command[:-lag] = torch.where(extra[..., None], measured_command[lag:], command[:-lag])
    dodge &= press & event[..., 1] & ~event[..., 0]
    neutral &= press & event[..., 0] & ~event[..., 1]
    return torch.where(neutral[..., None], 0., command), neutral | dodge


@torch.no_grad()
def reconstruct(frames, actions, *, inverse=None):
    """Return a new [time, seat, 8] target tensor. Missing controls are NaN."""
    if (frames.ndim != 2 or frames.shape[1] not in (58, 100, 142)
            or actions.shape != (len(frames), (frames.shape[1]-16)//21, 8)):
        raise ValueError("Expected native Soccar rows and unflattened control labels")
    out = actions.clone()
    # The reader already debits the current active flag from the fuel in
    # this row. Predicting that same flag rewards reading the fuel delta.
    # Predict the action of the interval starting now, never across a cut.
    out[..., 6].fill_(torch.nan)
    if len(frames) < 2:
        return out
    cars = frames[:, 16:].reshape(len(frames), -1, 21)
    dt = frames[1:, :1]-frames[:-1, :1]
    linked = _links(frames)
    boost = cars[1:, :, 17]
    out[:-1, :, 6] = torch.where(linked & ((boost == 0) | (boost == 1)), boost, torch.nan)

    # Many quick dodges start below the free-flight solver's 60 uu floor.
    # Admit those only for verified impulses on an upright airborne car,
    # retaining the stricter clearance for every free-flight estimate.
    clear = _clear(frames, cars, minimum=40.)
    high = cars[..., 2] > 60.
    upright = (1.-2.*cars[..., 6:8].square().sum(-1)) > .98
    free = _flight_mask(frames, cars, clear & high, linked)
    air = solve_flight(frames, cars, free)
    # Use only fits consistent with both the displacement and the attitude
    # change measured over the same unique packet interval.
    # A flight fit is never evidence for the direction of a new press.
    start = actions[..., 5] == 1
    start[1:] &= actions[:-1, :, 5] != 1
    air.masked_fill_(start[..., None], torch.nan)
    command, measured = _presses(cars, actions, clear & (high | upright), linked, dt)
    out[..., 2:5] = air
    out[:-1, :, 2:5] = torch.where(measured[..., None], command, air[:-1])
    if inverse is not None:
        # Both solvers require the very same uninterrupted flight intervals.
        # Avoid repeating the pairwise collision and directional flip scans.
        return inverse.apply(frames, out, masks=(linked, free))
    return out
