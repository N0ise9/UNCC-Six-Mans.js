"""Align replicated jump edges with the last decision before a measured impulse.

Only evidence from an already completed interval may update the observation.
The full pulse alignment needs future releases and is strictly target-only.
"""
import torch


def _evidence(rows, cars, jump):
    """Interval i uses only packets through i+1. Requires at least three rows."""
    dt = rows[1:, 0]-rows[:-1, 0]
    link = ((dt >= 1/120) & (dt <= .055) & (rows[1:, 2] == rows[:-1, 2])
            & (rows[1:, 4:7] == rows[:-1, 4:7]).all(-1))[:, None]
    pos = cars[..., :3]
    x, y, z = pos.abs().unbind(-1)
    clear = ((x < 3800) & (y < 4800) & (x+y < 7500) & (z < 1800)
             & ((pos-rows[:, None, 7:10]).square().sum(-1) > 300**2))
    nearby = (pos[:, :, None]-pos[:, None]).square().sum(-1) < 300**2
    clear &= nearby.sum(-1) == 1

    # A shifted press still needs a known release before it. Do not turn
    # a second press into a continued first jump or overwrite missing data.
    ready = link & clear[1:] & clear[:-1] & (jump[:-1] == 0) & (jump[1:] == 1)
    ready[0] = False
    ready[1:] &= link[:-1] & (jump[:-2] == 0)
    before, after = cars[:-1], cars[1:]
    dv = after[..., 3:6]-before[..., 3:6]
    horizontal = dv[..., :2].square().sum(-1)
    upright = (1-2*before[..., 6:8].square().sum(-1)) > .95
    rising = (before[..., 19:21] == 0) & (after[..., 19:21] == 1)
    launch = (ready & (before[..., 16] == 0) & (after[..., 16] == 1)
              & ~(after[..., 19:21] > .5).any(-1) & upright
              & (before[..., 2] >= 12) & (before[..., 2] <= 24)
              & (after[..., 2] > before[..., 2]) & (after[..., 2] < 80)
              & (before[..., 5].abs() < 90) & (after[..., 5] > 220)
              & (after[..., 5] < 430) & (horizontal < 260**2))

    # A dodge impulse alone cannot identify the stick axes. Require the
    # corresponding replicated rising edge as well as the physical impulse.
    vertical = (rising[..., 0] & upright & (dv[..., 2] > 200) & (dv[..., 2] < 365)
                & (horizontal < 190**2))
    dodge = (rising[..., 1] & (horizontal > 300**2) & (horizontal < 1100**2)
             & (dv[..., 2].abs() < 270))
    second = (ready & (before[..., 16] == 0) & (after[..., 16] == 0)
              & (before[..., 2] > 40) & (after[..., 2] > 40)
              & ~(before[..., 19:21] > .5).any(-1)
              & ((after[..., 19:21] > .5).sum(-1) == 1) & (vertical | dodge))
    return link, launch, second


def _pulse_prefix(cars, jump, link, launch):
    """Scan forward only. Cuts, missing flags and releases end the hold."""
    index = torch.arange(len(cars)-1, device=cars.device)[:, None]
    boundary = ~link | (cars[1:, :, 16] != 1)
    start = torch.where(launch | boundary, index, 0).T.contiguous().cummax(1).values.T
    released = link & (jump[1:] == 0)
    return index, boundary, start, released


def observed_jumps(rows, cars):
    """Report presses and releases observed by the END of each interval.

    A launch is visible as soon as the car rises. Its release is only
    knowable when it arrives, following an uninterrupted recorded hold.
    No later release can retroactively change what the driver saw.
    """
    if len(rows) < 3:
        empty = torch.zeros_like(cars[1:, :, 16], dtype=torch.bool)
        return empty, empty, empty[1:]
    flags = cars[..., 19:21]
    rise = ((flags[1:] > .5) & (flags[:-1] == 0)).any(-1)
    rise &= rows[1:, 2:3] == rows[:-1, 2:3]
    jump = cars[..., 16].clone()
    jump[1:].masked_fill_(rise, 1.)
    link, launch, second = _evidence(rows, cars, jump)
    _, _, start, released = _pulse_prefix(cars, jump, link, launch)
    release = launch.gather(0, start[:-1]) & released[1:]
    return launch, second, release


def mask_late_takeoffs(rows, x, actions, linked):
    """Ignore unresolved floor-launch timing in practice, never in benchmarks.

    A late first-jump flag can coincide with the *result* of the launch.
    If align could not move the complete pulse safely, teaching a wait on
    the ground and a new press once airborne would encourage a second jump.
    Keep the hold, any actual dodge and all observed history unchanged.
    """
    cars = rows[:, 16:].reshape(len(rows), -1, 21)
    before, after = cars[:-1], cars[1:]
    jump = actions[..., 5]
    px, py = after[..., 0].abs(), after[..., 1].abs()
    floor = ((x[:-1, :, 11] > .5) & (x[1:, :, 11] < .5) &
             (px < 3800.) & (py < 4800.) & (px+py < 7500.) &
             (before[..., 2] <= 32.) & (after[..., 2] < 80.))
    rising = ((before[..., 5].abs() < 140.) & (after[..., 5] > 220.) &
              (after[..., 5] < 430.) & (after[..., 5]-before[..., 5] > 160.))
    first = ((before[..., 16] == 0.) & (after[..., 16] == 1.) &
             (before[..., 19:21] == 0.).all(-1) & (after[..., 19:21] == 0.).all(-1))
    late = linked & floor & rising & first & (jump[:-1] == 0.) & (jump[1:] == 1.)
    jump[:-1].masked_fill_(late, torch.nan)
    jump[1:].masked_fill_(late, torch.nan)


@torch.no_grad()
def align(rows, cars, actions):
    """Move a late jump press back one packet only when the physics agrees.

    A replicated flag can also arrive *before* a car update. Keep that edge
    where it was recorded. Duplicate timestamps include CUDA graph padding.
    """
    n = len(rows)
    if n < 3:
        return actions
    jump = actions[..., 5]
    link, launch, second = _evidence(rows, cars, jump)

    # Match the release to the shifted onset for a measured hold. Scan
    # along time per seat. Unknown flags, cuts and padding stop the scan.
    index, boundary, start, released = _pulse_prefix(cars, jump, link, launch)
    stop = torch.where(boundary, index, n-2).T.contiguous().flip(1).cummin(1).values.flip(1).T
    # Only move a complete pulse. A cut, unknown button or adjacent dodge
    # instead of a release would otherwise create an extra held input.
    launch &= released.gather(0, stop)
    release = launch.gather(0, start[:-1]) & released[1:]

    out = actions.clone()
    out[:-1, :, 5].masked_fill_(launch | second, 1.)
    out[1:, :, 5].masked_fill_(second, 0.)
    out[1:-1, :, 5].masked_fill_(release, 0.)
    return out
