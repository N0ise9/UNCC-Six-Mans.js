"""Align replicated jump edges with the last decision before a measured impulse.

This is target construction only. Never use these labels for previous inputs,
which must be known at the time of the decision.
"""
import torch


@torch.no_grad()
def align(rows, cars, actions):
    """Move a late jump press back one packet only when the physics agrees.

    A replicated flag can also arrive *before* a car update. Keep that edge
    where it was recorded. Duplicate timestamps include CUDA graph padding.
    """
    n = len(rows)
    if n < 3:
        return actions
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
    jump = actions[..., 5]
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

    # Match the release to the shifted onset for a measured hold. Scan
    # along time per seat. Unknown flags, cuts and padding stop the scan.
    index = torch.arange(n-1, device=rows.device)[:, None]
    boundary = ~link | (after[..., 16] != 1)
    start = torch.where(launch | boundary, index, 0).T.contiguous().cummax(1).values.T
    stop = torch.where(boundary, index, n-2).T.contiguous().flip(1).cummin(1).values.flip(1).T
    # Only move a complete pulse. A cut, unknown button or adjacent dodge
    # instead of a release would otherwise create an extra held input.
    released = link & (jump[1:] == 0)
    launch &= released.gather(0, stop)
    release = launch.gather(0, start[:-1]) & released[1:]

    # The second press is a one-decision target derived from a rising
    # double-jump or dodge flag. A dodge impulse alone cannot identify the
    # stick axes, so leave those targets untouched.
    vertical = (rising[..., 0] & upright & (dv[..., 2] > 200) & (dv[..., 2] < 365)
                & (horizontal < 190**2))
    dodge = (rising[..., 1] & (horizontal > 300**2) & (horizontal < 1100**2)
             & (dv[..., 2].abs() < 270))
    second = (ready & (before[..., 16] == 0) & (after[..., 16] == 0)
              & (before[..., 2] > 40) & (after[..., 2] > 40)
              & ~(before[..., 19:21] > .5).any(-1)
              & ((after[..., 19:21] > .5).sum(-1) == 1) & (vertical | dodge))
    out = actions.clone()
    out[:-1, :, 5].masked_fill_(launch | second, 1.)
    out[1:, :, 5].masked_fill_(second, 0.)
    out[1:-1, :, 5].masked_fill_(release, 0.)
    return out
