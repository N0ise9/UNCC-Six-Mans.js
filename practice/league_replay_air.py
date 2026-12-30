"""Infer average controls over clean, free-flight replay intervals only.

These are inverse dynamics targets, never observations or raw human inputs.
The estimate stored at t uses the transition to the next distinct car packet.
"""
import math
from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _air_coefficients(device):
    return tuple(torch.tensor(row, device=device, dtype=torch.float32)
                 for row in ((30., 20., 50.), (130., 95., 400.), (1., 1., 0.)))


def _axes(q):
    x, y, z, w = q.unbind(-1)
    forward = torch.stack((1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)), -1)
    right = torch.stack((2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)), -1)
    up = torch.stack((2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)), -1)
    # Positive pitch tips the nose up, positive roll lowers the right side.
    return torch.stack((-right, up, -forward), -2)


def _dot(a, b):
    return (a*b).sum(-1)


def _free(rows, raw):
    pos = raw[..., :3]
    x, y, z = pos.abs().unbind(-1)
    clear = ((raw[..., 2] > 180) & (z < 1810) & (x < 3770) & (y < 4770)
             & (x+y < 7500) & ((pos-rows[:, None, 7:10]).square().sum(-1) > 340**2))
    gap = (pos[:, :, None]-pos[:, None]).square().sum(-1)
    clear &= (gap < 330**2).sum(-1) == 1  # Only the car itself.
    # Dodge flags can arrive late. Exclude lead-in, torque and pitch lock.
    # Missing markers cannot prove a dodge, so also check speed, acceleration
    # and angular displacement below. Never treat an absent marker as a label.
    events = (raw[..., 19:21] > .5).any(-1)
    tick = rows[:, :1]
    # Scan along the contiguous time dimension so the GPU can distribute
    # the work across thousands of timestamps instead of just 2–6 cars.
    prior = torch.where(events, tick, -torch.inf).T.contiguous().cummax(1).values.T
    future = torch.where(events, tick, torch.inf).T.contiguous().flip(1).cummin(1).values.flip(1).T
    clear &= (tick-prior > .85) & (future-tick > .28)
    clear &= raw[..., 10:13].square().sum(-1) < 4.75**2
    clear &= (raw[..., 6:10].square().sum(-1)-1).abs() < .002
    return clear


@torch.no_grad()
def infer(frames, device):
    """Return [T, seats, 3] pitch, yaw, roll estimates or NaN if ambiguous."""
    rows = torch.as_tensor(frames, device=device, dtype=torch.float32)
    if rows.ndim != 2 or rows.shape[1] not in (58, 100, 142):
        raise ValueError("Expected native replay frames")
    n, count = len(rows), (rows.shape[1]-16)//21
    if n < 2:
        return rows.new_full((n, count, 3), torch.nan)
    raw = rows[:, 16:].reshape(n, count, 21)
    return solve_flight(rows, raw, _free(rows, raw))


def solve_flight(rows, raw, free):
    """Estimate average axes between two distinct, uninterrupted car packets."""
    n, count = raw.shape[:2]
    device = rows.device
    out = rows.new_full((n, count, 3), torch.nan)
    # Frame timestamps describe the recording, not the individual network
    # updates. A car can repeat for several frames and then advance 7-11
    # physics ticks. Label only the first occurrence of a distinct packet.
    changed = (raw[1:, :, :13] != raw[:-1, :, :13]).any(-1)
    changed |= (rows[1:, 2:3] != rows[:-1, 2:3])
    tick = torch.arange(1, n, device=device)[:, None]
    seat = torch.arange(count, device=device)[None, :]
    end = torch.where(changed, tick, n-1).T.contiguous().flip(1).cummin(1).values.flip(1).T
    blocked = (~free).cumsum(0, dtype=torch.int32)
    valid = free[:-1] & (blocked[end, seat] == blocked[:-1])
    valid[1:] &= changed[:-1]
    elapsed = rows[end, 0]-rows[:-1, 0:1]
    valid &= ((rows[end, 2] == rows[:-1, 2:3]) & (elapsed > 0) & (elapsed <= .145)
              & (rows[end, 4:7] == rows[:-1, None, 4:7]).all(-1))
    first, last = raw[:-1], raw[end, seat]
    # Derive elapsed ticks from displacement, then require independent
    # agreement with angular displacement and nearby recording times.
    v0, v1 = first[..., 3:6], last[..., 3:6]
    shift = last[..., :3]-first[..., :3]
    velocity = (v0+v1)*.5
    speed2 = _dot(velocity, velocity)
    span = _dot(shift-(v1-v0)/240, velocity)*120/speed2.clamp_min(1.)
    ticks = span.round()
    valid &= ((speed2 > 250**2) & (ticks >= 2) & (ticks <= 12)
              & ((span-ticks).abs() < .18) & ((ticks/120-elapsed).abs() < .051))
    dt = ticks.clamp(2, 12)[..., None]/120
    valid &= ((v1-v0).square().sum(-1) < (1900*dt[..., 0]+6).square())
    valid &= (shift-velocity*dt-(v1-v0)/240).square().sum(-1) < 5**2
    q0, q1 = first[..., 6:10], last[..., 6:10]
    q1 = torch.where((_dot(q0, q1)<0)[..., None], -q1, q1)
    axes = _axes(torch.nn.functional.normalize(q0+q1, dim=-1))
    w0, w1 = first[..., 10:13], last[..., 10:13]
    # Imaginary part of q1 * inverse(q0), twice the sine of half the
    # angular displacement. Small-angle error is negligible on short steps.
    change = 2*(q1[..., :3]*q0[..., 3:] - q0[..., :3]*q1[..., 3:]
                + torch.cross(q0[..., :3], q1[..., :3], dim=-1))
    predicted = (w0+w1)*(.5*dt) + (w1-w0)/240
    valid &= ((change-predicted).norm(dim=-1) < .0025 + .10*predicted.norm(dim=-1))

    # Invert the simulator's default airborne torque and damping in local
    # axes. At 120 Hz the damping uses the angular velocity before each tick.
    # Pitch and yaw damping scale with 1-|input|. Roll damping is constant.
    accel = _dot(axes, ((w1-w0)/dt).unsqueeze(-2))
    spin = _dot(axes, ((w0+w1)*.5-(w1-w0)/(240*dt)).unsqueeze(-2))
    unit = 1000*math.tau/65536
    damp, strength, axes_mask = _air_coefficients(rows.device)
    damping = spin*damp*unit
    torque = strength*unit
    net = accel+damping
    slope = torque + damping*net.sign()*axes_mask
    estimate = net/slope.clamp_min(.1)
    usable = (slope > torque*.28) & (estimate.abs() <= 1.12)
    good = valid & (estimate.abs() <= 1.30).all(-1)
    out[:-1] = torch.where(good[..., None] & usable, estimate.clamp(-1., 1.), torch.nan)
    return out
