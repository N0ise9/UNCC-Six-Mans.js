"""How well each team can contest the next play or protect its own goal.

Use the change gamma * potential(next) - potential(now) once per decision.
A closed route cannot repeatedly earn points. This module never assigns a
driver, issues a command or assumes that the nearest car should challenge.
"""
import torch

from match_policy import BASE_WIDTH


@torch.no_grad()
def potential(x):
    """Full league observations [fields, cars, features] -> [fields, 2], 0..0.54.

    Each car's own goal is at y=-5120 in these team-relative coordinates.
    Use the post-observation forecast already paid for by the learner. These
    are pure tensor operations so they can run inside the CUDA graph.
    """
    seats = x.unflatten(1, (2, -1))
    live = seats[..., BASE_WIDTH+36] < .5
    eta = seats[..., 21].clamp(0., 1.)  # fraction of the three-second forecast
    px, py = seats[..., 0]*4100., seats[..., 1]*5200.
    vx, vy = seats[..., 3], seats[..., 4]

    # Beyond the forecast horizon, a miss and a purposeful recovery can both
    # have ETA=3. Keep a gradient using distance, alignment and momentum to
    # the last valid forecast point. A close, certain intercept needs none of
    # this fallback. Circling fast earns no closing speed.
    dx = seats[..., 22]*4100.-px
    dy = seats[..., 23]*5200.-py
    dz = (seats[..., 24]-seats[..., 2])*2050.
    gap = (dx.square()+dy.square()+dz.square()).sqrt()
    forward = seats[..., BASE_WIDTH+25:BASE_WIDTH+28]
    aim = dx*forward[..., 0]+dy*forward[..., 1]+dz*forward[..., 2]
    closing = dx*vx+dy*vy+dz*seats[..., 5]
    route = .68+(.17*aim+.15*closing)/gap.clamp_min(1.)
    access = 1.-eta + .32*eta*route.clamp(0., 1.)/(1.+gap/5200.)
    # Only the best available route counts. Duplicating it with a teammate
    # gives no extra credit. Improving a losing race still matters.
    best = (access*live).amax(-1)
    edge = (.5+2.*(best-best.flip(-1))).clamp(0., 1.)

    # Cover the corridor from our goal to the ball, leaving room behind the
    # challenge. Use the projected crossing on a shot and otherwise the goal
    # center. Short extrapolation distinguishes holding cover from racing
    # through the same spot and losing it immediately.
    shot = seats[..., 27]
    bx, by = px+seats[..., 15]*8200., py+seats[..., 16]*10400.
    depth = (by+5120.).clamp_min(1.)
    crossing = bx + depth*seats[..., 18]/(-seats[..., 19]).clamp_min(.001)
    goal_x = torch.where((shot > .5) & (seats[..., 19] < 0.), crossing.clamp(-800., 800.), 0.)
    cx, cy = px+690.*vx, py+690.*vy+5120.  # 0.30 seconds of car motion
    fraction = (cy/depth).clamp(0., .72)
    lateral = cx-(goal_x+fraction*(bx-goal_x))
    high = (seats[..., 2]*2050.+690.*seats[..., 5]-650.).relu()
    miss = (lateral.square()+(cy-fraction*depth).square()+high.square()).sqrt()
    # Stepping off the line for a reachable save must never be more costly
    # than remaining in goal until the shot arrives.
    block = torch.maximum(1./(1.+miss/1100.), shot*access)
    cover = (block*live).amax(-1)
    # Forecasted shots demand an actual interception or protection. Also
    # value rotating behind the play when an opponent has the better race.
    danger = torch.maximum(shot, seats[..., BASE_WIDTH+194]).amax(-1)
    depth_risk = (.5-by[..., 0]/10240.).clamp(0., 1.)
    risk = torch.maximum(danger, (1.-edge)*(.18+.42*depth_risk))
    safe = 1.-risk*(1.-cover)
    result = best*(.29+.09*edge) + .16*safe
    active = live.any(-1) & (seats[..., 0, 13] < .5)
    return result.masked_fill(~active, 0.)
