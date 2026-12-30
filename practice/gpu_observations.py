"""Batched observations for autonomous self-play in native RocketGPU order.

Keep the deployed direct driver's column layout. The 30 Hz forecast uses
measured spin to estimate sliding friction for balls already on the floor.
It skips curved corners, car collisions and spin transfer on later bounces.
The CPU's emergency-keeper search, dribble steering suggestions and
retreat/pass classifications are not available here.
All inputs come from this frame or earlier decisions, never a future rollout.
"""
from functools import lru_cache
from math import pi

import torch

from gpu_plans import plans, routes
from match_freedom import INPUTS
from match_plans import PLAN_WIDTH
from match_policy import BASE_WIDTH, WIDTH
from match_rotation import SIGNALS
from neural_features import V3_WIDTH, V4_WIDTH, V5_WIDTH, V6_WIDTH, FIELD
from neural_field import TIMES
from neural_memory import BINS, EVENTS, TRAITS


# RocketGPU indexes the 28 small pads first. The network sorts by
# team-relative (y, x) instead, even for the two rows near midfield.
PADS = ((0, -4240), (-1792, -4184), (1792, -4184), (-940, -3308), (940, -3308),
        (0, -2816), (-3584, -2484), (3584, -2484), (-1788, -2302), (1788, -2302),
        (-2048, -1036), (0, -1024), (2048, -1036), (-1024, 0), (1024, 0),
        (-2048, 1036), (0, 1024), (2048, 1036), (-1788, 2302), (1788, 2302),
        (-3584, 2484), (3584, 2484), (0, 2816), (-940, 3308), (940, 3308),
        (-1792, 4184), (1792, 4184), (0, 4240), (-3584, 0), (3584, 0),
        (-3072, 4096), (3072, 4096), (-3072, -4096), (3072, -4096))
_FIELD = FIELD.start - (V5_WIDTH - V4_WIDTH)
_POSITION = V6_WIDTH - (V5_WIDTH - V4_WIDTH)


@lru_cache(maxsize=12)
def _constants(device, count):
    """Warm up on the caller's stream before CUDA graph capture."""
    direction = [1] * (count // 2) + [-1] * (count // 2)
    ordering = [sorted(range(len(PADS)), key=lambda i: (d*PADS[i][1], d*PADS[i][0]))
                for d in direction]
    pads = [(PADS[i][0]/4096, PADS[i][1]/5120, 1 if i >= 28 else -1)
            for i in ordering[0]]
    return (torch.tensor(direction, device=device, dtype=torch.float32)[None, :],
            torch.arange(count, device=device), torch.tensor(PADS, device=device, dtype=torch.float32),
            torch.tensor(ordering, device=device), torch.tensor(pads, device=device),
            torch.arange(91, dtype=torch.float32, device=device)/30,
            torch.tensor([round(t*30) for t in TIMES], device=device))


def _dot(a, b):
    return (a*b).sum(-1)


def _length(v):
    return torch.linalg.vector_norm(v, dim=-1)


def _stack(*columns):
    return torch.stack(torch.broadcast_tensors(*columns), dim=-1)


def _clip(v):
    return v.clamp(-1., 1.)


def _seats(rows, indices):
    """Align [E,C,K] rows to each seat's [E,C,N] indices."""
    return rows[:, None].expand(-1, indices.shape[1], -1, -1).gather(
        2, indices[..., None].expand(-1, -1, -1, rows.shape[-1]))


def spawn_role(cars):
    """Call on a reset and retain the result until the end of kickoff."""
    d, ids, *_ = _constants(cars.device, cars.shape[1])
    distance = cars[..., :2].square().sum(-1)
    left = cars[..., 0]*d
    ties = (left[:, None] > left[..., None]) | (
        (left[:, None] == left[..., None]) & (ids[None, :] < ids[:, None]))
    closer = (distance[:, None] < distance[..., None]) | (
        (distance[:, None] == distance[..., None]) & ties)
    return (closer & (d[:, None] == d[..., None]) & (cars[:, None, :, 18] == 0)).sum(-1)


def _floor_loss(ball, t, decay):
    """Horizontal displacement and speed lost while a grounded ball slips."""
    # The contact point slides at v + omega cross (0, 0, -radius).
    # A solid sphere's spin removes another 5/2 of the sliding speed per
    # unit of translational friction, until it reaches the 6 rad/s limit.
    radius, friction = 91.25, .35*650.
    vx, vy = ball[:, 3:4], ball[:, 4:5]
    sx, sy = vx-radius*ball[:, 7:8], vy+radius*ball[:, 6:7]
    slip = torch.sqrt(sx*sx+sy*sy).clamp_min(1e-5)
    speed = torch.sqrt(vx*vx+vy*vy).clamp_min(1e-5)
    rolling = ((ball[:, 2:3]-93.15).abs() <= 1.5) & (ball[:, 5:6].abs() <= 15.)
    # Estimate when slip stops, including air drag. Above the roll speed
    # cap, friction continues along the direction of travel.
    ux, uy = sx/slip, sy/slip
    settle = slip/(3.5*friction+.03*(ux*vx+uy*vy))
    capped = (speed-6*radius)/(friction+.015*(speed+6*radius))
    elapsed = torch.minimum(t, settle)*rolling
    end = torch.maximum(elapsed, torch.minimum(t, capped)*rolling)

    def loss(duration):
        # Integrate friction with air drag analytically at all sample times.
        # The same air drag keeps acting once sliding has stopped.
        dv = (friction/.03)*torch.expm1(.03*duration)*decay
        return (friction*duration-dv)/.03, dv

    dist, slow = loss(elapsed)
    total, full = loss(end)
    extra_dist, extra_slow = (total-dist)/speed, (full-slow)/speed
    return (ux*dist+vx*extra_dist, uy*dist+vy*extra_dist,
            ux*slow+vx*extra_slow, uy*slow+vy*extra_slow)


def _flight(ball, t):
    """Project one shared path per field with drag and damped rebounds."""
    x, y, z, vx, vy, vz = ball[:, None, :6].unbind(-1)
    travel = -torch.expm1(-.03*t)/.03
    decay = 1. - .03*travel
    x, y = x + vx*travel, y + vy*travel
    vx, vy = vx*decay, vy*decay
    if ball.shape[1] >= 9:
        dx, dy, dvx, dvy = _floor_loss(ball, t, decay)
        x, y, vx, vy = x-dx, y-dy, vx-dvx, vy-dvy
    # Solve impacts per field rather than reflecting below the floor on
    # high-power ceiling shots. Project every requested sample in parallel.
    height, speed, start = z.clamp(93, 1955), vz, 0.
    for _ in range(5):
        elapsed = t - start
        z = torch.where(elapsed >= 0, height+(speed-325*elapsed)*elapsed, z)
        vz = torch.where(elapsed >= 0, speed-650*elapsed, vz)
        energy = speed.square()+1300*(height-1955)
        ceiling = (speed > 0) & (energy > 0)
        hit = torch.where(ceiling, energy.relu().sqrt(), -(energy+1300*(1955-93)).relu().sqrt())
        start = start + (speed-hit)/650
        height = torch.where(ceiling, 1955., 93.)
        speed = torch.where(hit.abs() > 110, -.6*hit, 0.)
    vz = torch.where((z < 93) | (z > 1955), 0., vz)
    z = z.clamp(93., 1955.)
    for _ in range(2):
        xwall = (x.abs()-4003).relu()
        x, vx = x - 1.6*x.sign()*xwall, torch.where(xwall > 0, -.6*vx, vx)
    # Decide once at the crossing whether this is a goal or a rebound.
    # A later sample crossing the mouth outside the arena cannot score.
    first = (y.abs() >= 5027).int().argmax(-1, keepdim=True)
    rebound = (x.abs() > 800) | (z > 550)
    ywall = (y.abs()-5027).relu() * rebound.gather(-1, first)
    y, vy = y - 1.6*y.sign()*ywall, torch.where(ywall > 0, -.6*vy, vy)
    # Keep the crossing sample. Never show a trajectory returning from a goal.
    scored = (y.abs() >= 5213).int()
    valid = scored.cumsum(-1) == scored
    return torch.stack((x, y, z, vx, vy, vz), -1), valid, scored.bool() & valid


def _facing(forward, norm):
    facing = forward[..., :2]/norm[..., None].clamp_min(1e-8)
    one = torch.ones_like(norm)
    return torch.where((norm < 1e-8)[..., None], _stack(one, one*0.), facing)


def _intercepts(cars, path, valid, t, facing, *, with_followup=False):
    """Approximate neural_intercept's drive, recovery and jump budgets in parallel."""
    pos, vel = cars[..., :3], cars[..., 3:6]
    delta = path[:, None, :, :3] - pos[:, :, None]
    vx, vy, vz = vel[..., None, :].unbind(-1)
    dx, dy, dz = delta.unbind(-1)
    speed = _length(vel[..., :2])[..., None]
    fuel = cars[..., 15:16].clamp_min(0)*.03
    flying = (cars[..., 16:17] == 0) | (pos[..., 2:3] > 65)
    land = (vz + (vz.square()+1300*(pos[..., 2:3]-17).relu()).sqrt())/650
    land = land*flying
    recover = land + flying*.12*(1.-cars[..., 14:15])
    run = (t-recover).relu()
    # Momentum while aloft, then a ground approach from the landing point.
    x, y = dx - vx*land, dy - vy*land
    gap = torch.hypot(x, y).clamp_min(1.)
    closing = (x*vx+y*vy)/gap
    fx, fy = facing[:, :, None].unbind(-1)
    turn = torch.atan2(x*fy-y*fx, x*fx+y*fy).abs()*(.19+speed/9500)
    brake = (-closing).relu()/3500
    dt = (run - torch.maximum(turn, brake)).relu()
    initial = closing.clamp(0., 2300.)
    accel = 990 + .65*(1400-initial).relu()
    # A car may delay takeoff. Long ground runs must not be charged for
    # a jump which would already have landed by the time of contact.
    jump_time = torch.minimum(run, 1.34+fuel*(1058/650))
    climb = (jump_time-.18).relu()
    hold = jump_time.clamp_max(.2)
    jump = ((292-325*jump_time)*jump_time + 1458*hold*(jump_time-.5*hold)
            + 292*(jump_time-.23).relu())
    height = (path[:, None, :, 2]-150-jump).relu()
    lift = torch.minimum(climb, fuel)
    available = (fuel - climb + (climb.square()-2*height/1058).relu().sqrt()).relu()
    burn = torch.minimum(torch.minimum(dt, available), (2300-initial)/accel)
    coast = dt-burn
    drive = (initial*dt + accel*burn*(dt-.5*burn)
             + (1410-initial-accel*burn).relu()*(coast + torch.expm1(-coast)))
    miss = torch.hypot(x-vx*run, y-vy*run)
    half_accel = .5*((1600-speed).relu()+1000*(fuel > 0.))
    ground = ((t >= recover) & (gap <= 145.+run*(speed+half_accel*run))
              & (height <= 1058*lift*(climb-.5*lift))
              & ((speed <= 300) | (run >= 1.35) | (miss <= 145+1750*run.square()))
              & ((gap <= 145) | (gap + 1750*brake.square() <= 145+drive)
                 | ((closing > 0) & (miss <= 145))))
    drift = torch.stack((dx-vx*t, dy-vy*t, dz-(vz-325*t)*t), -1)
    air_gap = _length(drift)
    align = _dot(drift, cars[..., None, 9:12])/air_gap.clamp_min(1.)
    thrust = (t-.24*(1-align)).relu()
    burn = torch.minimum(thrust, fuel)
    air = flying & (t <= land) & (air_gap <= 145+1058*burn*(thrust-.5*burn))
    reachable = (ground | air) & valid[:, None] & (_length(delta) <= 145 + 2300*t)
    first = reachable.int().argmax(-1)
    last = valid.sum(-1, keepdim=True)-1
    index = torch.where(reachable.any(-1), first, last)
    hit = path.gather(1, index[..., None].expand(-1, -1, 6))
    eta = torch.where(reachable.any(-1), first.float()/30, 3.)
    result = torch.where(cars[..., 18] > .5, 4., eta), hit[..., :3], hit[..., 3:]
    if not with_followup:
        return result
    # Chance creation needs the next reachable ball after the initial
    # contact. Reuse the same turning, flight and acceleration calculations.
    future = reachable & ((t >= .2) | ~valid[:, 6:7])[:, None]
    next_time = torch.where(future.any(-1), future.int().argmax(-1).float()/30., 3.)
    return result, torch.where(cars[..., 18] > .5, 4., next_time)


def _contact_cones(cars, point, incoming, eta, facing, allies, d, ko, margin, earliest):
    """Batched neural_pressure._paths and read_play with projected hit states."""
    delta = point-cars[..., :3]
    vel = cars[..., 3:6]
    speed = _length(vel[..., :2])
    yaw = torch.atan2(facing[..., 1], facing[..., 0])+cars[..., 8]*eta.clamp_max(.25)
    aim = _stack(yaw.cos(), yaw.sin())
    pivot = (eta/.75).clamp_max(1.)
    turn = (speed+320)*pivot/_length(delta[..., :2]).clamp_min(1.)
    direction = (vel[..., :2]+320*aim)*(1-pivot[..., None])+turn[..., None]*delta[..., :2]
    ax, ay = (direction/_length(direction).clamp_min(1.)[..., None]).unbind(-1)
    fuel = torch.minimum(30*cars[..., 15], 800*eta)
    pace = (speed+(900*eta+fuel).clamp_max(950.)).clamp_max(2300.)
    spread = (.22+.32*eta).clamp_max(.58)
    angles = _stack(torch.zeros_like(spread), -spread, spread)
    co, si = angles.cos(), angles.sin()
    nx = ax[..., None]*co-ay[..., None]*si
    ny = ax[..., None]*si+ay[..., None]*co
    bx, by, bz = incoming[..., None, :].unbind(-1)
    impulse = (1.35*(pace[..., None]*co-bx*nx-by*ny)).clamp(0., 4300.)
    lift = (cars[..., 11]+(delta[..., 2]-78)/1400).clamp(-.33, .48)
    paths = _stack(bx+nx*impulse, by+ny*impulse,
                   .52*bz+.4*vel[..., 2:3]+impulse*lift[..., None])
    paths = paths/(_length(paths)/6000).clamp_min(1.)[..., None]
    our = torch.where(allies, eta[:, None], torch.inf).argmin(-1)
    their = torch.where(~allies, eta[:, None], torch.inf).argmin(-1)
    winner = torch.where(margin >= 0, our, their)
    targets = torch.stack((winner, their), -1)
    selected, threat = _seats(paths.flatten(-2), targets).unbind(-2)
    selected = selected.view(*eta.shape, 3, 3)*(earliest < 3)[..., None, None]
    tx, ty, tz = point.gather(1, their[..., None].expand(-1, -1, 3))[..., None, :].unbind(-1)
    vx, vy, vz = threat.view(*eta.shape, 3, 3).unbind(-1)
    depth = 5120+d[..., None]*ty
    closing = -d[..., None]*vy
    flight = depth/closing.clamp_min(1.)
    cross = tx+flight*vx
    theirs = eta.gather(1, their)
    close = (margin.abs() <= .14) & (eta.gather(1, our) < 3)
    valid = ((theirs < 3) & (margin <= .14) & ~ko)[..., None]
    in_goal = ((closing >= 450) & (depth > 0) & (flight <= 3)
               & (cross.abs() <= 890) & (tz+flight*(vz-325*flight) <= 600))
    strength = torch.where(angles == 0., 1., .78)
    weight = strength*(1-.4*close[..., None])/(1+.28*(theirs[..., None]+flight.relu()))
    risk, best = (weight*valid*in_goal).max(-1)
    aim_x = cross.gather(-1, best[..., None])
    inset = (.35*depth).clamp_max(750.)
    guard = (aim_x+(tx-aim_x)*inset/depth.clamp_min(1.)).clamp(-1250., 1250.)
    cover = _stack(guard.squeeze(-1), d*(inset.squeeze(-1)-5120))*(risk > 0)[..., None]
    return selected, risk, cover


def _mechanics(cars, ball, d, facing, pitch, roll, mates, rivals):
    """Same signed turn, lead, shot and recovery cues as neural_features."""
    x, y = cars[..., :2].unbind(-1)
    vx, vy = cars[..., 3:5].unbind(-1)
    wx, wy, wz = cars[..., 6:9].unbind(-1)
    bx, by, bz, bvx, bvy = ball[:, None, :5].unbind(-1)
    fx, fy = facing.unbind(-1)
    forward, lateral = fx*vx+fy*vy, fx*vy-fy*vx
    gap = torch.hypot(bx-x, by-y)
    pace = (forward+(400+10*cars[..., 15]).clamp_max(800)).clamp_min(800)
    t = ((gap-120)/pace).clamp(0., 1.4)
    t = ((torch.hypot(bx+bvx*t-x, by+bvy*t-y)-120)/pace).clamp(0., 1.4)
    tx, ty = (bx+bvx*t).clamp(-3940, 3940), (by+bvy*t).clamp(-4980, 4980)
    gx, gy = -tx, 5120*d-ty
    goal = torch.hypot(gx, gy).clamp_min(1.)
    offset = (.2*torch.hypot(tx-x, ty-y)).clamp_max(700)/goal

    def angle(a, b):
        cross = fx*b-fy*a
        return torch.where(torch.hypot(a, b) < 1, 0.,
                           torch.atan2(torch.where(cross.abs() < 1e-4, 0., cross), fx*a+fy*b))

    def nearest(mask):
        return torch.where(mask, gap[:, None], 11000.).amin(-1)

    direct, lead = angle(bx-x, by-y), angle(tx-x, ty-y)
    shot, home = angle(tx-x-gx*offset, ty-y-gy*offset), angle(-x, -d*4600-y)
    return _stack(direct/pi, _clip(4*direct), _clip(4*lead), _clip(4*shot),
                  _clip(5*lead-.26*wz), _clip(5*shot-.26*wz), _clip(gap/1600),
                  _clip((gap-180)/500), t/1.4, _clip((bz-100)/350), forward/2300,
                  lateral/2300, angle(vx, vy)/pi, pitch*2/pi, roll/pi, (wx*fy-wy*fx)/6,
                  -_dot(cars[..., 6:9], cars[..., 9:12])/6, _clip((nearest(mates)-gap)/1200),
                  _clip((nearest(rivals)-gap)/1200), _clip(d*(by-y)/1500), home/pi,
                  _clip(3*home), _clip((ty-y)*d/1000), _clip((fx*gx+fy*gy)/goal))


def _pads(x, context, cars, cooldown, d, layout, order, canonical):
    e, n = cars.shape[:2]
    wait = (cooldown/10).clamp(0, 1)
    field = context[..., _FIELD:_FIELD+137]
    field[..., 0] = 1.
    slots = field[..., 1:].view(e, n, 34, 4)
    slots[..., :3] = canonical
    slots[..., 3] = wait[:, None].expand(-1, n, -1).gather(2, order.expand(e, -1, -1))

    dx = (layout[:, 0]-cars[..., 0:1])*d[..., None]
    dy = (layout[:, 1]-cars[..., 1:2])*d[..., None]
    dist = torch.hypot(dx, dy)
    # The selector uses cooldown-adjusted proximity. The motor receives
    # the geometrically nearest pad with readiness and left as tiebreakers.
    active = dist + 1400*cooldown[:, None]
    indices = []
    for start, stop in ((0, 28), (28, 34)):
        group = slice(start, stop)
        indices.append(active[..., group].topk(2, largest=False).indices + start)
        nearest = dist[..., group] == dist[..., group].amin(-1, keepdim=True)
        ready = torch.where(nearest, cooldown[:, None, group], torch.inf)
        ties = ready == ready.amin(-1, keepdim=True)
        left = dx[..., group]+dy[..., group]*.0001
        indices.append(torch.where(ties, left, -torch.inf).argmax(-1, keepdim=True)+start)
    selector, motor = torch.cat(indices[::2], -1), torch.cat(indices[1::2], -1)
    w = wait[:, None].expand(-1, n, -1)
    flag = torch.ones_like(selector, dtype=x.dtype)
    x[..., 97:113] = _stack(flag, dx.gather(-1, selector)/8200, dy.gather(-1, selector)/10400,
                            w.gather(-1, selector)).flatten(-2)
    nearby = _stack(dx.gather(-1, motor), dy.gather(-1, motor),
                    w.gather(-1, motor), flag[..., :2])
    context[..., 133:141] = torch.cat((nearby[..., :2]/5200, nearby[..., 2:]), -1).flatten(-2)
    return nearby


class History:
    """Per-field GPU history. Advance once per 15 Hz observation.

    Call reset(mask) before the first observation after each play. Prefix
    integrals use a ring, so a reset only has to invalidate the older ages.
    """
    def __init__(self, cars):
        e, c = cars.shape[:2]
        self.cursor = torch.zeros(1, dtype=torch.long, device=cars.device)
        self.cuts = torch.tensor([225, 150, 90, 45, 22, 7], device=cars.device)
        self.prefix = cars.new_zeros((226, e, c, EVENTS-1))
        self.total = cars.new_zeros((e, c, EVENTS-1))
        self.past = cars.new_zeros((8, e, c, 9))
        self.last = cars.new_zeros((e, c, 3))
        self.jump = cars.new_zeros((e, c))
        self.age = torch.zeros((e, c), dtype=torch.long, device=cars.device)
        self.traits = cars.new_zeros((e, c, TRAITS))
        self.leader = torch.zeros_like(self.age, dtype=torch.bool)
        self.cover = torch.zeros_like(self.leader)
        self.exits = torch.zeros_like(self.age, dtype=torch.int32)
        self.velocity = cars.new_zeros((e, 3))

    def reset(self, mask):
        self.age.masked_fill_(mask[:, None], 0)
        self.leader.masked_fill_(mask[:, None], False)
        self.cover.masked_fill_(mask[:, None], False)
        self.exits.masked_fill_(mask[:, None], 0)

    def _advance(self, x, context, cars, ball, previous, d, delta, gap, touched,
                 allies, rivals, order, mask):
        live = cars[..., 18] == 0
        self.age.mul_(live)
        known = self.age > 0
        x[..., 30] = (ball[:, None, 4]-self.last[..., 0])*d/6000*known
        x[..., 31] = (gap-self.last[..., 1])/1500*known
        held = 2*previous[..., 5]-1.
        self.jump.copy_(held * ((self.jump*held).relu()+2/15).clamp_max(1.)*known)
        context[..., V3_WIDTH:V3_WIDTH+12] = torch.cat((
            previous[..., :5], 2*previous[..., 5:]-1, torch.ones_like(previous[..., 5:]),
            self.jump[..., None]), -1)*known[..., None]
        now = torch.cat((ball[:, None, :3].expand(-1, cars.shape[1], -1), cars[..., :6]), -1)
        # On a short history read the initial frame. On a long one use seven
        # intervals (the oldest observation within .5 s at 15 Hz).
        offset = self.age.clamp_max(7)
        prior = self.past.gather(0, ((self.cursor-offset)%8)[None, ..., None].expand(1, -1, -1, 9))[0]
        self.past.index_copy_(0, self.cursor % 8, now[None])
        diff = (now-prior)*known[..., None]
        scale = _stack(d, d, torch.ones_like(d))
        context[..., V3_WIDTH+12:V3_WIDTH+22] = torch.cat((
            (offset/7.5)[..., None], diff[..., :3]*scale/3000, diff[..., 3:6]*scale/1150,
            diff[..., 6:]*scale/4600), -1)
        # Measure the car's progress toward the *earlier* ball position.
        # A ball flying at a stationary car must not look like a challenge.
        old_gap = _length(prior[..., :3]-prior[..., 3:6])
        current = _length(prior[..., :3]-cars[..., :3])
        progress = _clip((old_gap-current)/1150)*known
        context[..., V3_WIDTH+22:V4_WIDTH] = _seats(
            progress[..., None], order).squeeze(-1)*mask*known[..., None]

        approach = _dot(delta, cars[..., 3:6])/gap.clamp_min(1.)
        pressure = ((1.+approach/2300)*650/(650+gap)).clamp_max(1.)
        own = touched | ((gap < 225) & (_length(cars[..., 3:6]-ball[:, None, 3:6]) < 800))
        event = _stack(ball[:, None, 0]*d/4200, ball[:, None, 1]*d/5300, ball[:, None, 2]/2100,
                       ball[:, None, 3]*d/6000, ball[:, None, 4]*d/6000, cars[..., 3]*d/2300,
                       cars[..., 4]*d/2300, own, (pressure[:, None]*allies).amax(-1),
                       (pressure[:, None]*rivals).amax(-1), torch.zeros_like(gap))
        self.total.copy_((self.total+event)*known[..., None])
        start = self.prefix.index_select(0, (self.cursor-self.cuts)%226)
        self.prefix.index_copy_(0, self.cursor%226, self.total[None])
        self.cursor.add_(1)
        spans = self.cuts[:, None, None]
        start *= (spans <= self.age)[..., None]
        end = torch.cat((start[1:], self.total[None]))
        ages = torch.minimum(spans, self.age)
        lengths = ages - torch.cat((ages[1:], torch.zeros_like(ages[:1])))
        timeline = torch.cat(((lengths > 0)[..., None], (end-start)/lengths[..., None].clamp_min(1)), -1)
        where = V4_WIDTH+BINS*EVENTS
        context[..., V4_WIDTH:where] = timeline.permute(1, 2, 0, 3).flatten(-2)
        spending = ((self.last[..., 2]-cars[..., 15])*15/33.3).clamp(0, 1)
        rates = _stack(approach > 450, approach < -450, torch.zeros_like(gap),
                       delta[..., 1]*d > 300, spending, cars[..., 16] == 0)
        self.traits[..., 0] = self.age/(self.age+30.)
        self.traits[..., 1] = (self.traits[..., 1]*30 + approach/2300)/31*known
        self.traits[..., 2:] += (rates-self.traits[..., 2:])/self.age.clamp_min(1)[..., None]
        self.traits.mul_(known[..., None])
        context[..., where:_POSITION] = (_seats(self.traits, order)*mask[..., None]).flatten(-2)
        self.last.copy_(_stack(ball[:, None, 4], gap, cars[..., 15]))
        self.age.add_(live)


def _roles(cars, ball, d, ids, allies, count, point, own, opponent, gap, delta, relative,
           facing, toward, aim, active, danger, history):
    """Shared rotation assignment and separate motor positioning roles."""
    pos, vel = cars[..., :3], cars[..., 3:6]
    # Use policy.arrival to break three-second horizon ties. Retaining the
    # true ETA in the race block still distinguishes an unreachable play.
    dx = delta[..., :2]/gap.clamp_min(1.)[..., None]
    pace = (1200+.38*_dot(dx, vel[..., :2])+(10*cars[..., 15]).clamp_max(300)).clamp(750, 2200)
    arrival = gap/pace+.32*(1.-_dot(dx, facing))
    eta = torch.where(own >= 3., own+arrival, own)
    carry = ((cars[..., 16] > .5) & (ball[:, None, 2] < 245) & (gap < 230)
             & (delta[..., 1]*d > -65) & (_length(relative) < 470)
             & (_length(ball[:, None, 3:5]) > 150))
    speed = _length(vel)
    committed = carry | ((eta <= .6) & (toward > 200) & (toward > .66*speed)
                         & (_dot(vel, delta) > -80*gap)
                         & ((aim > .3) | (cars[..., 16] < .5) | (toward > .94*speed)))
    # A replay batch contains consecutive times instead of independent fields.
    # Resolve the previous role for each row before applying the live rules.
    if hasattr(history, "previous_roles"):
        history.previous_roles(cars, ball, d, eta, gap, toward, danger, carry, committed, active)
    if history is not None:
        previous = history.leader
        retained = previous & (_length(history.velocity-ball[:, 3:6])[:, None] <= 600)
        covered = history.cover
    else:
        retained = previous = covered = torch.zeros_like(active)
    priority = eta+torch.where(danger, 0., ((-toward)/2700).clamp(0., .36)
                               -.13*committed-.14*(retained & (toward > 70))-30.*carry)
    candidates = allies & active[:, None]

    def best(cost, mask):
        return torch.where(mask, cost[:, None], torch.inf).argmin(-1)

    leader = best(priority+gap*1e-7, candidates)
    leads = (leader == ids) & active
    depth = d*(pos[..., 1]+.34*vel[..., 1])+.19*pos[..., 0].abs()-370*covered
    cover = (best(depth, candidates & ~leads[:, None]) == ids) & (count == 3) & active
    role = (~leads).long()+cover.long()
    exits = (~leads & (gap < 1550) & (toward > 170) & (committed | previous | (eta < .85)))
    yielding = exits
    if history is not None:
        history.exits.copy_(torch.where(exits, 5, (history.exits-1).relu())*(active & ~leads))
        yielding = history.exits > 0
        history.velocity.copy_(ball[:, 3:6])
        history.leader.copy_(leads)
        history.cover.copy_(cover)
    first = eta.gather(1, leader)
    target = point.gather(1, leader[..., None].expand(-1, -1, 3))
    signals = _stack(leads, role == 1, cover, yielding, carry.gather(1, leader),
                     committed.gather(1, leader), committed, retained.gather(1, leader),
                     (first/3).clamp_max(1.), _clip(eta-first), _clip(opponent.clamp_max(3)-first),
                     toward.gather(1, leader)/2300, toward/2300,
                     (target[..., 0]-pos[..., 0])*d/8200, (target[..., 1]-pos[..., 1])*d/10400,
                     count/3)
    # neural_position uses the simple arrival race for mechanics, regardless
    # of the team's persistent higher-level match assignment.
    motor_first = (best(eta-30*carry, candidates) == ids) & active
    motor_last = best(d*pos[..., 1], candidates & ~motor_first[:, None]) == ids
    motor = (~motor_first).long()+(motor_last & (count == 3)).long()
    return role, motor, leader, signals*active[..., None], carry, yielding, target


def _support(cars, ball, d, role, count, live_mates, live_rivals):
    """Predict central cover, last player in doubles or a short outlet."""
    bx = (ball[:, :1]+.32*ball[:, 3:4]).clamp(-3800, 3800)
    by = (ball[:, 1:2]+.32*ball[:, 4:5])*d
    side = torch.where((bx > 0) | ((bx == 0) & (d == 1)), 1., -1.)
    x, y = cars[..., 0], cars[..., 1]
    close = torch.hypot(x+.55*cars[..., 3]-bx, y+.55*cars[..., 4]-by*d) < 1300
    pressing = (live_rivals & close[:, None]).any(-1) | (ball[:, 4:5]*d < -150)
    held = (cars[..., 16] > .5) & (_length(cars[..., :3]-ball[:, None, :3]) < 300)
    carrying = (live_mates & held[:, None]).any(-1)
    depth = torch.where((d*ball[:, 1:2] > 0) & (ball[:, 2:3] < 245),
                        torch.where(pressing, 3250., torch.where(carrying, 2350., 2800.)), 2800.)
    cx = torch.where(count == 3, .24*bx, .38*bx-side*650)
    cy = torch.where(count == 3, (by-depth).clamp(-4550, 1550), (by-1870).clamp(-4420, 2350))
    cx = torch.where(by < -2250, -side*650, cx)
    cy = torch.where(by < -2250, -4650., cy)
    # The second car takes the closer diagonal wing unless it overlaps the ball.
    wings = .38*bx[..., None]+1290*_stack(-side, side)
    wy = (by-1090).clamp(-3900, 3550)
    blocked = (wings-bx[..., None]).abs() < 650
    cost = torch.hypot(x[..., None]-wings, (y-d*wy)[..., None])+.3*wings.abs()+10000*blocked
    wx = wings.gather(-1, cost.argmin(-1, keepdim=True)).squeeze(-1)
    second = (role == 1) & (count == 3)
    return _stack(torch.where(second, torch.where(by < -2900, side*1450, wx), cx),
                  d*torch.where(second, torch.where(by < -2900, -4090., wy), cy))


def _position(context, cars, ball, d, role, count, mate, rival, eta, point, behind,
              facing, nearby, active, support, cover, risk, earliest, margin, carry):
    """Compare the cost of detouring to the nearest pads en route to contact."""
    x, y, z = cars[..., :3].unbind(-1)
    fx, fy = facing.unbind(-1)
    vx, vy = cars[..., 3:5].unbind(-1)
    wz = cars[..., 8]

    def route(dx, dy):
        gap = torch.hypot(dx, dy).clamp_min(1.)
        forward, lateral = (dx*fx+dy*fy)/gap, (dy*fx-dx*fy)/gap
        turn = torch.atan2(torch.where(lateral.abs() < 1e-8, 0., lateral), forward)-.095*wz
        return _stack(forward, lateral, _clip(turn*5), _clip(gap/3200), _clip((vx*dx+vy*dy)/gap/2300))

    toward = point[..., :2]-cars[..., :2]
    result = context[..., _POSITION:_FIELD]
    result[..., :8] = _stack(role == 0, (role == 1) & (count > 2), (role > 0) & (role == count-1),
                             _clip(rival.clamp_max(3)-eta), _clip(mate.clamp_max(3)-eta), behind/2,
                             _clip((ball[:, None, 1]-y)*d/1500), _clip((point[..., 1]-y)*d/1500))
    result[..., 8:13] = route(*toward.unbind(-1))
    result[..., 13] = _clip((point[..., 2]-z)/1000)
    last = (role > 0) & (role == count-1)
    guarding = (risk > 0) & (earliest <= 1.6) & ~carry & (last | ((role == 0) & (margin < -.16)))
    depth = _length(cover-ball[:, None, :2])
    guarding &= last | (depth >= 700)
    fraction = torch.minimum(torch.where(count > 1, .5, .8),
                             torch.where(count > 1, 780., 1550.)/depth.clamp_min(1.))
    shadow = ball[:, None, :2]+fraction[..., None]*(cover-ball[:, None, :2])
    lane = torch.where(guarding[..., None], torch.where(last[..., None], cover, shadow), support)
    has_lane = (role > 0) | guarding
    toward = torch.where(has_lane[..., None], lane-cars[..., :2], toward)
    direct = _length(toward)
    result[..., 14:19] = route(*toward.unbind(-1))*has_lane[..., None]
    result[..., 19] = guarding
    for i in (0, 1):
        via = nearby[..., i, :2]*d[..., None]
        extra = _length(via)+_length(toward-via)-direct
        result[..., 20+6*i:26+6*i] = torch.cat((
            route(*via.unbind(-1))[..., :4], _stack(_clip(extra/1100), nearby[..., i, 2] <= 0)), -1)
    result.mul_(active[..., None])
    return toward+cars[..., :2], guarding


@torch.no_grad()
def observe(cars, ball, pads, previous, *, scores=None, remaining=None, touched=None,
            kickoff=None, opening=None, history=None, forecast=None):
    """Encode [fields, cars, 19] into [fields, cars, INPUTS] on the input device.

    Car columns are position, velocity, angular velocity, forward, up, boost
    (0..100), grounded, flip available and demolished. Blue precedes orange.
    The ball uses position, velocity and spin. Pads are cooldowns in seconds.
    Previous controls are the eight *executed* axes/buttons in driver order.
    """
    e, n, features = cars.shape
    if (features != 19 or n not in (2, 4, 6) or ball.shape != (e, 9)
            or pads.shape != (e, 34) or previous.shape != (e, n, 8)
            or cars.dtype != torch.float32):
        raise ValueError("Expected 1v1, 2v2 or 3v3 telemetry in native GPU format")
    d, ids, layout, indices, canonical, t, samples = _constants(cars.device, n)
    pos, vel, ang = cars[..., :3], cars[..., 3:6], cars[..., 6:9]
    forward, up = cars[..., 9:12], cars[..., 12:15]
    boost, ground, flip, demo = cars[..., 15:19].unbind(-1)
    one = torch.ones_like(boost)
    live = demo < .5
    norm = _length(forward[..., :2])
    facing = _facing(forward, norm)
    pitch = torch.atan2(forward[..., 2], norm)
    right = torch.linalg.cross(up, forward)
    roll = torch.atan2(-right[..., 2], up[..., 2])
    delta = ball[:, None, :3]-pos
    gap = _length(delta)
    if touched is None:
        touched = torch.zeros_like(live)
    else:
        touched = touched.bool()
    if kickoff is None:
        kickoff = (ball[:, :2].abs().amax(-1) <= 1.) & (_length(ball[:, 3:6]) <= 5)
    ko = kickoff[:, None].bool()
    lead = torch.zeros_like(boost) if scores is None else (scores[:, 0:1]-scores[:, 1:2])*d
    clock = one if remaining is None else remaining[:, None]/300
    if forecast is None:
        path, valid, goal = _flight(ball, t)
        eta, point, incoming = _intercepts(cars, path, valid, t, facing)
    else:
        path, valid, goal, eta, point, incoming = forecast
    danger = (goal[:, None] & (path[:, None, :, 1]*d[..., None] < 0)).any(-1)
    allies = d[..., None] == d[:, None]
    other = ids[:, None] != ids[None, :]
    mates, rivals = (allies & other).expand(e, -1, -1), (~allies).expand(e, -1, -1)
    live_mates, live_rivals = mates & live[:, None], rivals & live[:, None]
    count = (allies & live[:, None]).sum(-1)
    # The same identity is used in every block, even when two cars cross.
    # Stable id tie-breaker for exact mirrored positions.
    priority = eta + gap.clamp_max(15000)*.000001
    mate = torch.where(live_mates, eta[:, None], 4.).amin(-1)
    opponent = torch.where(live_rivals, eta[:, None], 4.).amin(-1)
    first = torch.where(allies, eta[:, None], 3.).amin(-1).clamp_max(3.)
    own = eta.clamp_max(3.)
    point = torch.where(live[..., None], point, ball[:, None, :3])
    active = live & ~ko
    offset = point-pos
    toward = _dot(vel, offset)/_length(offset).clamp_min(1.)
    aim = _dot(forward, offset)/_length(offset).clamp_min(1.)
    relative = vel-ball[:, None, 3:6]
    if n > 2:
        role, motor, leader, signals, carry, yielding, target = _roles(
            cars, ball, d, ids, allies, count, point, own, opponent, gap, delta,
            relative, facing, toward, aim, active, danger, history)
        support = _support(cars, ball, d, motor, count, live_mates, live_rivals)
    else:
        role = motor = torch.zeros_like(live, dtype=torch.long)
        leader = ids[None].expand(e, -1)
        carry = yielding = torch.zeros_like(live)
        target, support = point, point[..., :2]
    if opening is None:
        opening = spawn_role(cars)
    rank = torch.where(ko, opening, torch.where(live, role, count))
    order = []
    for mask, slots in ((mates, 2), (rivals, 3)):
        keys = torch.where(mask, priority[:, None], torch.inf)
        order.append(keys.argsort(stable=True)[..., :min(n, slots)])
    order = torch.cat(order, -1)
    present = torch.cat((mates.gather(-1, order[..., :2]), rivals.gather(-1, order[..., 2:])), -1)
    if n == 2:
        order = torch.nn.functional.pad(order, (0, 1))
        present = torch.nn.functional.pad(present, (0, 1))
    x = cars.new_zeros((e, n, INPUTS))
    scale = _stack(d, d, torch.ones_like(d))
    x[..., :32] = _stack(pos[..., 0]*d/4100, pos[..., 1]*d/5200, pos[..., 2]/2050,
                         *(vel*scale/2300).unbind(-1), *(facing*d[..., None]).unbind(-1),
                         pitch/1.6, roll/3.15, boost/100, ground, flip, ko, touched,
                         delta[..., 0]*d/8200, delta[..., 1]*d/10400, delta[..., 2]/2050,
                         *(ball[:, None, 3:6]*scale/6000).unbind(-1), own/3, point[..., 0]*d/4100,
                         point[..., 1]*d/5200, point[..., 2]/2050, (opponent-own)/4, rank/2,
                         danger, lead/5, clock, one*0., one*0.)
    context = x[..., BASE_WIDTH:WIDTH]
    context[..., :19] = _stack(_clip(lead/4), clock, one, ko, (n//2-1)*one/2, n*one/6, flip,
                               one, touched, *(delta*scale/5200).unbind(-1),
                               *(ball[:, None, 3:6]*scale/6000).unbind(-1),
                               *(ball[:, None, 6:9]*scale/6).unbind(-1), one)
    players = torch.cat((pos/5200, vel/2300, forward, up, ang/6, _stack(boost/100, ground, demo, one)), -1)
    context[..., 19:38] = torch.cat((players[..., :15]*scale.repeat(1, 1, 5), players[..., 15:]), -1)
    others = _seats(players, order)
    others[..., :3] -= pos[..., None, :]/5200
    others[..., :15] *= scale.repeat(1, 1, 5)[:, :, None]
    context[..., 38:133] = (others*present[..., None]).flatten(-2)
    info = _seats(_stack(pos[..., 2]/2050, facing[..., 0], facing[..., 1], eta/4), order)
    x[..., 32:97] = (_stack(present, others[..., 0]*5200/8200, others[..., 1]*.5, info[..., 0],
                              *others[..., 3:6].unbind(-1), info[..., 1]*d[..., None],
                              info[..., 2]*d[..., None], *others[..., 15:18].unbind(-1),
                              info[..., 3])*present[..., None]).flatten(-2)
    nearby = _pads(x, context, cars, pads, d, layout, indices, canonical)
    context[..., 141:165] = _mechanics(cars, ball, d, facing, pitch, roll, live_mates, live_rivals)
    speed = _dot(delta, relative)
    closest = (speed/_dot(relative, relative).clamp_min(1.)).clamp(0., 1.5)
    bz = (ball[:, None, 2]+closest*(ball[:, None, 5]-325*closest)).clamp_min(93.)
    cz = torch.where(ground > .5, pos[..., 2], (pos[..., 2]+closest*(vel[..., 2]-325*closest)).clamp_min(17.))
    miss = _length(torch.cat((delta[..., :2]-closest[..., None]*relative[..., :2], (bz-cz)[..., None]), -1))
    pressure = _stack(_clip(speed/gap.clamp_min(1.)/4600), _dot(forward, delta)/gap.clamp_min(1.),
                      own/3, (miss/2200).clamp_max(1.))*live[..., None]
    context[..., 165:185] = (_seats(pressure, order)*present[..., None]).flatten(-2)
    earliest, margin = torch.minimum(first, opponent), opponent.clamp_max(3.)-first
    cones, risk, cover = _contact_cones(cars, point, incoming, eta, facing, allies, d, ko,
                                        margin, earliest)
    cones = cones*scale[:, :, None]/6000
    relative_cover = (cover-pos[..., :2])*d[..., None]/10400*(risk > 0)[..., None]
    context[..., 189:197] = _stack(own/3, earliest/3, _clip(margin), cones[..., 0, 0],
                                   cones[..., 0, 1], risk, *relative_cover.unbind(-1))
    if history is not None:
        history._advance(x, context, cars, ball, previous, d, delta, gap, touched,
                         live_mates, live_rivals, order, present)
    behind = (live_mates & ((ball[:, None, 1:2]-pos[:, None, :, 1])*d[..., None] > 0)).sum(-1)
    end, guarding = _position(context, cars, ball, d, motor, count, mate, opponent, own,
                              point, behind, facing, nearby, active, support, cover,
                              risk, earliest, margin, carry)
    times = path.index_select(1, samples)
    mask = valid.index_select(1, samples)[:, None]
    sx, sy, sz, svx, svy, svz = times[:, None].unbind(-1)
    side = d[..., None]
    start = _FIELD+137
    context[..., start:start+7*len(TIMES)] = (_stack(mask, sx*side/4096, sy*side/5200, sz/2050,
        svx*side/6000, svy*side/6000, svz/6000)*mask[..., None]).flatten(-2)
    start += 7*len(TIMES)
    hits = _stack(one, own/3, own < 3, point[..., 0]/4096, point[..., 1]/5200, point[..., 2]/2050,
                  toward/2300, aim)*live[..., None]
    aligned = torch.cat((hits[:, :, None], _seats(hits, order)*present[..., None]), -2)
    aligned[..., 3:5] *= side[..., None]
    context[..., start:start+48] = aligned.flatten(-2)
    context[..., start+48:start+54] = _stack(earliest/3, margin/3, risk, risk > 0,
                                             d*cover[..., 0]/4096, d*cover[..., 1]/5200)
    context[..., start+54:start+63] = cones.flatten(-2)
    # The CPU driver receives a team assignment only in 2v2 and 3v3.
    if n > 2:
        x[..., WIDTH:WIDTH+SIGNALS] = signals
    plan = plans(cars, facing, d, leader, point, incoming, own, opponent, lead, clock, danger)
    motor_routes, ratings, choices = routes(
        cars, ball, layout, pads, d, facing, active, role, motor, count, point, target,
        end, support, own, opponent, danger, risk, earliest, margin, touched, yielding, guarding)
    context[..., -12:] = motor_routes
    plan[..., 29:32] = ratings
    x[..., WIDTH+SIGNALS:WIDTH+SIGNALS+PLAN_WIDTH] = plan*active[..., None]
    x[..., WIDTH+SIGNALS+PLAN_WIDTH:-17] = choices
    # Direct actions have no assisted tactic or reference controls.
    x[..., -17:-9] = previous
    x[..., -9] = flip
    return x
