"""Batched match_plans and match_routes inputs for the direct match driver.

Evaluate each potential play only once per team. The GPU uses the same lane
geometry, interception margins and scoring terms as the CPU. The optional
second shot after a pass/carry and pressure-driven cut are not searched.
"""
import torch


def _stack(*xs):
    return torch.stack(torch.broadcast_tensors(*xs), -1)


def _clip(x):
    return x.clamp(-1., 1.)


def _window(rivals, facing, x, y, z, dx, dy, dz, eta, travel, arc):
    """Can any opposing car reach the closest point or the destination?"""
    cx, cy, cz, vx, vy, vz = rivals[..., None, :, :6].unbind(-1)
    fx, fy = facing[..., None, :, :].unbind(-1)
    coast = eta[..., None].clamp_max(.65)
    rx, ry = cx+vx*coast-x[..., None], cy+vy*coast-y[..., None]
    moving = torch.minimum(.65-coast, travel[..., None])
    ux, uy = dx[..., None]-vx*moving, dy[..., None]-vy*moving
    near = ((rx*ux+ry*uy)/(ux.square()+uy.square()).clamp_min(1.)).clamp(0., 1.)
    p = _stack(torch.where(near < .92, near, 1.), torch.ones_like(near))
    t = eta[..., None, None]+travel[..., None, None]*p
    ax, ay = p*ux[..., None]-rx[..., None], p*uy[..., None]-ry[..., None]
    height = z[..., None, None]+p*dz[..., None, None]+arc[..., None, None]*p*(1-p)
    projected = torch.where(rivals[..., None, :, 16:17] > .5, cz[..., None],
                            (cz[..., None]+(vz[..., None]-325*t)*t).clamp_min(17.))
    gap = (ax.square()+ay.square()+(height-projected).square()).sqrt()
    turn = .16*(1-(ax*fx[..., None]+ay*fy[..., None])/gap.clamp_min(1.))
    run = (t-turn).relu()
    burn = torch.minimum(run, rivals[..., None, :, 15:16]*.03)
    reach = torch.minimum(2200*run, 760*run.square()+500*run*burn)
    margin = (gap-175-reach).masked_fill(rivals[..., None, :, 18:19] > .5, 5000.)
    margin = margin.amin((-2, -1)).clamp_max(5000.)
    return margin/(350.+margin.abs())


def plans(cars, facing, d, leader, point, incoming, eta, opponent, lead, clock, danger):
    """Return the 32 tactical inputs per seat, before pad route scoring."""
    e, n, _ = cars.shape
    k = n//2
    teams = cars.view(e, 2, k, -1)
    nose = facing.view(e, 2, k, -1)
    d = d[:, ::k, None]
    idx = leader[:, ::k]

    def first(rows):
        return rows.gather(1, idx[..., None].expand(-1, -1, rows.shape[-1]))

    car = first(cars)
    x, y, z = first(point)[..., None, :].unbind(-1)
    vx, vy = first(incoming)[..., None, :2].unbind(-1)
    t = eta.gather(1, idx)[..., None]
    room = _clip((opponent[:, ::k, None]-t)/.6)
    urgency = (1.-clock.expand(-1, n)[:, ::k, None]*(300/45)).relu()*_clip(-lead[:, ::k, None])
    defense = _clip(-d*y/3400+.65*danger[:, ::k, None]-.3*room)
    mx, my, mz, mvx, mvy = teams[..., :5].unbind(-1)
    outlets = ((torch.arange(k, device=cars.device) != (idx%k)[..., None]) & (teams[..., 18] < .5))
    cover = (outlets & (d*(my+.45*mvy-y) < -450) & ((mx+.45*mvx).abs() < 2600)).any(-1, keepdim=True)
    exposure = (~cover)*.25+.18*(-urgency).relu()
    ax, ay = x-car[..., 0:1], y-car[..., 1:2]
    short = torch.hypot(ax, ay) < 100
    head = first(facing)
    ax, ay = torch.where(short, head[..., 0:1], ax), torch.where(short, head[..., 1:2], ay)
    approach = torch.hypot(ax, ay).clamp_min(1.)
    speed = (torch.linalg.vector_norm(car[..., 3:6], dim=-1, keepdim=True)
             + t*torch.where(car[..., 15:16] > 0, 1400., 750.)).clamp_max(2300.)
    zero = torch.zeros_like(x)
    sides = torch.cat((zero, -torch.ones_like(x), torch.ones_like(x)), -1)
    # Center and two posts, three carries, two lateral clears, one outlet per seat.
    gx = sides*d*630
    shot = ((gx-x).abs()*93 < (790-gx.abs())*(5120-d*y))
    cx = (.92*x+sides*d*680).clamp(-3680, 3680)
    cy = d*torch.minimum(7850-cx.abs(), d*y+830-210*sides.abs()).clamp_max(4700)
    carry = d*(cy-y) > 100
    follow = _clip(1-(speed-1100).abs()/1450-.55*sides.abs())
    clear_x = sides[..., 1:]*d*3580
    clear_y = d*(d*y+2050).clamp_max(4200)
    cross = (x*clear_x < 0) & (d*y < -2500) & (x.abs() > 450)
    delay = (t+torch.hypot(mx-x, my-y)/2250).clamp_max(.85)
    px, py = (mx+delay*mvx).clamp(-3600, 3600), (my+delay*mvy).clamp(-4200, 4200)
    dist = torch.hypot(px-x, py-y).clamp_min(1.)
    passed = outlets & (dist >= 800) & (dist <= 5500) & (d*(py-y) >= -1250) & (d*py >= -3600)
    ready = ((x-px)*nose[..., 0]+(y-py)*nose[..., 1])/dist
    receive = _clip(.5+.35*ready+.002*teams[..., 15]-(mz-250).relu()/750)

    def lanes(shoot, control, clear, outlet):
        return torch.cat((zero.expand_as(gx)+shoot, zero.expand_as(cx)+control,
                          zero.expand_as(clear_x)+clear, zero.expand_as(px)+outlet), -1)

    valid = torch.cat((shot, carry, (d*y < 3000).expand_as(clear_x), passed), -1)
    dx = lanes(gx, cx, clear_x, px)-x
    dy = lanes(5120*d, cy, clear_y, py)-y
    dz = lanes(155., 93., 240., 120.)-z
    value = lanes(.2+.15*urgency-.08*sides.abs(), .25*room-.28*defense,
                  defense-.9*cross, .22*d*(py-y)/dist)
    follow = lanes(0., follow, 0., receive)
    power = lanes(2000., 1020., 1780., 1500.)
    gap = torch.hypot(dx, dy).clamp_min(1.)
    alignment = (dx*ax+dy*ay)/(gap*approach)
    loft = power != 1020.
    pace = (power+.22*(dx*vx+dy*vy)/gap+.35*speed*loft).clamp_min(600.)
    travel = gap/pace
    travel = travel*(1+.015*travel)
    arc = (325*travel.square()).clamp_max(1500.)*loft
    safe = _window(teams.flip(1), nose.flip(1), x, y, z, dx, dy, dz, t, travel, arc)
    quality = (value+.85*safe+.2*follow-(.38+exposure)*(-safe).relu()
               -.38*(1-alignment)-.19*travel)
    lane = _stack(_clip(quality), safe, follow, d*dx/gap, d*dy/gap, (travel/3).clamp_max(1.))
    # Select before clipping the quality score, as in match_plans.plan.
    scores = quality.masked_fill(~valid, -torch.inf)
    best = torch.stack([scores[..., a:b].argmax(-1)+a for a, b in ((0, 3), (3, 6), (6, 8), (8, 8+k))], -1)
    chosen = lane.gather(2, best[..., None].expand(-1, -1, -1, 6))*valid.gather(2, best)[..., None]
    result = torch.cat((chosen.flatten(-2), cover, urgency, room, defense, t/3,
                        -torch.ones_like(sides)), -1)
    return result.repeat_interleave(k, dim=1)


def _pad_pair(scores):
    return torch.stack((scores[..., :28].argmax(-1), scores[..., 28:].argmax(-1)+28), -1)


def _sweep(cars, u, v, distance, speed, d):
    """Estimate first arrival of every other car at a pad, shared by both route blocks."""
    vx, vy, vz = cars[..., 3:6].unbind(-1)
    length = (u*vx[..., None]+v*vy[..., None])/speed.square().clamp_min(1.)[..., None]
    at = length.clamp(0., 1.)
    # First entry into the pickup approach corridor, including crossing traffic.
    miss = (u-at*vx[..., None]).square()+(v-at*vy[..., None]).square()
    time = (at-((245**2-miss).relu().sqrt()/speed[..., None].clamp_min(1.))).relu()
    blocking = ((miss < 245**2) & (cars[..., 18:19] < .5)
                & (cars[..., 2:3]+at*(vz[..., None]-325*at) < 230))
    # Only two minima are needed to exclude the observing car.
    arrival, idx = time.masked_fill(~blocking, torch.inf).topk(2, dim=1, largest=False)
    slots = torch.arange(d.shape[-1], device=cars.device)[None, :, None]
    return torch.where(idx[:, :1] == slots, arrival[:, 1:2], arrival[:, :1])


def routes(cars, ball, layout, pads, d, facing, active, role, motor, count, point, leader_point,
           end, support, eta, rival, danger, risk, earliest, margin, touched, yielding, guarding):
    """Price pads along both the motor's lane and the higher-level plan.

    These use the CPU's radius, pickup timing, alignment and detour budgets.
    Pad blocking is a shared sweep, without the CPU's secondary traffic
    simulation or optional wide support refill.
    """
    x, y, z, vx, vy = cars[..., :5].unbind(-1)
    bx, by, bvx, bvy = (ball[:, i:i+1] for i in (0, 1, 3, 4))
    fuel = cars[..., 15:16]
    speed = torch.hypot(vx, vy)
    fx, fy = facing.unbind(-1)
    px, py = layout.unbind(-1)
    u, v = px-x[..., None], py-y[..., None]
    dist = torch.hypot(u, v).clamp_min(1.)
    big = torch.arange(layout.shape[0], device=cars.device) >= 28
    wait = pads[:, None]
    radius = torch.where(big, 190., 125.)
    ahead = u*fx[..., None]+v*fy[..., None]
    across = v*fx[..., None]-u*fy[..., None]
    closing = (u*vx[..., None]+v*vy[..., None])/dist
    alignment = ahead/dist
    turn = torch.atan2(across, ahead)
    gap = torch.hypot(bx-x, by-y)
    pad_claim = _sweep(cars, u, v, dist, speed, d)
    grounded = active & (cars[..., 16] > .5)
    dx, dy = (end-cars[..., :2]).unbind(-1)
    direct = torch.hypot(dx, dy)[..., None]
    toward = u*dx[..., None]+v*dy[..., None]
    remaining = torch.hypot(dx[..., None]-u, dy[..., None]-v).clamp_min(1.)
    bend = (toward-dist.square())/(dist*remaining)
    extra = (dist+remaining-direct-radius*(1-bend)).relu()
    boost = fuel*big
    pace = closing.relu()
    top = (pace.clamp_min(1410)+30*boost).clamp_max(2300.)
    accel = 900.+990*(boost > 0)
    run = (dist-radius).clamp_min(1.)
    peak = torch.minimum(top, (pace.square()+2*accel*run).sqrt())
    arrival = (peak-pace)/accel+(run-(peak.square()-pace.square())/(2*accel)).relu()/peak
    valid = ((grounded & (z <= 50) & (vx*fx+vy*fy >= -.1*speed))[..., None]
             & (direct >= 550) & (dist > radius) & (dist <= torch.where(big, 3100., 2100.))
             & (dist+160 <= direct) & (toward >= .15*dist*direct) & (ahead >= .28*dist)
             & (closing >= .2*speed[..., None])
             & (across.abs() <= radius+(dist.square()-radius.square())/(260+.76*speed[..., None]))
             & (extra <= torch.where(big, 1350., 425.)) & (bend >= -.2)
             & (wait <= arrival) & (pad_claim > arrival+.1))
    cost = extra+120*arrival+100*turn.abs()+.1*speed[..., None]*(1.-bend)
    indices = _pad_pair((-cost).masked_fill(~valid, -torch.inf))
    first = motor == 0
    pressed = (margin < -.15) | (d*bvy < -650) | ((by*d < -1950) & (margin < .30))
    race = rival-eta
    ok = (grounded & ~guarding & ~touched & (cars[..., 15] < 50) & (gap >= 1050)
          & ~danger & (eta >= .9) & ~((risk > 0) & (earliest < 1.8))
          & ~(first & (rival < 3) & (race > -.40) & (race < .20)))
    setup = torch.where(first & (point[..., 2] > 310), 1.05, .45)
    test = (ok[..., None] & (arrival+setup[..., None] <= eta[..., None])
            & (torch.hypot(px-bx[..., None]-arrival*bvx[..., None],
                           py-by[..., None]-arrival*bvy[..., None]) >= 825)
            & (first[..., None] | ((by[..., None]+arrival*bvy[..., None]-py)*d[..., None] >= 370)
               | (v*d[..., None] <= -250)))
    budget = torch.where(big, 960.-14*fuel, 505.-15*fuel)
    capped = torch.where(extra <= torch.where(first[..., None], 185., 255.),
                         torch.minimum(budget, torch.where(first[..., None], 440., 530.)), 0.)
    last = (motor > 0) & (motor == count-1)
    budget = torch.where((first | pressed)[..., None], capped, budget*(1-.2*last[..., None]))
    # With no valid pad of a size, argmax returns its first index. That
    # placeholder must not outbid the valid route in the other size.
    gains = (budget-cost).masked_fill(~(test & valid), 0.).gather(-1, indices)
    chosen = (gains > 0) & (gains == gains.amax(-1, keepdim=True))
    valid_pair = valid.gather(-1, indices)
    flags = torch.where(chosen, -1., (wait.expand_as(dist).gather(-1, indices) <= 0).float())
    motor_features = _stack(alignment, across/dist, _clip(5*(turn-.095*cars[..., 8:9])),
                            (dist/3200).clamp_max(1.), _clip((dist+remaining-direct)/1100))
    pair = motor_features.gather(2, indices[..., None].expand(-1, -1, -1, 5))
    motor_result = torch.cat((pair, flags[..., None]), -1)*valid_pair[..., None]

    # The match actor values a pickup while challenging or rotating back.
    backing = race < -.22
    helper = role > 0
    behind = _stack(.45*bx, d*(d*by-2150).clamp_min(-4580.))
    destination = torch.where(helper[..., None], support,
                              torch.where(backing[..., None], behind, point[..., :2]))
    dx, dy = (destination-cars[..., :2]).unbind(-1)
    direct = torch.hypot(dx, dy)
    defense = (d*by < -2000) | ((d*by < 0) & (d*bvy < -900))
    allow = (grounded & ~touched & (z <= 70) & ~danger & ~yielding & (gap >= 900)
             & (eta >= .90) & ((risk <= 0.) | (earliest > 1.8))
             & (helper | (race.abs() >= .22) | (eta >= 1.6))
             & ~(helper & (direct < 275.+speed.square()/7000.))
             & ~(defense & (d*y < -3500) & (x.abs() < 1600)))
    extra = dist+torch.hypot(dx[..., None]-u, dy[..., None]-v)-direct[..., None]
    turn = (1-alignment)*(.2+speed[..., None]/7000)
    cost = extra/1600.+turn
    budget = torch.where((helper | backing)[..., None], torch.where(big, .72, .26),
                         (.7*race[..., None]).clamp_max(.42))
    need = ((24.-fuel)/16.).clamp(0., 1.)
    room = ~defense & (helper | ((eta > 1.6) & (rival > 1.25)))
    on_route = ((need > 0) & room[..., None] & (wait <= 0) & (alignment > .68)
                & (dist < direct[..., None]-300) & (closing >= 0)
                & (u*dx[..., None]+v*dy[..., None] > .7*dist*direct[..., None]))
    budget = torch.maximum(budget, .18*need*on_route)
    sweep = big & (alignment > .72) & (dist < 1700) & (fuel < 30)
    budget = torch.where(sweep & (helper | backing)[..., None] & (v*d[..., None] < -260), .95, budget)
    budget = torch.where(defense[..., None], budget.clamp_max(.18), budget)
    safe = (py-leader_point[..., 1:2])*d[..., None] < -300
    for aim in (ball[:, None], leader_point):
        rx, ry = aim[..., 0:1]-x[..., None], aim[..., 1:2]-y[..., None]
        t = ((rx*u+ry*v)/dist.square()).clamp(0., 1.)
        safe &= torch.hypot(t*u-rx, t*v-ry) >= 800.
    admit = (allow[..., None] & (fuel < 55) & (big | (fuel <= 36)) & (dist > 125)
             & (dist < torch.where(big, 2800., 1750.)) & (wait <= dist/2300)
             & (alignment >= torch.where(speed[..., None] > 1200, .6, .15))
             & (cost <= budget) & (~defense[..., None] | (v*d[..., None] <= 150))
             & (safe | ~helper[..., None]) & (pad_claim > dist/speed[..., None].clamp_min(1100)+turn+.08))
    score = (torch.where(big, 1.6, .58)+(36.-fuel)/55.-cost-dist/4000.
             +1.4*need*(1.-cost/.24).relu()*on_route+.65*sweep)
    score = score.masked_fill(~admit, -torch.inf)
    best = _pad_pair(score)
    flags = admit.gather(-1, best)
    values = _clip(score.gather(-1, best))
    steal = (py.expand_as(dist).gather(-1, best)[..., 1]*d > 0) & ~defense
    ratings = _stack(values[..., 0], values[..., 1], torch.where(steal, values[..., 1], -1.))
    match = _stack(admit, d[..., None]*u/2800, d[..., None]*v/2800, alignment, cost, dist/2800)
    match = match.gather(2, best[..., None].expand(-1, -1, -1, 6))*flags[..., None]
    return motor_result.flatten(-2), ratings, match.flatten(-2)
