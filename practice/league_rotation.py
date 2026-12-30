"""Per-car rotation feedback for the autonomous league's 15 Hz decisions."""
import torch

from gpu_match import HZ


class Rotation:
    def __init__(self, f):
        size = f.c // 2
        self.direction = f.ball.new_tensor([1.] * size + [-1.] * size)[None]
        ids = torch.arange(f.c, device=f.ball.device)
        self.rivals = ids[:, None] // size != ids // size
        self.mates = (ids[:, None] != ids) & ~self.rivals
        self.scale = f.ball.new_tensor([4100., 5200., 2050.])
        self.offset = f.ball.new_tensor([8200., 10400., 2050.])
        self.overrun, self.crowd, self.ready, self.cut, self.cooldown, self.involved, self.retreat = (
            torch.zeros_like(f.touched, dtype=torch.int32) for _ in range(7))
        self.feed, self.finish, self.excused = (torch.zeros_like(self.overrun) for _ in range(3))
        self.origin = torch.zeros_like(f.touched)
        self.net_ticks = torch.zeros_like(self.overrun)
        self.net_position, self.net_nose = (torch.zeros_like(f.cars[..., :2]) for _ in range(2))
        self.net_idle = torch.zeros_like(f.touched)

    def reset(self):
        for state in (self.overrun, self.crowd, self.ready, self.cut, self.cooldown,
                      self.involved, self.retreat, self.origin, self.feed, self.finish, self.excused,
                      self.net_ticks, self.net_position, self.net_nose, self.net_idle):
            state.zero_()

    def _net_idle(self, f, active, speed, collision):
        # World coordinates work for either net and either team. Require the
        # center behind the line and the nose within 60 degrees of the back.
        car = f.cars
        pos, nose = car[..., :2], car[..., 9:11]
        y = pos[..., 1]
        inside = (y.abs() > 5120.) & (y.abs() < 6000.) & (pos[..., 0].abs() < 893.)
        grounded = car[..., 16].bool() & (car[..., 2] < 45.)
        # Active excludes restarts, kickoffs and demos. A save, a bump or
        # movement interrupts the hold even if the car stops again at once.
        still = (active & inside & grounded & (nose[..., 1]*y.sign() >= .5)
                 & ~f.touched.bool() & (speed <= 75.) & (car[..., 3:6].norm(dim=-1) <= 75.))
        if collision is not None:
            still &= ~collision

        # A car pushing into the wall can get a sharp angular impulse on
        # every few ticks without actually turning. Measure heading and
        # displacement from the start of the hold so real turns, including
        # a slow reverse out of the net, still break the three-second timer.
        drift = (pos-self.net_position).square().sum(-1) > 60.**2
        turned = (nose-self.net_nose).square().sum(-1) > .26**2
        self.net_ticks.masked_fill_(drift | turned, 0).add_(1).clamp_max_(3*HZ+1).mul_(still)
        start = (self.net_ticks == 1)[..., None]
        self.net_position.copy_(torch.where(start, pos, self.net_position))
        self.net_nose.copy_(torch.where(start, nose, self.net_nose))
        self.net_idle.copy_(self.net_ticks > 3*HZ).mul_(-.015/HZ)

    def _wrong_side(self, x, f, active, y, depth, velocity, speed, skill, collision, unsafe):
        # Count the whole excursion. One useful decision cannot reset the
        # ramp, and alternating exceptions cannot shelter a permanent camper.
        wrong = active & (depth < -120.) & (y > -2560.)
        self.overrun.add_(1).clamp_max_(3*HZ).mul_(wrong)
        penalty = -(self.overrun - 6).clamp_min(0).float() * (.0075 / (HZ*(3*HZ-6)))
        vy = velocity[..., 1]
        returning = (y > 0.) & (vy < -900.) & (vy < -.65*speed)

        touch = f.touched.bool()
        lost = (self.rivals & touch[:, None, :]).any(-1)
        safe = active & ~x[..., 27].bool() & ~lost
        if unsafe is not None:
            safe &= ~unsafe
        by = y+depth
        upfield = f.ball[:, 4:5]*self.direction
        attacking = safe & (y > 0.) & (by > 0.)

        # Allow half a second to finish a verified attacking mechanic or
        # clear a defender in the path of an advancing ball. A hit out in
        # the corner, a travel flip or a teammate bump cannot open the window.
        finish = torch.zeros_like(active) if skill is None else skill > 0.
        if collision is not None:
            crossing = -depth/upfield.clamp_min(1.)
            lane = f.ball[:, :1] + f.ball[:, 3:4]*crossing
            finish |= (collision & (upfield > 350.) & (y > 2400.) & (crossing > 0.) & (crossing < 1.5)
                       & (f.cars[..., 0].abs() < 2000.) & ((f.cars[..., 0]-lane).abs() < 1000.))
        self.finish.sub_(1).clamp_min_(0).masked_fill_(finish, 8).mul_(attacking)
        useful = returning | (self.finish > 0)

        if f.c > 2:
            # Keep the actual passer across role changes. A new touch,
            # demolition or dangerous turnover cancels the old pass.
            hits = touch.sum(-1, keepdim=True)
            sent = touch & (hits == 1) & (upfield > 350.)
            self.feed.sub_(1).clamp_min_(0).masked_fill_(hits > 0, 0).masked_fill_(sent, HZ).mul_(safe)
            pass_play = (self.mates & (self.feed > 0)[:, None, :]).any(-1)
            back = active & (depth > 180.) & (depth > .35*vy)
            covered = (self.mates & back[:, None, :]).any(-1)

            # The car must be driving toward a reachable forecast point.
            # A receiver can become first to the ball after the pass.
            route = (x[..., 22:25]-x[..., :3])*self.scale
            toward = (velocity*route).sum(-1)/route.norm(dim=-1).clamp_min(1.)
            eta = x[..., 21]*3.
            competitive = x[..., 25]*4. >= -.20
            viable = (attacking & (eta <= 1.25) & competitive
                      & (toward > 300.) & (toward > .55*speed))
            target = x[..., 23]*5200.
            receiving = pass_play & (upfield > 350.) & (target > y-250.)
            # A predicted return stays inside the back wall even though
            # straight flight would cross it. Also allow the outgoing leg.
            bank = (by+upfield*eta > 5027.) & (target < 5027.)
            rebound = (target > 2700.) & (bank | ((by > 3700.) & (upfield < -350.)))
            first = (x[..., 26] == 0.) & (eta <= .8) & (target > 0.)
            useful |= viable & (receiving | (covered & (first | rebound)))

            # Reduce the cost only when a goal-side teammate can contest
            # the next ball. An incoming shot or lost touch restores the
            # full rate immediately, without restarting the ramp.
            defender = back & (eta <= 1.6) & competitive
            protected = safe & (self.mates & defender[:, None, :]).any(-1)
            settled = attacking & (upfield >= -350.)
            penalty *= 1. - .25*protected - .25*(protected & settled)

        self.excused.add_(useful).clamp_max_(2*HZ+1).mul_(wrong)
        return penalty.masked_fill_(useful & (self.excused <= 2*HZ), 0.)

    def step(self, x, f, active, *, skill=None, collision=None, unsafe=None, geometry=None):
        # Relative y increases toward the other goal on either team.
        y = f.cars[..., 1] * self.direction
        depth = f.ball[:, 1:2] * self.direction - y
        if geometry is None:
            velocity = x[..., 3:6] * 2300.
            if f.c > 2:
                delta = x[..., 15:18] * self.offset
                gap = delta.norm(dim=-1)
                closing = (delta * velocity).sum(-1) / gap.clamp_min(1.)
        else:
            _, gap, velocity, closing = geometry
        speed = velocity.norm(dim=-1)
        self._net_idle(f, active, speed, collision)
        wrong_side = self._wrong_side(x, f, active, y, depth, velocity, speed, skill, collision, unsafe)
        if f.c == 2:
            return wrong_side, torch.zeros_like(y), torch.zeros_like(y)

        # Use the forecast, roles and motion available BEFORE the decision.
        # A ball travelling toward a stationary car isn't a commitment by it.
        rank = x[..., 26]
        danger = x[..., 27].bool()
        eta = 3.*x[..., 21]
        leader = active & (rank == 0)
        support = active & (rank > 0) & ~danger
        coming = (closing > 300.) & (closing > .66*speed)
        carrying = (gap < 260.) & (x[..., 14].bool() | (closing > 100.))
        committed = leader & (carrying | (coming & (eta <= .60) & (gap < 1100.)))
        mates = self.mates & active[:, None, :]
        lead = mates & leader[:, None, :]
        lead_eta = eta[:, None, :].masked_fill(~lead, 4.).amin(-1)

        # Require actual overlapping approaches. A retreating teammate, an
        # available pass farther downfield or an emergency save is not a cut.
        point = x[..., 22:25] * self.scale
        overlap = (point[:, :, None] - point[:, None]).square().sum(-1) < 530.**2
        priority = carrying[:, None, :] | (eta[:, :, None] > eta[:, None, :] + .07)
        conflict = (lead & committed[:, None, :] & priority & overlap).any(-1)
        cutting = support & coming & (eta < .85) & (gap < 1100.) & conflict
        self.cut.add_(1).clamp_max_(3).mul_(cutting)
        self.cooldown.sub_(1).clamp_min_(0).mul_(active)
        foul = (self.cut == 2) & (self.cooldown == 0)
        self.cooldown.masked_fill_(foul, 2*HZ)

        # Judge actual separation in 3D, excluding demoed cars. Charge the
        # lower-priority seat only, after giving crossing traffic time to pass.
        pos = f.cars[..., :3]
        distance2 = (pos[:, :, None] - pos[:, None]).square().sum(-1)
        ahead = (rank[:, :, None] > rank[:, None, :]) & (y[:, None, :] > 0.)
        close = support & (y > 0.) & (mates & ahead & (distance2 < 600.**2)).any(-1)
        self.crowd.add_(1).clamp_max_(6).mul_(close)
        separated = ~(mates & (distance2 < 850.**2)).any(-1)
        cover = rank == 1.  # Third car has a deeper supporting lane.
        room = (support & separated & (depth > 250.) & (lead_eta <= 1.6)
                & (gap >= 800.) & (gap <= 3000.+800.*cover) & (eta <= 2.1+.45*cover))

        # Accumulate readiness only while a teammate has a playable ball.
        # Redeem it on a clean advance. Parking or repeating a touch does
        # not pay by itself, and an entire second can earn at most .006.
        ready = room & (closing >= -350.) & (lead_eta <= 1.)
        self.ready.add_(1).clamp_max_(HZ).mul_(ready)
        touch = f.touched.bool()
        upfield = f.ball[:, 4:5] * self.direction
        progress = (upfield > 0.) & (upfield - 6000.*x[..., 19] > 100.)
        advance = (lead & touch[:, None, :]).any(-1) & (touch.sum(-1, keepdim=True) == 1)
        earned = advance & progress & (self.ready >= 3)
        spacing = (.006/HZ) * (self.ready * earned - (self.crowd == 6).int())
        self.ready.masked_fill_(advance, 0)

        # An empty car recently involved in the play is beaten to the next
        # ball. Only encourage leaving when outside the blocking corridor,
        # with another player available to take over.
        self.involved.sub_(1).clamp_min_(0).masked_fill_(touch | committed, HZ).mul_(active)
        bx, by = f.ball[:, :1], depth+y
        lane_x = bx * ((y+5120.) / (by+5120.).clamp_min(1.)).clamp(0., 1.)
        outside = (depth < -120.) | ((pos[..., 0] - lane_x).abs() > 900.)
        beaten = (x[..., 25]*4. < -.35) & (lead_eta + .25 < eta) & (lead_eta <= 1.6)
        start = (support & (self.involved > 0) & (self.retreat == 0) & outside & beaten
                 & (x[..., 10] <= .01) & (gap > 420.) & ~touch)
        self.origin.copy_(torch.where(start, y, self.origin))
        self.retreat.sub_(1).clamp_min_(0).masked_fill_(start, 2*HZ)
        self.retreat.mul_(support & ~cutting & ~touch & lead.any(-1))
        yielded = (self.retreat > 0) & room & (self.origin - y >= 650.)
        self.involved.masked_fill_(start | yielded, 0)
        self.retreat.masked_fill_(yielded, 0)
        rotation = .015*yielded - .024*foul
        return wrong_side, rotation, spacing
