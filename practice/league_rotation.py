"""Per-car rotation feedback for the autonomous league's 15 Hz decisions."""
import torch

from gpu_match import HZ


def lane_cover(feed, lateral, depth, gap, y, z, vy):
    """A second defender can protect the counter without chasing the clearance."""
    return (feed & (lateral <= 950.) & (depth > 400.) & (gap <= 3000.)
            & (y > -5120.) & (z < 450.) & (vy >= -350.))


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
        self.blocked, self.returned, self.rescue, self.guarded = (
            torch.zeros_like(self.overrun) for _ in range(4))
        self.cut_window = torch.zeros_like(f.touched, dtype=torch.bool)
        self.paid = torch.zeros_like(self.cut_window)
        self.handoff = torch.zeros_like(self.retreat)
        self.support_origin = torch.zeros_like(f.cars[..., :2])
        self.support_target = torch.zeros_like(self.support_origin)
        self.rescue_origin = torch.zeros_like(f.cars[..., :3])
        self.net_ticks = torch.zeros_like(self.overrun)
        self.net_position, self.net_nose = (torch.zeros_like(f.cars[..., :2]) for _ in range(2))
        self.net_idle = torch.zeros_like(f.touched)

    def reset(self):
        for state in (self.overrun, self.crowd, self.ready, self.cut, self.cooldown,
                      self.involved, self.retreat, self.origin, self.feed, self.finish, self.excused,
                      self.blocked, self.cut_window, self.returned, self.paid, self.handoff,
                      self.support_origin, self.support_target,
                      self.rescue, self.guarded, self.rescue_origin,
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
        # Positional risk is a small hint. Ten seconds at maximum exposure
        # costs one ordinary full-strength touch, far less than a missed save.
        penalty = -(self.overrun - 6).clamp_min(0).float() * (.003 / (HZ*(3*HZ-6)))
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
            margin = x[..., 25]*4.
            competitive = margin >= -.20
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

            # Playing ahead of a covered attack is not defensive exposure.
            # Require a goal-side teammate clearly first to a reachable ball
            # and no immediate challenge. Keep the ramp through possession so
            # a turnover, counter or missing cover restores the cost at once.
            defender = back & (eta <= 1.6) & (margin > .10) & (eta+margin > .60)
            protected = (self.mates & defender[:, None, :]).any(-1)
            penalty.masked_fill_(attacking & (upfield >= -350.) & protected, 0.)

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
        if unsafe is not None:
            danger = danger | unsafe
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
        # A cut can change the role immediately. Keep its cost on the same
        # seat through the approach, never into a new play or emergency.
        touch = f.touched.bool()
        other = touch.sum(-1, keepdim=True) > touch.int()
        same_play = active & ~danger & ~other & mates.any(-1)
        self.blocked.sub_(1).clamp_min_(0).mul_(same_play).masked_fill_(foul, round(.8*HZ)+1)
        self.cut_window.copy_(self.blocked > 0)

        # Judge actual separation in 3D, excluding demoed cars. Charge the
        # lower-priority seat only, after giving crossing traffic time to pass.
        pos = f.cars[..., :3]
        distance2 = (pos[:, :, None] - pos[:, None]).square().sum(-1)
        ahead = (rank[:, :, None] > rank[:, None, :]) & (y[:, None, :] > 0.)
        close = support & (y > 0.) & (mates & ahead & (distance2 < 600.**2)).any(-1)
        self.crowd.add_(1).clamp_max_(6).mul_(close)
        separated = ~(mates & (distance2 < 850.**2)).any(-1)
        cover = rank == 1.  # Third car has a deeper supporting lane.
        # A teammate has to actually approach or take the ball, rather
        # than simply inheriting the lead when another car peels away.
        pressing = (closing > 250.) & (closing > .55*speed) & (eta <= .8) & (gap < 1450.)
        takes = leader & (pressing | carrying | touch)
        partner = (lead & takes[:, None, :]).any(-1)
        clear = support & lead.any(-1) & ~cutting & ~self.cut_window & ~touch
        if collision is not None:
            clear &= ~collision
        spaced = clear & separated & (depth > 250.) & (gap >= 800.) & (gap <= 3000.+800.*cover)
        room = spaced & (eta <= 2.5)
        # A new focal or opposing touch opens a new play. Swapping roles,
        # crossing a threshold twice or a partner tapping cannot refill it.
        lost = (self.rivals & touch[:, None, :]).any(-1)
        self.paid.logical_and_(active & ~touch & ~lost)

        # A fast second approach to the first car's intercept is not
        # support, even before it is near enough to qualify as a cut.
        route = point[..., :2] - x[..., :2]*self.scale[:2]
        cross = (route[..., 0]*velocity[..., 1] - route[..., 1]*velocity[..., 0]).abs()
        same_line = (cross < 530.*velocity[..., :2].norm(dim=-1)) & (closing > 900.)
        chasing = coming & conflict & (same_line | ((eta < 1.25) & (gap < 1800.)))
        ready = room & (closing >= -350.) & partner & ~lost & ~chasing
        # Freeze the playable point at the start of this approach. Driving
        # an arc around it or letting it drift closer is not an improvement.
        beginning = (self.ready == 0)[..., None]
        self.support_origin.copy_(torch.where(beginning, pos[..., :2], self.support_origin))
        self.support_target.copy_(torch.where(beginning, point[..., :2]*self.direction[..., None],
                                              self.support_target))
        self.ready.add_(1).clamp_max_(HZ).mul_(ready)
        moved = (pos[..., :2]-self.support_origin).square().sum(-1) > 90.**2
        gain = ((self.support_target-self.support_origin).norm(dim=-1)
                - (self.support_target-pos[..., :2]).norm(dim=-1))
        opened = (self.ready >= 3) & moved & (gain > 60.) & (speed > 150.)
        # Holding a good position is useful too, once a teammate has
        # actually advanced play. Waiting or repeated taps alone earn zero.
        upfield = f.ball[:, 4:5] * self.direction
        progress = (upfield > 0.) & (upfield - 6000.*x[..., 19] > 100.)
        advance = (lead & touch[:, None, :]).any(-1) & (touch.sum(-1, keepdim=True) == 1)
        held = advance & progress & (self.ready >= 3)
        self.ready.masked_fill_(advance, 0)

        # Require a better committed teammate and actual homeward travel
        # into support. Boost remaining says nothing about whose ball it is.
        self.involved.sub_(1).clamp_min_(0).masked_fill_(takes | touch, HZ).mul_(active & ~danger)
        bx, by = f.ball[:, :1], depth+y
        lane_x = bx * ((y+5120.) / (by+5120.).clamp_min(1.)).clamp(0., 1.)
        lateral = (pos[..., 0]-lane_x).abs()
        beaten = (depth < -100.) | ((self.involved > 0) & (lateral > 950.))
        start = (clear & partner & (lead_eta+.10 < eta) & beaten & (self.retreat == 0)
                 & (gap > 320.) & (gap < 2100.))
        self.origin.copy_(torch.where(start, y, self.origin))
        self.retreat.sub_(1).clamp_min_(0).masked_fill_(start, 2*HZ)
        # Preserve an advancing teammate's actual hit only during this
        # rotation. Another contact or the ball coming back ends the link.
        sent = leader & touch & (touch.sum(-1, keepdim=True) == 1) & progress & (upfield > 350.)
        self.handoff.sub_(1).clamp_min_(0).masked_fill_(touch.any(-1, keepdim=True), 0)
        self.handoff.masked_fill_(sent, 2*HZ).mul_(active & ~danger & (upfield > 0.))
        # Both counters start at two seconds. An older hit cannot qualify.
        fed = mates & (self.handoff[:, None, :] >= self.retreat[..., None]) & (self.retreat > 0)[..., None]
        abandoned = (lead & (closing < -180.)[:, None, :] & ~fed).any(-1)
        self.retreat.mul_(clear & ~abandoned & ~lost)
        engaged = (lead & (self.involved > 0)[:, None, :]).any(-1) | fed.any(-1)
        guarded_lane = lane_cover(fed.any(-1), lateral, depth, gap, y, pos[..., 2], velocity[..., 1])
        back = ((self.retreat > 0) & spaced & ((eta <= 2.5) | guarded_lane)
                & engaged & (self.origin-y >= 450.))
        self.returned.add_(1).clamp_max_(3).mul_(back)
        yielded = self.returned == 3
        self.involved.masked_fill_(start | yielded, 0)
        self.retreat.masked_fill_(yielded, 0)

        # Last back under pressure. Judge the move against the original
        # opening so a drifting ball cannot close the lane for a parked car.
        alone = ~(mates & ~takes[:, None, :] & (depth[:, None, :] >= 200.) &
                  (y[:, None, :] <= y[..., None]+300.)).any(-1)
        pressure = (x[..., 19] < -.10) | (eta+4.*x[..., 25] < .9)
        exposed = (depth < 250.) | (lateral > 950.)
        rescue = clear & alone & exposed & pressure & (by < 1700.) & (self.rescue == 0)
        origin = torch.stack((lane_x, y, lateral), -1)
        self.rescue_origin.copy_(torch.where(rescue[..., None], origin, self.rescue_origin))
        self.rescue.sub_(1).clamp_min_(0).masked_fill_(rescue, 2*HZ).mul_(clear)
        home = self.rescue_origin[..., 1]-y > 200.
        # A lateral recovery must have moved toward the original goal lane.
        close_lane = self.rescue_origin[..., 2]-(pos[..., 0]-self.rescue_origin[..., 0]).abs() > 200.
        guarded = ((self.rescue > 0) & ~exposed & (home | close_lane) & separated
                   & (y > -5120.) & (pos[..., 2] < 450.) & (speed > 150.))
        self.guarded.add_(1).clamp_max_(3).mul_(guarded)
        recovered = self.guarded == 3
        self.rescue.masked_fill_(recovered, 0)

        allowed = ~self.paid & ~lost
        rotation = .035*(yielded & allowed) - .024*foul
        support_credit = torch.maximum(.018*opened, .006*held)
        support_credit = torch.maximum(.025*recovered, support_credit*(self.retreat == 0)*(self.rescue == 0))
        spacing = support_credit*allowed*~yielded - (.006/HZ)*(self.crowd == 6)
        self.paid.logical_or_((spacing > 0.) | (rotation > 0.))
        return wrong_side, rotation, spacing
