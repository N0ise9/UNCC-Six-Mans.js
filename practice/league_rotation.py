"""Per-car rotation feedback for the autonomous league's 15 Hz decisions."""
import torch

from gpu_match import HZ


class Rotation:
    def __init__(self, f):
        size = f.c // 2
        self.direction = f.ball.new_tensor([1.] * size + [-1.] * size)[None]
        ids = torch.arange(f.c, device=f.ball.device)
        self.mates = (ids[:, None] != ids) & (ids[:, None] // size == ids // size)
        self.scale = f.ball.new_tensor([4100., 5200., 2050.])
        self.offset = f.ball.new_tensor([8200., 10400., 2050.])
        self.overrun, self.crowd, self.ready, self.cut, self.cooldown, self.involved, self.retreat = (
            torch.zeros_like(f.touched, dtype=torch.int32) for _ in range(7))
        self.origin = torch.zeros_like(f.touched)

    def reset(self):
        for state in (self.overrun, self.crowd, self.ready, self.cut, self.cooldown,
                      self.involved, self.retreat, self.origin):
            state.zero_()

    def step(self, x, f, active):
        # Relative y increases toward the other goal on either team. Leave room
        # for a close touch and a brief overrun before the cost starts to rise.
        y = f.cars[..., 1] * self.direction
        depth = f.ball[:, 1:2] * self.direction - y
        wrong = active & (depth < -120.) & (y > -2560.)
        self.overrun.add_(1).clamp_max_(3*HZ).mul_(wrong)
        wrong_side = -(self.overrun - 6).clamp_min(0).float() * (.0075 / (HZ*(3*HZ-6)))
        if f.c == 2:
            return wrong_side, torch.zeros_like(y), torch.zeros_like(y)

        # Use the forecast, roles and motion available BEFORE the decision.
        # A ball travelling toward a stationary car isn't a commitment by it.
        rank = x[..., 26]
        danger = x[..., 27].bool()
        eta = 3.*x[..., 21]
        leader = active & (rank == 0)
        support = active & (rank > 0) & ~danger
        delta = x[..., 15:18] * self.offset
        gap = delta.norm(dim=-1)
        velocity = x[..., 3:6] * 2300.
        closing = (delta * velocity).sum(-1) / gap.clamp_min(1.)
        coming = (closing > 300.) & (closing > .66*velocity.norm(dim=-1))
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
