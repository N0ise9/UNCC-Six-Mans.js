"""Small per-car contribution alongside the league's shared match outcome."""
import torch

from gpu_match import HZ

# Keep the physical contact tests independent of the match reward scale.
TOUCH_SCALE = .5
SHOT_ACCELERATION = 350.


class PlayCredit:
    """One approach earns at most .045 impact, .01 preparation and .015 speed."""
    def __init__(self, f):
        self.remaining = torch.zeros_like(f.touched, dtype=torch.int32)
        self.air = torch.zeros_like(f.touched)
        self.reserve = torch.zeros_like(f.touched)
        self.best = torch.zeros_like(f.touched)
        self.age = torch.zeros_like(self.remaining)
        self.pending = torch.zeros_like(f.touched)
        self.block = torch.zeros_like(f.touched, dtype=torch.bool)
        self.paid = torch.zeros_like(self.block)
        self.goals = f.ball.new_tensor([[0., 5120., 320.], [0., -5120., 320.]])

    def reset(self):
        for state in (self.remaining, self.air, self.reserve, self.best, self.age,
                      self.pending, self.block, self.paid):
            state.zero_()

    def _speed(self, x, f, quality, before, after, secured, goals, active):
        """Keep the contributor's speed, then wait up to two seconds for proof."""
        size = f.c//2
        # A second touch in a paid play cannot queue another payment
        # that would arrive after the car rotates out.
        speed = x[..., 3:6].norm(dim=-1).clamp_max(1.)
        self.age.add_(1).clamp_max_(2*HZ+1)
        self.pending.masked_fill_(self.age > 2*HZ, 0.)
        # Follow-through must not restart a save timer or replace a useful
        # approach with the slower speed after impact.
        offer = speed*quality
        hit = (offer > self.pending) & ~self.paid & ~(self.block & (self.pending > 0))
        self.pending.copy_(torch.where(hit, offer, self.pending))
        self.age.masked_fill_(hit, 0)
        self.block.copy_(torch.where(hit, (before < 0).repeat_interleave(size, -1), self.block))

        opponent = f.touched.bool().view(f.n, 2, size).any(-1).flip(-1)
        interrupted = (opponent | (after < 0)).repeat_interleave(size, -1)
        # A shot can take longer to cross the field than it takes for its
        # shooter to rotate away. Keep the original hit until it resolves.
        scored = goals.repeat_interleave(size, -1)
        expired = ~active & ~scored
        self.pending.masked_fill_(expired | interrupted, 0.)
        # The clearing touch starts the first of six safe intervals.
        result = scored | secured | (self.block & (self.age >= 5))
        award = .015*self.pending*result*~self.paid
        self.paid.logical_or_(award > 0).logical_and_(self.remaining > 0)
        self.pending.masked_fill_(result | ~active, 0.)
        return award

    def step(self, x, f, before, after, stopped, secured, goals, self_threat=None):
        # x is the full roster immediately before the first command, including
        # boost before either half of this physics interval. Never resample
        # during a carry, a second touch, a role change or an optimizer step.
        touch = f.touched.bool()
        active = ~(stopped[:, None] | f.cars[..., 18].bool())
        eta = x[..., 21]*3.
        inside = self.remaining > 0
        enter = ~inside & ((eta <= 1.) | touch) & active
        self.pending.masked_fill_(enter, 0.)
        close = enter | (inside & (eta <= 1.5)) | touch
        self.remaining.sub_(1).clamp_min_(0).masked_fill_(close, HZ).mul_(active)
        self.reserve.copy_(torch.where(enter, x[..., 10].clamp(0., 1.), self.reserve))
        self.air.add_(1.).mul_((x[..., 11] < .5) & active)

        # Blue seat zero has world-frame velocity. Project the change onto
        # both goals so a hard hit toward our own net cannot earn a bonus.
        axes = torch.nn.functional.normalize(self.goals-f.ball[:, None, :3], dim=-1)
        dv = f.ball[:, 3:6]-6000.*x[:, 0, 18:21]
        impulse = (dv*(axes[:, 0]-axes[:, 1])).sum(-1)/(2.*2300.)
        # Creating or removing an immediate shot outranks raw power.
        swing = torch.stack((impulse, -impulse), -1).clamp(-1., 1.)
        change = after-before
        # Merely slowing a shot that still projects into our net is no save.
        value = torch.where(change == 0, swing, change.sign()).relu().masked_fill_(after < 0, 0.)
        # A light graze of an existing shot must not cash the reserve,
        # boost touch quality, or queue a speed payment on the eventual goal.
        # Use the same material acceleration test as a first-time reception.
        gain = torch.stack((dv[:, 1], -dv[:, 1]), -1)
        value.masked_fill_((before > 0) & (gain <= SHOT_ACCELERATION), 0.)
        # One interval of gravity and drag can change velocity by roughly
        # 55 uu/s even without a hit. Do not cash a reserve for that alone.
        changed = dv.norm(dim=-1, keepdim=True) > 56.
        solo = touch & (touch.sum(-1, keepdim=True) == 1) & active & changed
        quality = value.repeat_interleave(f.c//2, -1)*solo
        if self_threat is not None:
            quality.masked_fill_(self_threat, 0.)
        self.quality = quality

        height = ((x[..., 2]*2050.-150.)/850.).clamp(0., 1.)
        aerial = height*(self.air/HZ).clamp_max(1.)
        impact = TOUCH_SCALE*(.06+.03*aerial)*quality
        improved = (impact-self.best).relu()
        self.best.add_(improved)
        # Cash the entry reserve on the first useful contact only. Spending
        # the last unit to make a save never reduces that save's value.
        preparation = .01*self.reserve.sqrt()*quality
        self.reserve.masked_fill_((quality > 0) | (self.remaining == 0), 0.)
        self.best.masked_fill_(self.remaining == 0, 0.)
        speed = self._speed(x, f, quality, before, after, secured, goals, active)
        return improved, preparation, speed
