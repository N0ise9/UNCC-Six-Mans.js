"""Credit the car that created an attacking opportunity in full league games."""
import torch

from gpu_match import HZ
from gpu_contested_rewards import _lane
from gpu_observations import _constants, _facing, _flight, _intercepts
from league_contact import SHOT_ACCELERATION


class Attack:
    def __init__(self, f):
        self.size = f.c//2
        self.direction = f.ball.new_tensor([1., -1.])
        self.t = _constants(f.ball.device, f.c)[5]
        self.buffers = []

        def state(dtype=torch.int32, *, team=False):
            buf = torch.zeros_like(f.scores if team else f.touched, dtype=dtype)
            self.buffers.append(buf)
            return buf

        self.shot, self.save, self.creating = state(), state(), state()
        self.origin, self.opening, self.start = (state(torch.float32) for _ in range(3))
        self.flight, self.loose, self.recovering = state(team=True), state(team=True), state()
        self.rebound_y = state(torch.float32, team=True)
        self.best, self.peak = state(torch.float32, team=True), state(torch.float32, team=True)
        self.quiet = state(team=True)
        self.forced, self.rebounded = (state(torch.bool, team=True) for _ in range(2))

    def reset(self):
        for buf in self.buffers:
            buf.zero_()

    def seats(self, mask):
        return mask.repeat_interleave(self.size, -1)

    def team(self, mask):
        return mask.reshape(-1, 2, self.size).any(-1)

    @staticmethod
    def target(ball, direction):
        """Standalone version of the direct, on-frame shot check."""
        t = _constants(ball.device, 2)[5]
        return _lane(ball, direction, min_speed=1.) & _flight(ball, t)[2].any(-1, keepdim=True)

    def opportunity(self, f, coast):
        """Compare two paths with identical car states and ball position.

        A bounded rating, not calibrated scoring odds. Forecast each side's
        earliest reachable ball, including a teammate across the box or a
        keeper who can cut out the pass. Use the driver's flight physics.
        """
        ball = torch.cat((coast, f.ball))
        cars = f.cars.repeat(2, 1, 1)
        path, valid, goal = _flight(ball, self.t)
        facing = _facing(cars[..., 9:12], cars[..., 9:11].norm(dim=-1))
        current, eta = _intercepts(cars, path, valid, self.t, facing, with_followup=True)
        # Second half of the batch is the real state for the next decision.
        self.forecast = tuple(v[f.n:] for v in (path, valid, goal, *current))
        eta = eta.view(-1, 2, self.size).amin(-1)
        # Use the same horizon for both paths. Sampling later for a slow
        # receiver would make a missing teammate appear to help the attack.
        index = (valid.sum(-1, keepdim=True)-1).clamp_max(21)
        target = path.gather(1, index[..., None].expand(-1, -1, 6))
        x = target[..., 0].abs()
        depth = (5120.-target[..., 1]*self.direction).clamp_min(1.)
        distance = torch.hypot((x-810.).relu(), depth)
        aperture = torch.atan2(1620.*depth, depth.square()+x.square()-810.**2)
        angle = (aperture/1.4).clamp_max(1.)
        attack = (1.-distance/5400.).clamp(0., 1.)
        race = (.5+(eta.flip(-1)-eta)/1.2).clamp(0., 1.)
        access = ((1.8-eta)/1.35).clamp(0., 1.)
        danger = attack*(.25+.75*angle)*race*access
        # A post or crossbar rebound must not become a direct shot.
        directed = goal.any(-1, keepdim=True) & (ball[:, 4:5]*self.direction > 0.)
        old, new = danger.chunk(2)
        return (new-old).relu(), directed.chunk(2)

    def step(self, x, f, restart, active, goals, control, held, quality, save, unsafe,
             coast, previous, on_target, gain, would_score):
        touch = f.touched.bool()
        unique = touch & (touch.sum(-1, keepdim=True) == 1)
        other = touch.any(-1, keepdim=True) & ~unique
        clean = unique & active & ~unsafe
        good = clean & (quality > 0)
        y = f.ball[:, 1:2]*self.direction
        vy = f.ball[:, 4:5]*self.direction
        prior = coast[:, 4:5]*self.direction
        end = restart[:, None]
        scored = self.seats(goals)
        # One budget per attacking sequence. A give-and-go, an idle pause
        # or repeated tiny touches must not repeatedly pay for the same chance.
        away = (y < 0.) & ~self.team(good) & ~held
        self.quiet.add_(1).clamp_max_(HZ).mul_(away)
        # A keeper can secure the ball before the six-frame save check
        # completes. Preserve already paid shot credit through that check.
        turnover = (held.flip(-1) | (self.quiet >= HZ)) & ~self.team((self.save > 0) | (self.shot > 0))
        self.best.masked_fill_(turnover, 0.)
        self.forced.masked_fill_(turnover, False)
        self.rebounded.masked_fill_(turnover, False)
        self.peak.masked_fill_(turnover, 0.)

        # On-target attempts need a new goal path and actual travel, a
        # verified opposing block, or a goal. A graze of a teammate's shot
        # cannot take ownership. Keep the original car through a follow-up.
        fresh = ~previous & (~would_score | ((vy-prior) > SHOT_ACCELERATION))
        shooter = good & self.seats(on_target & fresh)
        direct = (unique & scored & ~unsafe & ~x[:, :1, 13].bool() &
                  self.seats(fresh & (y >= 5120.) & (vy-prior > 90.)))
        launch = shooter & (self.shot == 0)
        self.origin.copy_(torch.where(launch, self.seats(y), self.origin))
        self.shot.masked_fill_(launch, 3*HZ)
        block = self.team((quality > 0) & self.seats(previous.flip(-1))).flip(-1)
        blocked = (self.shot > 0) & self.seats(block)
        live = (self.shot > 0) & ~other & self.seats(on_target | goals)
        arrived = live & ((self.seats(y)-self.origin >= 200.) | scored)
        # A block is only a forced save if it passes the defender's own
        # six-decision confirmation. Intervening touches cancel that check.
        self.save.sub_(1).clamp_min_(0).masked_fill_(blocked, 6)
        self.save.mul_(~end & ~self.seats(self.team(touch) | on_target))
        stopped = (self.save == 1) & self.seats(self.team(save > 0).flip(-1)) & ~unsafe
        forced = .05*(stopped & ~self.seats(self.forced))
        self.forced.logical_or_(self.team(stopped))
        self.shot.sub_(1).clamp_min_(0).mul_(live & ~end & ~unsafe)
        delivered = (arrived | direct | stopped) & ~unsafe

        # A setup must improve the outlook on the touch itself and the
        # ball must then actually travel closer to the goal. No payment
        # for a forecast that a defender immediately cuts out.
        distance = torch.hypot((f.ball[:, 0:1].abs()-810.).relu(), (5120.-y).relu())
        create = (clean & self.seats((gain > .045) & (y > -700.) & (vy > 100.)
                                     & ~on_target & ~previous) &
                  ((f.ball[:, 3:6]-coast[:, 3:6]).norm(dim=-1, keepdim=True) > 150.))
        self.creating.mul_(~other & ~unsafe & ~end & self.seats(vy > 0.))
        setup = create & (self.creating == 0)
        self.creating.masked_fill_(setup, HZ)
        self.start.copy_(torch.where(setup, self.seats(distance), self.start))
        self.opening.copy_(torch.where(setup, self.seats(gain), self.opening))
        realized = ((self.creating > 0) & (self.start-self.seats(distance) >= 220.) &
                    ~self.seats(on_target))
        self.creating.sub_(1).clamp_min_(0).masked_fill_(realized | shooter, 0)
        prior_best = self.seats(self.best)
        shot = (.15-prior_best).relu()*delivered
        chance = (.15*self.opening-prior_best).relu()*realized*~delivered
        self.best.add_((shot+chance).view(f.n, 2, self.size).sum(-1)).clamp_max_(.15)

        # Recover a loose ball following a blocked shot or an observed
        # rebound off the opposing frame/backboard. Only the next attacker
        # to actually regain control or improve the play can claim it.
        frame = ((self.flight > 0) & (y > 4560.) & (prior > 400.) & (vy < -120.)
                 & (f.ball[:, :1].abs() < 1750.) & ~touch.any(-1, keepdim=True))
        attempt = self.team(good) & (vy > 650.) & (y > 1300.)
        self.flight.sub_(1).clamp_min_(0).mul_(~touch.any(-1, keepdim=True)).masked_fill_(attempt, 2*HZ)
        bounce = frame | (self.team(blocked) & (y > 1900.))
        catch = clean & self.seats((self.loose > 0) & (y > 1000.) &
                                   ((self.rebound_y-y > 140.) | (self.loose < HZ-2)))
        self.recovering.mul_(~other & ~unsafe & ~end).masked_fill_(catch, 4)
        # The recovery itself can send the ball right back into the board.
        # Like a forced save, pay once across all attackers in this sequence.
        recovered = (self.recovering > 0) & (good | (control >= 3)) & ~self.seats(self.rebounded)
        self.rebounded.logical_or_(self.team(recovered))
        self.recovering.sub_(1).clamp_min_(0).masked_fill_(recovered, 0)
        self.loose.sub_(1).clamp_min_(0).mul_(~touch.any(-1, keepdim=True) &
                                             ~held.flip(-1)).masked_fill_(bounce, HZ)
        self.rebound_y.copy_(torch.where(bounce, y, self.rebound_y))

        # Label only the carrier moving the ball into new attacking ground.
        # Circling, sitting in their half or watching a shot earns nothing.
        progress = (y > self.peak+5.) & (y > 700.) & (vy > 180.)
        pressing = (active & ~unsafe & (control >= 3) & self.seats(progress) &
                    (f.cars[..., 4]*self.seats(self.direction[None]) > 150.))
        pressed = self.team(pressing)
        self.peak.copy_(torch.where(pressed, y, self.peak))

        # Clear the individual fields after settling terminal contributions.
        for buf in self.buffers:
            buf.masked_fill_(end, 0)
        return shot, forced, .06*recovered, pressing, chance
