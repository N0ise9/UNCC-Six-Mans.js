"""Per-car credit for beating pressure, delivering a pass and setting up a goal."""
import torch

from gpu_match import HZ
from league_contact import SHOT_ACCELERATION

DELIVERY, RECEPTION = .08, .04


class Passing:
    # Same directed flight and attribution window as the CPU outcome judge.
    WINDOW = 42

    def __init__(self, f):
        self.size = f.c // 2
        self.direction = f.ball.new_tensor([1.] * self.size + [-1.] * self.size)
        self.scale = f.ball.new_tensor([8200., 10400., 2050.])
        self.carrier, self.press, self.beaten, self.passed = (
            torch.zeros_like(f.touched, dtype=torch.bool) for _ in range(4))
        self.duel = torch.zeros_like(f.touched, dtype=torch.int32)
        self.line = torch.zeros_like(f.touched)
        self.launcher, self.giver, self.receiver = (
            torch.zeros_like(self.carrier) for _ in range(3))
        self.approached = torch.zeros_like(self.carrier)
        self.reception = torch.zeros_like(f.touched)
        self.origin, self.velocity = (torch.zeros_like(f.ball[:, :2]) for _ in range(2))
        self.flight, self.left = (torch.zeros_like(self.duel[:, :1]) for _ in range(2))
        self.confirmed = torch.zeros_like(self.press[:, :1])
        self.redirect = torch.zeros_like(self.left)
        self.arrival_y, self.arrival_vy = (torch.zeros_like(self.line[:, :1]) for _ in range(2))

    def reset(self):
        for state in (self.carrier, self.press, self.beaten, self.passed, self.duel,
                      self.line, self.launcher, self.giver, self.receiver, self.origin,
                      self.velocity, self.flight, self.left, self.confirmed,
                      self.approached, self.reception, self.redirect, self.arrival_y, self.arrival_vy):
            state.zero_()

    def _team(self, mask, opposite=False):
        sides = mask.view(-1, 2, self.size).any(-1)
        return (sides.flip(-1) if opposite else sides).repeat_interleave(self.size, -1)

    def _beat(self, f, active, carry, held, delta, gap, approach, relative):
        # A challenger must be driving toward the ball and on course to
        # reach its control radius within the one-second duel. Crossing
        # the same goal line in a parallel lane is not pressure.
        closing = (relative*delta).sum(-1)
        closest = (closing/relative.square().sum(-1).clamp_min(1.)).clamp(0., 1.)
        miss = delta-relative*closest[..., None]
        pressure = (active & self._team(carry, True) & (gap < 1350.)
                    & (delta[..., 1] > 120.) & (approach > 250.)
                    & (closing > 250.*gap) & (miss.square().sum(-1) <= 290.**2))
        same = self._team(carry & self.carrier, True)
        start = pressure & ~(self.press & same)
        self.press.copy_(pressure)
        self.carrier.copy_(carry)
        self.duel.sub_(1).clamp_min_(0).mul_(same & active).masked_fill_(start, HZ)
        self.line.copy_(torch.where(start, f.ball[:, 1:2], self.line))
        y = f.cars[..., 1]
        runner = (y*carry).sum(-1, keepdim=True)
        ball = f.ball[:, 1:2]
        clear = ((self.duel > 0) & ((self.line-ball)*self.direction >= 400.)
                 & ((y-ball)*self.direction >= 320.) & ((y-runner)*self.direction >= 150.))
        beat = held & ~self.beaten & self._team(clear, True)
        self.beaten.logical_or_(self._team(beat))
        return .10*beat

    def step(self, x, f, active, restart, goals, control, quality, unsafe, *, on_target, geometry=None):
        touch = f.touched.bool()
        hits = touch.sum(-1, keepdim=True)
        scored = goals.repeat_interleave(self.size, -1)
        live = ~restart[:, None] & ~x[:, :1, 13].bool()
        present = ~f.cars[..., 18].bool()
        safe = present & ~unsafe & (active | scored) & ~x[:, :1, 13].bool()
        solo = safe & touch & (hits == 1)
        carry = safe & live & (control > 0) & ((hits == 0) | solo)
        held = carry & (control >= 3)
        # Ball drops, repeat taps and team relays cannot refill either
        # budget. Only established rival possession or a restart can.
        keep = live & ~self._team(held, True)
        self.beaten.logical_and_(keep)
        if geometry is None:
            delta = x[..., 15:18]*self.scale
            gap = delta.norm(dim=-1)
            velocity = x[..., 3:6]*2300.
            approach = (velocity*delta).sum(-1)/gap.clamp_min(1.)
        else:
            delta, gap, velocity, approach = geometry
        relative = velocity-x[..., 18:21]*6000.
        beat = self._beat(f, active & present, carry, held, delta, gap, approach, relative)
        if self.size == 1:
            return beat, torch.zeros_like(beat), torch.zeros_like(beat)

        # Measure the flight up to the incoming ball, before the receiver's
        # impact can supply any missing distance or change the direction.
        point = x[:, 0, :2]*(self.scale[:2]*.5) + delta[:, 0, :2]
        offset = point-self.origin
        along = (offset*self.velocity).sum(-1, keepdim=True)
        directed = along >= (offset.norm(dim=-1, keepdim=True)*.8).clamp_min(500.) * (
            self.velocity.norm(dim=-1, keepdim=True).clamp_min(400.))
        arrival = directed & (self.flight > 0) & (self.flight <= self.WINDOW-2)
        sender = self.launcher & safe
        receive = solo & ~sender & self._team(sender) & arrival
        # A productive reception either advances into uncontested control
        # or directs a real shot. A ball glancing off a parked car does
        # neither. On the scoring frame normal contact quality is paused.
        impulse = (f.ball[:, 3:6]-6000.*x[:, 0, 18:21]).norm(dim=-1, keepdim=True)
        struck = solo & (impulse >= 180.) & (approach > 100.)
        # The opposing forecast is in the pre-action observations. A car
        # brushing an already scoring ball must materially accelerate it.
        gain = f.ball[:, 4:5]*self.direction-6000.*x[..., 19]
        existing = self._team(x[..., 27].bool(), True)
        finish = scored & (gain > 90.)
        attempt = live & (quality > 0.) & on_target.repeat_interleave(self.size, -1)
        shot = struck & (~existing | (gain > SHOT_ACCELERATION)) & (finish | attempt)
        advance = offset[:, 1:2]*self.direction >= 300.
        # A clean first-time redirect can be useful without a catch or a
        # direct shot. Require actual forward travel beyond the original
        # flight, as in human replay supervision. Never use a later touch
        # to supply the missing distance or relabel an existing scoring ball.
        redirect = (receive & struck & advance & ~existing & ~shot & (gain > 180.)
                    & (quality > 0.) & live)
        receive &= shot | (carry & advance) | redirect
        new = receive.any(-1, keepdim=True)

        # The latest receiver may settle and strike, or supply a new pass.
        # A different toucher (including an opponent) breaks the old link.
        # Copy the launch deadline, so follow-through never buys more time.
        self.left.copy_(torch.where(new, self.flight, self.left))
        self.receiver.copy_(torch.where(new, receive, self.receiver))
        # Test the car's own movement at arrival. A stationary deflection
        # cannot become an active reception by accelerating several ticks later.
        self.approached.copy_(torch.where(new, receive & (approach > 100.), self.approached))
        self.giver.copy_(torch.where(new, sender, self.giver))
        self.confirmed.masked_fill_(new, False)
        intact = self.receiver & safe & ((hits == 0) | solo)
        moving = (f.cars[..., 4]*self.direction >= 100.) & (f.ball[:, 4:5]*self.direction >= 100.)
        starting = redirect.any(-1, keepdim=True)
        self.arrival_y.copy_(torch.where(starting, f.ball[:, 1:2], self.arrival_y))
        self.arrival_vy.copy_(torch.where(starting, 6000.*x[:, :1, 19], self.arrival_vy))
        continuing = (self.redirect > 0) & (hits == 0) & live
        self.redirect.add_(1).mul_(continuing).masked_fill_(starting, 1)
        travel = (f.ball[:, 1:2]-self.arrival_y)*self.direction
        verified = ((self.redirect == 7) & (travel >= 240.) &
                    (travel-self.arrival_vy*self.direction*(6./HZ) > 52.) &
                    (f.ball[:, 4:5]*self.direction > 100.))
        self.confirmed.logical_or_((intact & ((held & moving) | shot | verified)).any(-1, keepdim=True))
        pending = (self.redirect > 0) & (self.redirect < 7)
        valid = ((self.left > 0) & (intact & (carry | self.confirmed | scored | pending)).any(-1, keepdim=True)
                 & (self.giver & safe).any(-1, keepdim=True))
        self.redirect.mul_(valid & pending)
        complete = self.giver & valid & self.confirmed
        # Preserve the original paid passer through relays. The team's
        # delivery budget is shared, but only that passer used part of
        # their assist budget. Settle the goal before clearing a restart.
        payment = complete & live & ~self._team(self.passed)
        self.reception.copy_(RECEPTION*(self.approached & intact & self._team(payment)))
        assist = (complete & scored)*(.40-DELIVERY*self.passed)
        self.passed.logical_or_(payment).logical_and_(keep)
        self.left.sub_(1).clamp_min_(0).mul_(valid & live)

        # Only a unique, useful release can start the next link. Keep the
        # flight separate from a completed pass so one-touch relays work.
        release = struck & (quality > 0.) & live & (f.ball[:, 3:5].norm(dim=-1, keepdim=True) >= 400.)
        launch = release.any(-1, keepdim=True)
        self.launcher.copy_(torch.where(hits > 0, release, sender) & live)
        self.origin.copy_(torch.where(launch, f.ball[:, :2], self.origin))
        self.velocity.copy_(torch.where(launch, f.ball[:, 3:5], self.velocity))
        self.flight.sub_(1).clamp_min_(0).masked_fill_(launch, self.WINDOW)
        return beat, DELIVERY*payment, assist
