"""Bounded transfer practice signals for six-second CUDA trials.

The independent RocketSim judge owns qualifications. These estimates have
15 Hz touch resolution and use short flight and possession approximations.
"""
import torch

from gpu_observations import PADS


def _lane(ball, direction):
    """Direct flight to goal with one approximate floor bounce."""
    x, y, z, vx, vy, vz = ball[:, None, :6].unbind(-1)
    t = (5120.-direction*y)/(direction*vy).clamp_min(1.)
    bounce = (vz + (vz.square()+1300.*(z-93.).relu()).sqrt())/650.
    airborne = z + t*(vz-325.*t)
    second = (t-bounce).relu()
    height = torch.where(t < bounce, airborne, 93.+second*(.6*(650.*bounce-vz)-325.*second))
    return ((direction*vy > 450.) & (t > 0.) & (t < 2.5)
            & ((x+vx*t).abs() < 810.) & (height < 565.))


def _age(age, start):
    """Negative before the first event, then elapsed motor intervals."""
    age.add_((age >= 0).int()).masked_fill_(start, 0)


class Feedback:
    """One state machine per team. Use the first seat for the targeted approach."""
    def __init__(self, fields, area):
        if area not in ("kickoff", "defense", "challenge", "boost", "dribble",
                        "shooting", "aerial", "passing"):
            raise ValueError("Unknown contested practice area")
        self.f, self.area, self.size = fields, area, fields.c//2
        if self.size < 2 and area == "passing":
            raise ValueError("Passing needs a teammate")
        self.d = fields.ball.new_tensor([1., -1.])
        self.pads = fields.ball.new_tensor(PADS)
        self.prev = torch.empty_like(fields.ball)
        self.old_cars = torch.empty_like(fields.cars[:, ::self.size])
        self.old_pads = torch.empty_like(fields.pads)
        self.base = torch.empty_like(fields.scores)
        self.best = torch.empty_like(fields.scores)
        self.origin = fields.ball.new_empty(fields.n, 2, 3)
        self.velocity = torch.empty_like(self.origin)
        self.age, self.tick, self.pad, self.pressure, self.hold = [
            torch.empty_like(fields.scores, dtype=torch.int32) for _ in range(5)]
        self.first, self.jumped, self.threat, self.done = [
            torch.empty_like(fields.scores, dtype=torch.bool) for _ in range(4)]
        self.receivers = torch.empty_like(fields.touched, dtype=torch.bool).view(fields.n, 2, -1)
        self.reset()

    @torch.no_grad()
    def reset(self):
        f = self.f
        self.prev.copy_(f.ball)
        self.old_cars.copy_(f.cars[:, ::self.size])
        self.old_pads.copy_(f.pads)
        self.base.copy_(f.scores)
        self.threat.copy_(_lane(f.ball, -self.d))
        self.first.fill_(True)
        for t in (self.age, self.pad, self.pressure):
            t.fill_(-1)
        for t in (self.best, self.origin, self.velocity, self.hold, self.jumped,
                  self.done, self.receivers, self.tick):
            t.zero_()

    def _pickup(self, f, lead):
        # A genuine collection both starts a nearby pad's cooldown and
        # raises this car's fuel, even after simultaneous boost expenditure.
        near = (self.pads - lead[:, :, None, :2]).norm(dim=-1) < 405.
        taken = (self.old_pads <= 0.) & (f.pads > 0.)
        old = self.old_cars
        picked = ((near & taken[:, None]).any(-1) & (old[..., 15] < 30.)
                  & (lead[..., 15] > old[..., 15]+5.) & ~old[..., 18].bool()
                  & ~lead[..., 18].bool() & (lead[..., 2] < 250.))
        _age(self.pad, picked & (self.pad < 0))
        self.old_pads.copy_(f.pads)
        return (self.pad > 0) & (self.pad <= 45)

    def _pass(self, teammate, hits, control, shot, scored, advance, flight):
        # A second car must actually receive the directed release. A loose
        # deflection can qualify only if it creates an observed shot.
        offset = flight[..., :2]
        path = self.velocity[..., :2]
        along = (offset*path).sum(-1)
        directed = along >= (offset.norm(dim=-1)*.8).clamp_min(500.) * path.norm(dim=-1).clamp_min(400.)
        received = teammate & directed & (self.age >= 3) & (self.age <= 42)
        self.receivers.copy_(torch.where(teammate[..., None], hits & received[..., None],
                                        self.receivers))
        self.receivers.logical_and_((self.age >= 1)[..., None])
        held = (self.receivers & control).any(-1)
        self.hold.add_(1).mul_(held)
        # A reception into a shot needs either an actual goal or a shot
        # still on target three ticks later.
        _age(self.pressure, received)
        support = self.receivers.any(-1) & (scored | ((self.pressure >= 3) & shot))
        return .45*((self.hold >= 3) & (advance > .2) | support)

    @torch.no_grad()
    def step(self, f, controls):
        ball, d, area = f.ball, self.d, self.area
        cars = f.cars.view(f.n, 2, self.size, -1)
        lead = cars[:, :, 0]
        live = ~cars[..., 18].bool()
        hits = f.touched.view(f.n, 2, -1).bool() & live
        ours = hits.any(-1)
        rival = ours.flip(-1)
        teammate = hits[..., 1:].any(-1)
        single = hits[..., 0] & ~teammate & ~rival
        change = (ball[:, 3:6]-self.prev[:, 3:6]).norm(dim=-1)[:, None]
        impact = single & (change >= 180.)
        scored = f.scores > self.base
        conceded = scored.flip(-1)
        shot = _lane(ball, d)
        danger = shot.flip(-1)
        delta = ball[:, None, None, :3]-cars[..., :3]
        gap = delta.norm(dim=-1).masked_fill(~live, 20000.)
        relative = (ball[:, None, None, 3:6]-cars[..., 3:6]).norm(dim=-1)
        control = (gap <= 290.) & (relative <= 750.)
        possession = control.any(-1).float()
        best = gap.amin(-1)
        race = ((best.flip(-1)-best)/1300.).clamp(-1., 1.)
        depth = (ball[:, 1:2]*d/2200.).clamp(-1., 1.)
        held = possession-possession.flip(-1)
        edge = torch.where(held != 0., .65*held+.25*depth, .45*depth+.4*race)
        edge = torch.where(shot, .85, torch.where(danger, -.85, edge))
        self.tick.add_(1)
        if area == "kickoff":
            _age(self.age, (self.age < 0) & (ours | rival))
            self.first.logical_and_(~ours)
            # Arriving first pays nothing. Judge the exit from the 50/50
            # 1.2 seconds later, or on an earlier actual goal.
            settled = (self.age == 18) | ((self.age >= 0) & (self.age < 18) & (scored | conceded))
            value = torch.where(scored | conceded, scored.float()-conceded.float(), edge)
            value = value.masked_fill(self.first & (held <= 0.) & (value > 0.), 0.)
            return self._finish(.45*value*settled, scored, conceded, danger)

        closing = (delta*cars[..., 3:6]).sum(-1) > 200.*gap
        nearby = (gap < 400.) | ((gap < 1400.) & closing)
        pressing = nearby.any(-1).flip(-1) | rival
        if area == "dribble":
            self.first.logical_and_(~hits[..., 0]).logical_or_(rival | teammate)
            carry = ~self.first & control[..., 0] & ~rival & ~teammate
            start = carry & (self.hold == 0)
            self.origin.copy_(torch.where(start[..., None], ball[:, None, :3], self.origin))
            self.hold.add_(1).mul_(carry)
            self.pressure.masked_fill_(~carry, -1)
            _age(self.pressure, carry & pressing & (self.pressure < 0))
            gain = (ball[:, 1:2]-self.origin[..., 1])*d
            useful = (self.hold >= 7) & (gain >= 250.) & (self.pressure >= 0)
            target = useful*(.16 + .29*((self.hold >= 13) & (self.pressure >= 6)))
            return self._finish(target, scored, conceded, danger)

        start = impact
        if area == "defense":
            start = impact & self.first & self.threat & _lane(self.prev, -d) & ~danger
        elif area == "aerial":
            self.jumped.logical_or_(self.old_cars[..., 16].bool() & (controls[:, ::self.size, 5] > .5))
            start = (impact & self.jumped & self.first & (self.tick <= 45)
                     & ~self.old_cars[..., 16].bool() & ~lead[..., 16].bool()
                     & (lead[..., 2] >= 225.) & (self.prev[:, 2:3] >= 350.))
        elif area == "challenge":
            _age(self.pressure, pressing)
            start = (hits[..., 0] & ~teammate & (self.tick <= 45)
                     & (self.pressure >= 0) & (self.pressure <= 4))
        elif area == "boost":
            start = impact & self._pickup(f, lead)
        elif area == "shooting":
            start = impact & ~_lane(self.prev, d) & ((ball[:, 4:5]*d > 0.) | scored)

        # A new contact invalidates attribution of a later goal. Passing
        # explicitly permits a different teammate to receive the release.
        broken = rival | hits[..., 0] | (teammate if area != "passing" else False)
        self.age.masked_fill_(broken, -1)
        _age(self.age, start)
        self.origin.copy_(torch.where(start[..., None], ball[:, None, :3], self.origin))
        self.velocity.copy_(torch.where(start[..., None], ball[:, None, 3:6], self.velocity))
        flight = ball[:, None, :3]-self.origin
        gain = flight[..., 1]*d
        self.first.logical_and_(~(ours | rival) if area == "aerial" else ~ours)
        self.prev.copy_(ball)
        self.old_cars.copy_(lead)
        if area == "defense":
            self.age.masked_fill_(danger, -1)
            target = .5*((self.age == 4) & ((flight.norm(dim=-1) >= 200.) | control[..., 0]))
        elif area == "passing":
            target = self._pass(teammate, hits, control, shot, scored, edge, flight)
        else:
            target = .16*(shot & (gain >= 300.) & (self.age >= 1))
            if area != "shooting":
                advance = (self.age == 9) & (edge >= .25) & (gain >= 500.)
                secure = (self.age == 6) & control[..., 0] & (gain >= 250.) & (held > 0.)
                target = torch.maximum(target, .4*(advance | secure))
            target = torch.maximum(target, .6*((self.age >= 0) & scored))
        return self._finish(target, scored, conceded, danger)

    def _finish(self, target, scored, conceded, danger):
        # One capped budget for the whole episode. A later concession
        # cancels any earlier positive shaping. A new goal ends the trial.
        if self.area == "kickoff":
            delta = target - self.best.relu()*conceded
        else:
            high = torch.maximum(self.best, target.masked_fill(danger & ~scored, 0.))
            delta = high.masked_fill(conceded, 0.) - self.best
        delta = delta.masked_fill(self.done, 0.)
        self.best.add_(delta)
        self.done.logical_or_(scored | conceded)
        return delta.repeat_interleave(self.size, -1)
