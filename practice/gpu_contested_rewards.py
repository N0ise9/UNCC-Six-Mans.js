"""Bounded transfer practice signals for six-second CUDA trials.

The independent RocketSim judge owns qualifications. Confirm consequences
before sending credit back to the action that caused them.
"""
import torch

from gpu_observations import PADS, _constants, _flight, _intercepts, spawn_role
from match_openings import CONTEST, SETTLE, WAIT
from match_rollout import CONTROL_HZ, MOTOR_HZ


def _lane(ball, direction, *, min_speed=450., horizon=2.5):
    """Direct flight to goal with one approximate floor bounce."""
    x, y, z, vx, vy, vz = ball[:, None, :6].unbind(-1)
    t = (5120.-direction*y)/(direction*vy).clamp_min(1.)
    bounce = (vz + (vz.square()+1300.*(z-93.).relu()).sqrt())/650.
    airborne = z + t*(vz-325.*t)
    second = (t-bounce).relu()
    height = torch.where(t < bounce, airborne, 93.+second*(.6*(650.*bounce-vz)-325.*second))
    peak = torch.minimum(vz.relu()/650., t.relu())
    lane = ((direction*vy >= min_speed) & (t > 0.) & (t < horizon)
            & ((x+vx*t).abs() <= 810.) & (height < 565.)
            & (z + peak*(vz-325.*peak) <= 1950.))
    inside = (direction*y >= 5120.) & (x.abs() <= 810.) & (z < 565.) & (direction*vy > 0.)
    return lane | inside


def _arrival(f, observed):
    """Reuse this tick's GPU forecast, including turning, speed and airtime."""
    if observed is not None:
        # gpu_observations.observe encodes each car's ETA divided by 3.
        return observed[..., 21]*3.
    # Standalone replays of the reward logic have no policy observation.
    t = _constants(f.cars.device, f.c)[5]
    path, valid, _ = _flight(f.ball, t)
    facing = torch.nn.functional.normalize(f.cars[..., 9:11], dim=-1)
    return _intercepts(f.cars, path, valid, t, facing)[0].clamp_max(3.)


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
        self.initial = torch.empty_like(fields.scores)
        self.contact = torch.empty_like(fields.scores, dtype=torch.long)
        self.anchor = torch.empty_like(self.contact)
        self.reception = torch.empty_like(self.contact)
        self.bonus = torch.empty_like(fields.touched)
        self.taker = torch.empty_like(fields.touched.view(fields.n, 2, -1), dtype=torch.bool)
        self.pushed = torch.empty_like(self.taker[..., 0])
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
        self.contact.fill_(10000)
        self.taker.copy_((spawn_role(f.cars) == 0).view(f.n, 2, -1))
        for t in (self.age, self.pad, self.pressure):
            t.fill_(-1)
        for t in (self.best, self.origin, self.velocity, self.hold, self.jumped,
                  self.done, self.receivers, self.tick, self.bonus, self.anchor, self.initial,
                  self.reception, self.pushed):
            t.zero_()

    def credit(self, rewards, learners):
        """One capped bonus per seat, emitted at its causal action before GAE."""
        slots = self.anchor.repeat_interleave(self.size, -1)
        if self.area == "passing":
            slots.view(self.f.n, 2, -1)[:, :, 1:].copy_(self.reception[..., None])
        slots = slots.flatten().index_select(0, learners)
        values = self.bonus.flatten().index_select(0, learners)
        rewards.scatter_add_(0, slots[None], values[None])

    def _opening(self, hits, cars, edge, scored, conceded):
        # Preserve the physics tick of each team's first hit. Older native
        # builds only report a touch flag for the entire motor interval.
        offset = getattr(self.f, "touch_tick", None)
        subtick = 1 if offset is None else offset.view_as(hits).long()
        now = (self.tick.long()-1)*(CONTROL_HZ//MOTOR_HZ)
        when = torch.where(hits, now[..., None]+subtick, 10000).amin(-1)
        self.contact.copy_(torch.minimum(self.contact, when))
        start = (self.age < 0) & ~self.done & hits.any((1, 2))[:, None]
        _age(self.age, start)
        gap = (cars[..., :2].norm(dim=-1)*self.taker).sum(-1)
        self.initial.copy_(torch.where(start, gap, self.initial))
        stalled = (self.age < 0) & (self.tick == WAIT)
        self.anchor.copy_(torch.where(start | stalled, self.tick-1, self.anchor))
        settled = (self.age == SETTLE) | ((self.age >= 0) & (self.age < SETTLE) & (scored | conceded))
        value = torch.where(scored | conceded, scored.float()-conceded.float(), edge)
        missed = self.contact.flip(-1)+CONTEST < self.contact
        # Opening.step gives a smaller share to support and only charges
        # the original taker for leaving a losing restart uncontested.
        cost = .05 + .15*(self.initial/2000.).clamp_max(1.) + .05*(self.initial/5000.).clamp_max(1.)
        penalty = .25*stalled + cost*(settled & missed & (value <= 0.))
        reward = torch.where(self.taker, (.45*value*settled - penalty)[..., None],
                             (.12*value*settled)[..., None])
        delta = reward - self.bonus.view_as(reward).relu()*conceded[..., None]
        delta = delta.masked_fill(self.done[..., None], 0.).flatten(1)
        self.bonus.add_(delta)
        self.done.logical_or_(stalled | scored | conceded)
        return delta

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
        return .45*((self.hold >= 3) & (advance >= .25) | support)

    @torch.no_grad()
    def step(self, f, controls, observed=None):
        ball, d, area = f.ball, self.d, self.area
        cars = f.cars.view(f.n, 2, self.size, -1)
        lead = cars[:, :, 0]
        live = ~cars[..., 18].bool()
        hits = f.touched.view(f.n, 2, -1).bool()
        scored = f.scores > self.base
        conceded = scored.flip(-1)
        shot = _lane(ball, d)
        danger = shot.flip(-1)
        delta = ball[:, None, None, :3]-cars[..., :3]
        gap = delta.norm(dim=-1).masked_fill(~live, 20000.)
        relative = (ball[:, None, None, 3:6]-cars[..., 3:6]).norm(dim=-1)
        control = (gap <= 290.) & (relative <= 750.)
        possession = control.any(-1).float()
        best = _arrival(f, observed).view(f.n, 2, -1).amin(-1)
        race = ((best.flip(-1)-best)/.65).clamp(-1., 1.)
        depth = (ball[:, 1:2]*d/2200.).clamp(-1., 1.)
        held = possession-possession.flip(-1)
        edge = torch.where(held != 0., .65*held+.25*depth, .45*depth+.4*race)
        edge = torch.where(shot, .85, torch.where(danger, -.85, edge))
        self.tick.add_(1)
        if area == "kickoff":
            return self._opening(hits, cars, edge, scored, conceded)

        hits = hits & live
        ours = hits.any(-1)
        rival = ours.flip(-1)
        teammate = hits[..., 1:].any(-1)
        single = hits[..., 0] & ~teammate & ~rival
        change = (ball[:, 3:6]-self.prev[:, 3:6]).norm(dim=-1)[:, None]
        impact = single & (change >= 180.)
        closing = (delta*cars[..., 3:6]).sum(-1) > 200.*gap
        nearby = (gap < 400.) | ((gap < 1400.) & closing)
        pressing = nearby.any(-1).flip(-1) | rival
        if area == "dribble":
            lost = ~self.first & rival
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
            return self._finish(target, scored, conceded | lost, danger)

        start = impact
        if area == "defense":
            start = impact & self.first & self.threat & _lane(self.prev, -d) & ~danger
        elif area == "aerial":
            self.jumped.logical_or_(self.old_cars[..., 16].bool() & (controls[:, ::self.size, 5] > .5))
            start = (impact & self.jumped & self.first & (self.tick <= 1+3*MOTOR_HZ)
                     & ~self.old_cars[..., 16].bool() & ~lead[..., 16].bool()
                     & (lead[..., 2] >= 225.) & (self.prev[:, 2:3] >= 350.))
        elif area == "challenge":
            _age(self.pressure, pressing)
            before = self.prev[:, None, :3]-self.old_cars[..., :3]
            distance = before.norm(dim=-1)
            toward = (before*self.old_cars[..., 3:6]).sum(-1)
            close = (distance < 400.) | ((distance < 1400.) & (toward > 200.*distance))
            start = (hits[..., 0] & close & ~teammate & (self.tick <= 1+3*MOTOR_HZ)
                     & (self.pressure >= 0) & (self.pressure <= 4))
            raised = d*(ball[:, 4:5]-self.prev[:, 4:5]) >= 180.
            self.pushed.copy_(torch.where(start, impact & raised & (toward > 250.*distance),
                                          self.pushed))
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
            target = .5*((self.age >= 4) & (self.age <= 42)
                         & ((flight.norm(dim=-1) >= 200.) | control[..., 0]))
        elif area == "passing":
            target = self._pass(teammate, hits, control, shot, scored, edge, flight)
        else:
            target = .16*(shot & (gain >= 300.) & (self.age >= 1))
            if area != "shooting":
                advance = (self.age == 9) & (edge >= .25) & (gain >= 500.)
                secure = ((self.age >= 6) & (self.age <= 42)
                          & control[..., 0] & (gain >= 250.) & (held > 0.))
                target = torch.maximum(target, .4*(advance | secure))
                if area == "challenge":
                    # The match judge also recognizes a pressure win after
                    # five uninterrupted intervals, before a slower catch.
                    escaped = (self.pushed & (self.age == 5) & (gain > 250.) & (d*ball[:, 4:5] > 500.)
                               & (d*self.velocity[..., 1] > 0.) & live[..., 0])
                    target = torch.maximum(target, .12*escaped)
            target = torch.maximum(target, .6*((self.age >= 0) & scored))
        return self._finish(target, scored, conceded, danger)

    def _finish(self, target, scored, conceded, danger):
        # One capped budget for the whole episode. A later concession
        # cancels any earlier positive shaping. A new goal ends the trial.
        high = torch.maximum(self.best, target.masked_fill(danger & ~scored, 0.))
        delta = high.masked_fill(conceded, 0.) - self.best
        delta = delta.masked_fill(self.done, 0.)
        age = (self.hold-1 if self.area == "dribble" else self.pad if self.area == "boost"
               else self.age)
        self.anchor.copy_(torch.where(delta > 0., self.tick-1-age, self.anchor))
        self.best.add_(delta)
        self.done.logical_or_(scored | conceded)
        # Give the skill bonus to the car doing the drill. Teammates
        # still get game rewards. A real receiver shares a pass bonus at
        # reception, never at the passer's earlier release.
        paid = self.bonus.view(self.f.n, 2, -1)
        result = torch.zeros_like(paid)
        result[..., 0] = delta
        if self.area == "passing":
            self.reception.copy_(torch.where(delta > 0., self.tick-1-self.pressure, self.reception))
            selected = (self.receivers & (delta > 0.)[..., None])
            result[..., 1:] = torch.where(selected[..., 1:], delta[..., None],
                                          -paid[..., 1:]*(delta < 0.)[..., None])
        paid.add_(result)
        return result.flatten(1)
