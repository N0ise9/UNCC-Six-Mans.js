"""Off-policy ground steering examples from missed opportunities in league play.

Only replay on a detached, empty test pitch. Imported public states have
fresh suspension and pad cooldowns. These tests verify the mechanics of an
alternative, never substitute for match outcomes, PPO returns or controls.
"""
import torch

from gpu_observations import _constants, _flight
from match_policy import BASE_WIDTH


TICKS = 60
LIMIT = 128
BRANCHES = 5  # recorded, same pedals straight, coast, pursuit, lead


def _starts(x):
    """Decode the driver's own team-relative pose, always attacking +Y."""
    c = x[:, BASE_WIDTH:]
    car = c[:, 19:38]
    pos = car[:, :3]*5200.
    forward, up = car[:, 6:9], car[:, 9:12]
    dummy = x.new_tensor([0., 5600., 17., 0., 0., 0., 0., 0., 0.,
                          0., -1., 0., 1., 0., 0., 0., 0., 1., 0.])
    # The bridge takes an explicit right axis, unlike the telemetry view.
    return torch.cat((pos+c[:, 9:12]*5200., c[:, 12:15]*6000., c[:, 15:18]*6.,
                      pos, car[:, 3:6]*2300., car[:, 12:15]*6., forward,
                      torch.linalg.cross(up, forward), up, car[:, 15:16]*100.,
                      dummy.expand(len(x), -1)), -1)


def _bearing(cars, ball, lead):
    dx, dy = (ball[..., :2]-cars[..., :2]).unbind(-1)
    ahead = lead*(torch.hypot(dx, dy)/1700.).clamp_max(.9)
    dx, dy = dx+ahead*ball[..., 3], dy+ahead*ball[..., 4]
    fx, fy = cars[..., 9], cars[..., 10]
    return (4.*torch.atan2(fx*dy-fy*dx, fx*dx+fy*dy)).clamp(-1., 1.)


def _opportunities(b, size):
    """Keep uncontested lead-car opportunities with time for a real turn."""
    x = b.x
    # Any contact ends the original free-ball trajectory. Do not credit a
    # recovery after a restart, move takeover, demolition or airborne input.
    team_hit = b.touched.unflatten(1, (-1, size)).any(-1).repeat_interleave(size, 1)
    cut = (team_hit | b.contested | b.terminal | ~b.learner | ~b.policy | ~b.mid_active
           | x[..., 13].bool() | x[..., BASE_WIDTH+36].bool()
           | b.executed[..., 5].bool() | b.mid_executed[..., 5].bool())
    remaining = len(x)-TICKS+1
    free = cut.unfold(0, TICKS, 1)
    until = torch.where(free.any(-1), free.byte().argmax(-1), TICKS)
    x = x[:remaining]
    dx, dy = x[..., 15]*8200., x[..., 16]*10400.
    gap = torch.hypot(dx, dy).clamp_min(1.)
    aim = (x[..., 6]*dx+x[..., 7]*dy)/gap
    forward = x[..., 3]*x[..., 6]+x[..., 4]*x[..., 7]
    eta = x[..., 21]*3.
    rival = eta+4.*x[..., 25]
    # Avoid solo labels for a team that should already be yielding. For
    # long recoveries the forecast clips at 3s, so also use real contact time.
    teammate = x[..., 32:58].unflatten(-1, (2, 13))
    nearby = (teammate[..., 0] > .5) & (teammate[..., 11] < .5)
    mate = torch.where(nearby, teammate[..., 12]*4., 4.).amin(-1)
    first = torch.minimum(mate, rival)
    deadline = torch.where(first >= 3., TICKS, (15.*first).long())
    until = torch.minimum(until, deadline)
    miss = ~team_hit.unfold(0, TICKS, 1).any(-1)
    ok = (miss & (until >= 12) & (x[..., 26] == 0.) & (x[..., 27] < .5) & (x[..., 14] < .5)
          & (x[..., 11] > .5) & (x[..., BASE_WIDTH+30] > .985) & (x[..., 2]*2050. < 40.)
          & (forward >= -.03) & (x[..., 0].abs() < .89) & (x[..., 1].abs() < .91)
          & (gap > 340.) & (gap < 3800.) & (aim < .995)
          & ((x[..., 2]+x[..., 17])*2050. < 360.) & (first+.20 >= eta))
    # Spread samples over time, without consuming the training RNG.
    ticks = torch.arange(remaining, device=x.device)[:, None]
    seats = torch.arange(x.shape[1], device=x.device)
    variety = ((ticks*233+seats*733+ticks*seats*41) % 997)/997.
    priority = variety + .2*(1.-aim) + .4*until/TICKS
    priority = priority.masked_fill(~ok, -1.)
    # First take distinct situations before multiple consecutive frames of
    # a single missed turn. Allow spare capacity for the intermediate inputs.
    local = torch.nn.functional.max_pool1d(priority.T[None], 11, stride=1, padding=5)
    priority += 2.*(ok & (priority == local[0].T))
    return priority, until


class RoutePractice:
    """Reuse one fixed-size GPU simulation on the owning league stream."""
    def __init__(self, fields):
        self.fields = fields
        self.attempts = self.accepted = 0
        self.probe = self.graph = None

    def _allocate(self):
        p = self.probe = self.fields.probe(BRANCHES*LIMIT)
        self.step = torch.zeros(1, dtype=torch.long, device=p.device)
        self.commands = p.cars.new_empty(TICKS, 2, LIMIT, 8)
        self.first = self.step.new_empty(BRANCHES, LIMIT)
        self.impact = p.ball.new_empty(2, LIMIT, 9)
        self.lead = p.ball.new_tensor([[0.], [1.]])
        self.clean = torch.empty((2, LIMIT), dtype=torch.bool, device=p.device)

    def _advance(self):
        p = self.probe
        cars = p.cars[:, 0].view(BRANCHES, LIMIT, 19)[3:]
        balls = p.ball.view(BRANCHES, LIMIT, 9)[3:]
        steer = _bearing(cars, balls, self.lead)
        for half, action in enumerate(self.commands.index_select(0, self.step)[0].unbind(0)):
            command = action.new_zeros(BRANCHES, LIMIT, 2, 8)
            command[:, :, 0] = action
            command[1, :, 0, 1] = 0.
            command[2].zero_()
            command[3:, :, 0, 1] = steer
            p.half_step(command.view(-1, 2, 8), bool(half))
        touch = p.touched[:, 0].view(BRANCHES, LIMIT).bool()
        pending = self.first == TICKS
        fresh = (pending & touch)[3:]
        self.impact.copy_(torch.where(fresh[..., None], balls, self.impact))
        self.clean.logical_and_(~pending[3:] | ((cars[..., 2] < 65.) & (cars[..., 14] > .9)))
        self.first.copy_(torch.where(touch & pending, self.step, self.first))
        self.step.add_(1)

    def _run(self, starts, commands, until):
        if self.probe is None:
            self._allocate()
        p = self.probe
        self.commands.copy_(commands)
        p.load_device(starts.repeat(BRANCHES, 1), 71)
        self.first.fill_(TICKS)
        self.step.zero_()
        self.clean.fill_(True)
        self.impact.zero_()
        target = _bearing(p.cars[:, 0].view(BRANCHES, LIMIT, 19)[3:],
                          p.ball.view(BRANCHES, LIMIT, 9)[3:], self.lead)
        if self.graph is None and p.stream != torch.cuda.default_stream(p.device):
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=p.stream):
                self._advance()
        for _ in range(TICKS):
            if self.graph is not None:
                self.graph.replay()
            else:
                self._advance()
        clean = self.clean & (self.first[3:] < until)
        # A fresh pitch may have a boost pad the live one did not. Don't
        # teach a route whose requested boost required a refill to work.
        demand = commands[..., 6].sum(1).cumsum(0)*(33.34/30)
        clean &= demand.gather(0, self.first[3:].clamp_max(TICKS-1)) <= starts[:, 27]+.01
        # Require a real improvement over the recorded route, going straight
        # and coasting. Never pay an incidental touch on a goal-bound shot.
        clean &= (self.first[:3] >= until).all(0)
        clean &= (p.scores[:, 1].view(BRANCHES, LIMIT)[3:] == 0.)
        clean &= (p.scores[:, 0].view(BRANCHES, LIMIT)[:3] == 0.).all(0)
        struck = self.impact.flatten(0, 1)
        path, _, goal = _flight(struck, _constants(p.device, 2)[5])
        danger = (goal & (path[..., 1] < 0.)).any(-1).view(2, LIMIT)
        # A forward play, stopped ball or wide clearance can be useful.
        # Reject touches that launch the ball backwards through our half.
        px, _, _, vx, vy = self.impact[..., :5].unbind(-1)
        wide = (px.abs() > 1400.) & (vx*px > 0.) & (vy > -550.)
        clean &= ~danger & ((vy >= -120.) | wide)
        best, choice = self.first[3:].masked_fill(~clean, TICKS).min(0)
        return best < TICKS, target.gather(0, choice[None])[0]

    @torch.no_grad()
    def lessons(self, batch):
        self.attempts = self.accepted = 0
        x = batch.x
        empty = x.new_empty(0, x.shape[-1]), x.new_empty(0)
        if len(x) < TICKS:
            return empty
        priority, deadline = _opportunities(batch, self.fields.c//2)
        count = min(LIMIT, priority.numel())
        scores, indices = priority.flatten().topk(count)
        self.attempts = int((scores >= 0.).sum().item())
        if not self.attempts:
            return empty
        # Fill unused lanes with valid states to keep graph addresses stable.
        indices = indices[:self.attempts]
        indices = torch.cat((indices, indices[:1].expand(LIMIT-self.attempts)))
        tick, seat = indices // x.shape[1], indices % x.shape[1]
        inputs = x[tick, seat]
        times = tick + torch.arange(TICKS, device=x.device)[:, None]
        commands = torch.stack((batch.executed[times, seat], batch.mid_executed[times, seat]), 1)
        win, steer = self._run(_starts(inputs), commands, deadline[tick, seat])
        winners = win[:self.attempts].nonzero().flatten()
        self.accepted = len(winners)
        return inputs.index_select(0, winners), steer.index_select(0, winners)
