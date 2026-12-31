"""Mixed rosters for team practice. Only the focal seat can supply PPO draws."""
from pathlib import Path
from types import SimpleNamespace

import torch

from gpu_nexto import Views
from gpu_rival import Rival
from league_design_sim import distribution
from league_large import Policy
from match_freedom import _parameters
from neural_sparring import available


STYLES = ("aggressive", "passive", "erratic")


def _large(packet):
    design = packet.get("design") if isinstance(packet, dict) else None
    return (isinstance(design, dict) and design.get("name") == "large"
            and design.get("version") in (1, 2, 3) and isinstance(design.get("weights"), dict)
            and type(packet.get("update")) is int)


def _frozen(design, device):
    # Older exports predate either the long history or the forecasting feedback.
    # Preserve their original inputs and keep initialization out of the learner RNG.
    with torch.random.fork_rng(devices=[]):
        model = Policy(memory=design["version"] == 3).requires_grad_(False).eval()
    weights = {k: torch.as_tensor(v) for k, v in design["weights"].items()}
    if design["version"] == 1:
        for k in ("plan.weight", "plan.bias", "feedback.weight"):
            weights[k] = torch.zeros_like(model.state_dict()[k])
    if any(v.dtype != torch.float32 or not v.isfinite().all() for v in weights.values()):
        raise ValueError("Invalid team partner weights")
    model.load_state_dict(weights, strict=True)
    return model.to(device)


def _deterministic(model, bias, x, history):
    # The large policy already conditions its axes on the thresholded buttons,
    # just as in league_shadow_check. There are no kickoff starts in this drill.
    raw = model(x, history)[0]
    axes, _, logits = _parameters(raw, torch.tanh)
    return torch.cat((axes.clamp(-1., 1.), logits+bias >= 0.), -1)


def _script(x, style, tick, seed):
    """Drive in each seat's own team frame using only its live observations."""
    px, py = 4100.*x[:, 0], 5200.*x[:, 1]
    bx, by = px+8200.*x[:, 15], py+10400.*x[:, 16]
    # The field observation includes the driver's reachable intercept and role.
    # On a long race, close on the moving ball until the forecast is reachable.
    near = x[:, 21] < .55
    tx = torch.where(near, 4100.*x[:, 22], bx+2100.*x[:, 18])
    ty = torch.where(near, 5200.*x[:, 23], by+2100.*x[:, 19])
    danger = x[:, 27] > .5
    lead = x[:, 26] == 0.
    if style == "balanced":
        press = lead
    elif style == "passive":
        press = danger | (lead & ((by < -2700.) | (x[:, 21] < .15)))
    elif style == "aggressive":
        press = torch.ones_like(lead)
    elif style == "erratic":
        # Consistent between mirrored starts and reruns. Alternate a cut and
        # a withdrawal, even if the learner was preparing for the opposite.
        press = torch.full_like(lead, (seed+tick) % 37 < 19)
    else:
        raise ValueError("Unknown team play style")
    # The second player tracks a passing lane. The deepest car shadows the
    # ball on the line to its net, falling back earlier for the passive style.
    deep = (x[:, 26] == 1.) | danger | (style == "passive")
    wing = torch.where(bx > 0., -1200., 1200.)
    home_x = torch.where(deep, .38*bx, .45*bx+wing)
    home_y = by-torch.where(deep, 3100., 1550.)
    dx = torch.where(press, tx, home_x).clamp(-3900., 3900.)-px
    dy = torch.where(press, ty, home_y).clamp(-4950., 4950.)-py
    fx, fy = x[:, 6], x[:, 7]
    forward, side = fx*dx+fy*dy, fx*dy-fy*dx
    angle = torch.atan2(side, forward)
    steer = (3.5*angle).clamp(-1., 1.)
    speed = 2300.*(fx*x[:, 3]+fy*x[:, 4])
    length = torch.hypot(dx, dy)
    throttle = torch.where(press, 1., ((length-90.-.38*speed)/300.).clamp(-1., 1.))
    boost = ((x[:, 10] > 0.) & (speed < 2210.) & (angle.abs() < .22)
             & (length > 390.) & (press | (length > 2400.)))
    jump = (press & (x[:, 11] > .5) & (x[:, 21] < .09) & (x[:, 24] > .085)
            & (angle.abs() < .55) & (length < 630.))
    slide = (angle.abs() > 1.3) & (speed > 700.) & (x[:, 11] > .5)
    zero = torch.zeros_like(px)
    return torch.stack((throttle, steer, zero, steer, zero, jump, boost, slide), -1)


class Partners:
    """Keep one immutable champion and one verified Nexto per trainer."""
    def __init__(self, home, device):
        self.device = torch.device(device)
        self.folder = (Path(home)/"sparring"/"nexto").resolve()
        self.nexto = self.teacher = self.update = None
        self.verified = available(self.folder)

    def available(self, champion_packet):
        sources = list(STYLES)
        if _large(champion_packet):
            sources.append("champion")
        if self.verified:
            sources.append("nexto")
        return sources

    def lineup(self, source, champion_packet, mode, actors, student, *, evaluation, seed):
        n, c = len(actors), 2*mode
        if mode not in (2, 3) or not n or any(not 0 <= a < c for a in actors):
            raise ValueError("Expected a focal seat in each doubles or standard field")
        if source not in self.available(champion_packet):
            raise ValueError("Unavailable team practice partner")
        # Simulator seats are contiguous by team. Wrap *within* a team.
        focal = torch.tensor([i*c+a for i, a in enumerate(actors)], device=self.device)
        seats = torch.tensor([i*c+a//mode*mode+(a+1)%mode for i, a in enumerate(actors)],
                             dtype=torch.long)
        mate = seats.to(self.device)
        fixed = torch.ones(n*c, dtype=torch.bool, device=self.device)
        fixed[focal] = False
        if source == "champion":
            if self.update != champion_packet["update"]:
                self.teacher = _frozen(champion_packet["design"], self.device)
                self.update = champion_packet["update"]
            teacher = self.teacher
        elif source == "nexto":
            if self.nexto is None:
                self.nexto = Rival(self.folder, self.device)
            layout = SimpleNamespace(device=self.device, n=n, c=c)
            views = Views(layout, seats, folder=self.folder)
        last = None

        @torch.no_grad()
        def drive(x, history, fields, previous, tick, midpoint):
            nonlocal last
            if len(x) != n*c or len(history) != n*c:
                raise ValueError("Unexpected team practice roster")
            if evaluation:
                actions = _script(x, "balanced", tick, seed)
                actions[focal] = _deterministic(student.model, student.bias, x[focal], history[focal])
                prob, value = x.new_zeros(n*c), x.new_zeros(n*c)
            else:
                actions, prob, value = distribution(student.model, student.bias, x, history,
                                                    competitive=fixed)
                prob.masked_fill_(fixed, 0.)
                value.masked_fill_(fixed, 0.)

            if source == "nexto":
                # Nexto makes one decision per eight physics ticks. Reuse its
                # actual selection through the midpoint and on the next query.
                if not midpoint:
                    if tick == 0:
                        last = previous.flatten(0, 1)[mate]
                    if last is None:
                        raise ValueError("Expected the start of a Nexto sequence")
                    demo = fields.cars[:n].flatten(0, 1)[mate, 18].bool()
                    inputs = views(fields.cars[:n], fields.ball[:n], fields.pads[:n],
                                   last.masked_fill(demo[:, None], 0.))
                    last = self.nexto.pick(inputs).masked_fill(demo[:, None], 0.)
                if last is None:
                    raise ValueError("Nexto midpoint before main action")
                partner = last
            elif source == "champion":
                partner = _deterministic(teacher, teacher.prior, x[mate], history[mate])
            else:
                partner = _script(x[mate], source, tick, seed)
            actions.index_copy_(0, mate, partner)
            return actions, prob, value
        return drive
