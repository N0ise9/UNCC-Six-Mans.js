"""Resolve challenges from contact and the next 0.6 s of league play."""

import torch


class Contests:
    """One live duel per field, retained across GPU rollout boundaries."""
    WINDOW = 9
    CONTACTS = 3
    WON = .04
    NEUTRAL = .01
    MISSED = .025

    def __init__(self, f):
        self.sign = f.ball.new_tensor([1., -1.])
        self.scale = f.ball.new_tensor([8200., 10400., 2050.])
        self.position = f.ball.new_tensor([4100., 5200., 2050.])
        self.world = f.ball.new_tensor([[1., 1., 1.], [-1., -1., 1.]])
        self.left = torch.zeros_like(f.ball[:, :1], dtype=torch.int32)
        self.recent = torch.zeros_like(self.left)
        self.origin = torch.zeros_like(f.ball[:, :1])
        self.velocity = torch.zeros_like(self.origin)
        self.previous = torch.zeros_like(f.scores, dtype=torch.bool)
        self.pressure = torch.zeros_like(self.previous)
        self.hits = torch.zeros_like(f.touched, dtype=torch.bool)
        self.committed = torch.zeros_like(self.hits)
        self.passed = torch.zeros_like(self.hits)
        self.axis = torch.zeros_like(f.cars[..., :3])
        self.line = torch.zeros_like(f.touched)

    def reset(self):
        for buf in (self.left, self.recent, self.origin, self.velocity, self.previous, self.pressure,
                    self.hits, self.committed, self.passed, self.axis, self.line):
            buf.zero_()

    def step(self, x, f, active, goals, held, danger, *, geometry=None):
        size = f.c//2

        def team(mask):
            return mask.view(f.n, 2, size).any(-1)

        def seats(mask):
            return mask.repeat_interleave(size, -1)

        scored = goals.any(-1, keepdim=True)
        touch = f.touched.bool()
        contact = touch.any(-1, keepdim=True)
        # The clock pauses the whole field on a restart. Count the physical
        # contacts on a goal before settling, just as on the first kickoff hit.
        opening = x[:, :1, 13].bool() & contact
        live = active | ((opening | scored) & ~f.cars[..., 18].bool())
        playing = live.any(-1, keepdim=True) & ~scored

        # Reaching the ball is different from shadowing an attacker. Require
        # both the car's own motion and relative closing speed toward contact.
        if geometry is None:
            delta = x[..., 15:18]*self.scale
            gap = delta.norm(dim=-1)
            velocity = x[..., 3:6]*2300.
            approach = (velocity*delta).sum(-1)/gap.clamp_min(1.)
        else:
            delta, gap, velocity, approach = geometry
        aim = delta/gap.clamp_min(1.)[..., None]
        relative = velocity-x[..., 18:21]*6000.
        closing = (relative*aim).sum(-1)
        straight = closing >= .82*relative.norm(dim=-1)
        press = live & (gap <= 600.) & (approach >= 600.) & (closing >= 350.) & straight
        near = live & ((gap <= 500.) | press | touch)
        opposed = team(near).all(-1, keepdim=True)
        forcing = team(press)
        carrying = held | self.previous
        contacts = team(touch & live)
        # A tackle can whiff against a dribbler without a new hit. A passive
        # bystander alone doesn't turn a free touch into a nine-decision duel.
        contested = opposed & ((contacts | forcing) & (contacts | carrying).flip(-1)).any(-1, keepdim=True)

        # A fast ball can reach the other team within three decisions even
        # when nobody was near the first hitter. While idle, remember only
        # the latest clean touch. A fresh challenge can still start at once.
        idle = self.left == 0
        solo = (touch.sum(-1, keepdim=True) == 1) & contacts.any(-1, keepdim=True)
        returned = solo & (team(self.hits) & contacts.flip(-1)).any(-1, keepdim=True)
        linked = idle & (self.recent > 0) & (returned | (contested & ~contact))
        start = idle & (linked | contested)
        remember = idle & playing & solo & ~start
        first = (start & ~linked) | remember
        self.previous.copy_(held & playing)
        self.left.masked_fill_(start, self.WINDOW)
        self.left.sub_(linked * (self.CONTACTS-self.recent))
        pending = self.left > 0
        self.origin.copy_(torch.where(first, f.ball[:, 1:2], self.origin))
        self.velocity.copy_(torch.where(first, x[:, :1, 19]*6000., self.velocity))
        self.pressure.copy_(torch.where(start, forcing | carrying, self.pressure))
        self.committed.copy_(torch.where(start, press, self.committed))
        self.passed.masked_fill_(start, False)
        self.hits.masked_fill_(first, False)

        # Keep the original aim and ball plane. A player who aborts, turns
        # back or holds goal-side without crossing that plane hasn't missed.
        axis = (aim.view(f.n, 2, size, 3)*self.world[None, :, None]).view(f.n, f.c, 3)
        self.axis.copy_(torch.where(start[..., None], axis, self.axis))
        initial_ball = x[:, :1, :3]*self.position+delta[:, :1]
        initial = (initial_ball*axis).sum(-1)
        self.line.copy_(torch.where(start, initial, self.line))
        car = (f.cars[..., :3]*self.axis).sum(-1)
        ball = (f.ball[:, None, :3]*self.axis).sum(-1)
        through = (f.cars[..., 3:6]*self.axis).sum(-1)
        self.passed.logical_or_(self.committed & live & (through >= 450.) &
                                (car > self.line+50.) & (car > ball+150.))

        # A tackle can start before either contact. Allow three decisions
        # from the first actual hit without extending the outcome deadline.
        early = (self.left > self.WINDOW-self.CONTACTS) | (pending & (self.recent > 0))
        initial_hit = (early | remember) & solo & ~self.hits.any(-1, keepdim=True)
        self.recent.sub_(1).clamp_min_(0).masked_fill_(idle & contact, 0)
        self.recent.masked_fill_(initial_hit, self.CONTACTS-1)
        self.hits.logical_or_(touch & live & (early | remember))
        sides = team(self.hits)
        both = sides.all(-1, keepdim=True)
        ambiguous = (self.hits.view(f.n, 2, size).sum(-1) > 1).any(-1, keepdim=True)
        interrupted = (touch & ~self.hits).any(-1, keepdim=True)
        cancel = ambiguous | interrupted | ~(playing | scored)
        settle = pending & ~cancel & (scored | (self.left == 1))

        # A free ball must actually travel and improve on its incoming
        # velocity. A favorable bounce into the other team's control loses.
        progress = (f.ball[:, 1:2]-self.origin)*self.sign
        gain = (f.ball[:, 4:5]-self.velocity)*self.sign
        moved = (progress >= 400.) & (gain >= 180.) & (f.ball[:, 4:5]*self.sign > 0.)
        edge = torch.where(held.any(-1, keepdim=True), held, moved)
        # A distant roll can veto the defender's credit without qualifying
        # as a shot. Only an imminent threat overrides control and progress.
        shot = danger > 0
        edge = torch.where(shot.any(-1, keepdim=True), shot, edge)
        won = torch.where(scored, goals, edge)
        lost = won.flip(-1)
        win = self.hits & seats(won & self.pressure.flip(-1))
        miss = self.passed & seats(~sides & lost & (sides | self.pressure).flip(-1))
        # A demolition ends that car's personal credit chain. Keep the
        # actual contacts for judging the duel, even if one car is gone.
        eligible = settle & live
        challenge = (eligible & ~both)*(self.WON*win-self.MISSED*miss)
        fifty = (eligible & both & self.hits & ~seats(lost)) * (
            self.NEUTRAL + (self.WON-self.NEUTRAL)*seats(won))

        # Require separation before another duel. A continuous scrum cannot
        # pay on a timer. A goal or restart clears only that field.
        self.left.sub_(pending.int()).masked_fill_(pending & (cancel | settle), -1)
        self.recent.masked_fill_(~playing | (pending & (cancel | settle)), 0)
        self.left.masked_fill_(~playing | ((self.left < 0) & ~opposed), 0)
        return challenge, fifty
