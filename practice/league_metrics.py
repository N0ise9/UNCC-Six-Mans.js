"""Read-only league telemetry at the 15 Hz driver cadence.

Each event and its result are emitted together, even across PPO windows.
No action, policy, reward or random state is changed by these estimates.
"""
import torch


KEYS = ("ticks", "possessionTicks", "touches", "challenges", "challengeWins",
        "kickoffs", "kickoffWins", "shots", "conversions", "threats",
        "interventions", "boostTicks", "usefulBoostTicks", "recoveries",
        "quickRecoveries", "aerials", "aerialHits")


class Metrics:
    """One tracker per arena batch. Keep all state at fixed device addresses."""

    def __init__(self, f):
        self.f = f
        self.direction = f.ball.new_tensor([1., -1.])
        self.one = torch.ones_like(f.scores)
        self.wait = torch.zeros_like(f.ball[:, :1], dtype=torch.int32)
        self.delay = torch.zeros_like(self.wait)
        self.opening = torch.zeros_like(self.wait, dtype=torch.bool)
        self.origin = torch.zeros_like(f.ball[:, :1])
        self.shot = torch.zeros_like(f.scores, dtype=torch.int32)
        self.lane = torch.zeros_like(f.scores, dtype=torch.bool)
        self.clear = torch.zeros_like(self.shot)
        self.flight = torch.zeros_like(f.touched, dtype=torch.int32)
        self.aerial = torch.zeros_like(f.touched, dtype=torch.bool)
        self.raised = torch.zeros_like(self.aerial)
        self.landing = torch.zeros_like(self.flight)
        self.grounded = torch.zeros_like(self.aerial)
        self.fueled = torch.zeros_like(self.aerial)
        self.speed = torch.zeros_like(f.touched)
        self.reset()

    def reset(self):
        """Discard graph warmup. In real games only the restarting fields reset."""
        for value in (self.wait, self.delay, self.opening, self.origin, self.shot, self.lane,
                      self.clear, self.flight, self.aerial, self.raised, self.landing):
            value.zero_()
        cars = self.f.cars
        alive = ~cars[..., 18].bool()
        self.grounded.copy_(cars[..., 16].bool() & alive)
        self.fueled.copy_((cars[..., 15] > 0.) & alive)
        self.speed.copy_(cars[..., 3:6].norm(dim=-1))

    def _contests(self, f, contact, goal, stop, kickoff, held, threat, alive):
        # Settle both sides of a 50/50 at the same instant. Keep the kickoff
        # distinct from subsequent open play, including an unanswered first hit.
        gap = (f.cars[..., :3]-f.ball[:, None, :3]).norm(dim=-1)
        near = ((gap <= 500.) & alive).view(f.n, 2, -1).any(-1).all(-1, keepdim=True)
        self.wait.add_(1).mul_(kickoff)
        stalled = kickoff & (self.wait == 60) & ~contact
        start = contact & (self.delay == 0) & torch.where(kickoff, self.wait <= 60, near)
        self.opening.copy_(torch.where(start, kickoff, self.opening))
        self.origin.copy_(torch.where(start, f.ball[:, 1:2], self.origin))
        self.delay.copy_(torch.where(start, torch.where(kickoff, 18, 9), self.delay))
        scored = goal.any(-1, keepdim=True)
        settled = (self.delay > 0) & (scored | ((self.delay == 1) & ~stop))
        self.delay.sub_((~start).int()).clamp_min_(0).masked_fill_(stop, 0)
        self.wait.masked_fill_(stop, 0)
        advanced = (f.ball[:, 1:2]-self.origin)*self.direction >= 500.
        advantage = torch.where(held.any(-1, keepdim=True), held, advanced)
        advantage = torch.where(threat.any(-1, keepdim=True), threat, advantage)
        won = torch.where(scored, goal, advantage)
        opening = settled & self.opening
        challenge = settled & ~self.opening
        return (challenge.expand_as(goal), challenge & won,
                (opening | stalled).expand_as(goal), opening & won)

    def _shots(self, hits, contact, goal, stop, threat):
        # A goal needs its own clean attacking touch. A redirect ends the
        # previous attempt, even if a teammate ultimately scores.
        fresh = (hits == 1) & (hits.flip(-1) == 0) & ~self.lane & (threat | goal)
        previous = self.shot > 0
        converted = goal & (fresh | (previous & ~contact))
        resolved = previous & (contact | stop | (self.shot == 1))
        shots = resolved.float() + (fresh & stop)
        self.shot.sub_(1).clamp_min_(0).masked_fill_(contact, 0).masked_fill_(fresh, 45).masked_fill_(stop, 0)

        # Resolve a projected goal-lane episode on exit. Only a defender's
        # uncontested touch followed by four safe intervals counts as a block.
        ended = (self.lane & ~threat) | (goal & (self.lane | threat))
        block = ended & (hits == 0) & (hits.flip(-1) > 0) & ~stop
        safe = ~threat & ~stop
        intervention = (self.clear == 1) & safe
        resolved_block = (self.clear > 0) & ((self.clear == 1) | ~safe)
        threats = (ended & ~block).float() + resolved_block
        self.clear.sub_(1).clamp_min_(0).masked_fill_(~safe, 0).masked_fill_(block, 3)
        self.lane.copy_(threat & ~stop)
        return shots, converted, threats.flip(-1), intervention.flip(-1)

    def _cars(self, f, controls, stop, kickoff, alive):
        cars = f.cars
        ground = cars[..., 16].bool()
        height = cars[..., 2]
        speed = cars[..., 3:6].norm(dim=-1)
        # The native event includes midpoint pickups and minimum-duration
        # boost that outlives the button press. Older fixtures lack events.
        events = getattr(f, "events", None)
        if events is not None and events.shape[-1] >= 7:
            burn = events[..., 6].bool() & alive
        else:
            burn = self.fueled & (controls[..., 6] > .5) & alive
        gain = burn & (speed-self.speed >= 30.)

        # Attribute an aerial to the same jumping car, at most once per
        # flight. Wall riding, kickoffs, respawns and low hops do not qualify.
        jump = self.grounded & ~ground & (controls[..., 5] > .5) & ~kickoff & alive
        self.flight.masked_fill_(jump, 45)
        high = (height >= 250.) & (f.ball[:, 2:3] >= 320.) & ~ground
        self.aerial.logical_or_((self.flight > 0) & high)
        hit = self.aerial & high & f.touched.bool() & alive
        attempted = self.aerial & alive & (hit | ground | stop | (self.flight == 1))
        self.flight.sub_(1).clamp_min_(0).masked_fill_(hit | ground | stop | ~alive, 0)
        self.aerial.logical_and_(self.flight > 0)

        # Time the final descent, so a long intentional flight is not a
        # slow recovery. A failed landing cannot retry until a new ascent.
        self.raised.logical_or_((height >= 225.) & ~ground)
        descent = self.raised & (height < 150.) & ((cars[..., 5] < 0.) | ground)
        self.raised.logical_and_(~(descent | ground | stop) & alive)
        self.landing.masked_fill_(descent & (self.landing == 0), 7)
        upright = ground & (height <= 80.) & (cars[..., 14] >= .7)
        recovered = (self.landing > 0) & alive & (upright | (self.landing == 1))
        self.landing.sub_(1).clamp_min_(0).masked_fill_(recovered | stop | ~alive, 0)

        # A restart replaces the cars after this sample. Do not compare a
        # new spawn to its predecessor's boost, orientation or momentum.
        self.fueled.copy_((cars[..., 15] > 0.) & alive & ~stop)
        self.grounded.copy_(ground & alive & ~stop)
        self.speed.copy_(speed)
        rows = torch.stack((burn, gain, recovered, recovered & upright, attempted, hit), -1)
        return rows.view(f.n, 2, -1, 6).sum(2, dtype=torch.float32).unbind(-1)

    @torch.no_grad()
    def step(self, f, controls, delta, restart, kickoff, held, threat):
        """Sample after physics and before resetting goals. Kickoff is pre-step."""
        hits = f.touched.view(f.n, 2, -1).sum(-1, dtype=torch.float32)
        contact = hits.any(-1, keepdim=True)
        alive = ~f.cars[..., 18].bool()
        stop, opening = restart[:, None], kickoff[:, None]
        goal, held, threat = delta.bool(), held.bool(), threat.bool()
        contests = self._contests(f, contact, goal, stop, opening, held, threat, alive)
        shots = self._shots(hits, contact, goal, stop, threat)
        cars = self._cars(f, controls, stop, opening, alive)
        return torch.stack((self.one, held, hits, *contests, *shots, *cars), -1)
