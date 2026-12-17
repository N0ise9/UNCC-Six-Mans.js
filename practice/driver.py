"""One decision loop shared by the RLBot car and the practice simulator."""
from arena import Controls, Frame
from controller import Controller
from policy import DISCOUNT, MATCH, PROMOTED, Model, Policy, options, potential


class Driver:
    def __init__(self, policy: Policy | None = None, *, learning=True, path=MATCH):
        # An injected policy is managed by the simulator or a test.
        self.path = path if policy is None and learning else None
        self.policy = policy or Policy(Model.load(path), prior=Model.load(PROMOTED), explore=0.06)
        self.learning = learning
        self.controls = Controller()
        self.saved = self.policy.model.counts["updates"]
        self.reset()

    def reset(self):
        self.policy.history.clear()
        self.controls.reset()
        self.start = self.last = None
        self.key = self.action = ""
        self.touched = False

    def step(self, frame: Frame) -> Controls:
        if frame.me.demolished:
            self.reset()
            return Controls()
        if self.last:
            if (frame.time < self.last.time or frame.time > self.last.time + 0.5
                    or self.last.scores != frame.scores or frame.me.id != self.last.me.id
                    or (frame.kickoff and not self.last.kickoff)):
                self.reset()
        self.touched |= frame.touched
        if (self.start is None or frame.time - self.start.time >= 0.36
                or self.start.kickoff != frame.kickoff):
            state, choices = options(frame)
            action = self.policy.choose(state, choices)
            key = state + "/" + action
            if self.start and self.learning:
                # Progress is a difference of potentials, so circling and
                # farming touches cannot pay like a goal. Count at most one
                # productive touch per decision, even when a contact persists.
                progress = DISCOUNT * potential(frame) - potential(self.start)
                useful = self.touched and frame.velocity[1] * frame.me.direction > 250
                self.policy.observe(self.key, progress + 0.035 * useful, key)
                if self.path and self.policy.model.counts["updates"] - self.saved >= 40:
                    self.save()
            self.start, self.action, self.key = frame, action, key
            self.touched = False
        self.last = frame
        return self.controls.drive(frame, self.action)

    def finish(self, scores: tuple[int, int]):
        if self.start and self.learning:
            team = self.start.me.team
            own = scores[team] - self.start.scores[team]
            other = scores[1 - team] - self.start.scores[1 - team]
            if (own, other) in ((1, 0), (0, 1)):
                # A goal terminates the sequence. Never use the following
                # kickoff to estimate the value of what happened before it.
                self.policy.observe(self.key, 3 * (own - other) - potential(self.start), None)
                self.policy.model.counts["scored" if own else "conceded"] += 1
            elif (own, other) == (0, 0):
                self.policy.truncate(self.key)
            self.save()
        self.reset()

    def save(self):
        if self.path and self.policy.model.counts["updates"] != self.saved:
            self.policy.model.save(self.path)
            self.saved = self.policy.model.counts["updates"]
