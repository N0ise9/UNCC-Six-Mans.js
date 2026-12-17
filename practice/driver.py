"""One decision loop shared by the RLBot car and the practice simulator."""
import os

from arena import Controls, Frame
from controller import Controller
from policy import DISCOUNT, MATCH, PROMOTED, Model, Policy, options, potential, save_snapshot
from replay_prior import ReplayBook, ReplayReader
from skills import fit, observe, read_key, touch_key
from telemetry import dashboard


class Driver:
    def __init__(self, policy: Policy | None = None, *, learning=True, path=None, book=None, telemetry=None):
        # An injected policy is managed by the simulator or a test.
        default_path = path is None
        path = MATCH if default_path else path
        self.path = path if policy is None and learning else None
        self.policy = policy or Policy(Model.load(path), explore=0.06)
        # Only the live RLBot entry point starts a background writer. Isolated
        # drivers with custom paths can supply a writer explicitly.
        self.telemetry = telemetry if self.path else None
        if self.path and default_path and self.telemetry is None:
            self.telemetry = dashboard(path.with_name("live.json"))
        self.reported_at = None
        self.simulation = PROMOTED if path == MATCH else path.with_name(PROMOTED.name)
        self.sim_stamp = None
        self.live_skills = fit(self.policy.model.skills) if self.path else {}
        self.learning = learning
        self.live_book = self.path == MATCH and book is None
        self.report_runtime = default_path and self.live_book and self.telemetry is not None
        self.reader = ReplayReader(book or ReplayBook()) if book is not None or self.live_book else None
        self.controls = Controller()
        self.dirty = False
        self.saved = self.policy.model.counts["updates"]
        self.reset()

    def reset(self):
        if self.reader:
            self.reader.recent.clear()
        self.refresh_at = 0
        self.policy.history.clear()
        self.controls.reset()
        self.start = self.last = None
        self.forecast = None
        self.touch = 0
        # Set aside whole drills or uninterrupted live plays for accuracy checks.
        self.check = self.policy.model.counts["updates" if self.path else "drills"] % 5 == 4
        self.key = self.action = ""
        self.touched = False

    def refresh_simulation(self):
        # Read only accepted results. Keep the current policy, pending returns,
        # random state and unsaved match evidence across a promotion.
        try:
            info = self.simulation.stat()
            stamp = (info.st_ino, info.st_mtime_ns, info.st_size)
            if stamp == self.sim_stamp or not 0 < info.st_size <= 2_000_000:
                return
            candidate = Model.load(self.simulation)
            modes = candidate.simulation_modes()
            if not candidate.values:
                return
            self.policy.prior = candidate
            # Only real drivers can acknowledge a version, on a playable frame.
            save_snapshot(self.path.with_name("driver.json"), {
                "version": 1, "pid": os.getpid(), "revision": candidate.revision,
                "updates": candidate.counts["updates"], "drills": candidate.counts["drills"],
                "by_mode": modes,
            })
            self.sim_stamp = stamp
        except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
            # A missing, busy or damaged optional file must never stop driving.
            return

    def step(self, frame: Frame) -> Controls:
        if frame.me.demolished:
            self.reset()
            return Controls()
        checked = False
        if self.last:
            if (frame.time < self.last.time or frame.time > self.last.time + 0.5
                    or self.last.scores != frame.scores or frame.me.id != self.last.me.id
                    or (frame.kickoff and not self.last.kickoff)):
                self.reset()
        self.touched |= frame.touched
        if self.reader:
            self.reader.track(frame)
        if (self.start is None or frame.time - self.start.time >= 0.36
                or self.start.kickoff != frame.kickoff):
            if self.path and frame.time >= self.refresh_at:
                self.refresh_simulation()
                if self.live_book:
                    self.reader.book.refresh()
                    checked = True
                self.refresh_at = frame.time + 10
            estimate, advice = self.reader.read(frame) if self.reader else (frame, None)
            model = self.policy.model
            if self.learning and self.forecast:
                observe(model.skills, self.forecast, frame, self.action, self.check)
                if self.path:
                    self.live_skills = fit(model.skills)
            self.forecast = estimate
            size = str(1 + sum(c.team == frame.me.team for c in frame.others))
            source = self.policy.prior if self.path else model
            tuning = source.tuning.get(size, {})
            if self.live_skills:
                tuning = tuning | self.live_skills
            closure = {}
            if tuning:
                for car in estimate.others:
                    bias = tuning.get(read_key(estimate, car))
                    if bias:
                        closure[car.id] = bias
            state, choices = options(estimate, closure)
            action = self.policy.choose(state, choices, advice)
            self.touch = tuning.get(touch_key(frame, action), 0) if tuning else 0
            if self.path:
                self.dirty = True
                model.counts["touch_uses"] += int(bool(self.touch))
                model.counts["read_uses"] += int(bool(closure))
                if self.policy.used_simulation:
                    model.counts["sim_comparisons"] += 1
                    model.counts["sim_changes"] += int(self.policy.simulation_changed)
            if self.learning and self.reader:
                counts = self.policy.model.counts
                counts["projected"] += int(estimate is not frame)
                counts["comparisons"] += int(self.policy.used_advice)
                counts["adjustments"] += int(self.policy.changed_choice)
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
        controls = self.controls.drive(frame, self.action, self.touch)
        if checked and self.report_runtime:
            self.telemetry.runtime(self.reader.book.digest)
        if self.telemetry and (self.reported_at is None or frame.time < self.reported_at
                               or frame.time >= self.reported_at + 1):
            self.reported_at = frame.time
            self.telemetry.publish(self.policy.model)
        return controls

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
        if self.path and (self.dirty or self.policy.model.counts["updates"] != self.saved):
            self.policy.model.save(self.path)
            self.saved = self.policy.model.counts["updates"]
            self.dirty = False
