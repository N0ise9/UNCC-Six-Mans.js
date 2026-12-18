"""One decision loop shared by the RLBot car and the practice simulator."""
import os

from arena import Controls, Frame
from controller import Controller
from policy import DISCOUNT, MATCH, PROMOTED, Model, Policy, options, potential, save_snapshot
from replay_prior import ReplayBook, ReplayReader
from skills import fit, observe, read_key, touch_key
from telemetry import dashboard


class LiveLearning:
    """One set of learned values, replay evidence and checkpoints per process."""

    def __init__(self, path=None, book=None, telemetry=None, *, observations_only=False):
        self.path = MATCH if path is None else path
        self.model = Model.load(self.path)
        self.prior = Model()
        self.telemetry = telemetry
        if path is None and self.telemetry is None:
            self.telemetry = dashboard(self.path.with_name("live.json"))
        self.reported_at = self.reported_copies = None
        self.simulation = PROMOTED if self.path == MATCH else self.path.with_name(PROMOTED.name)
        self.sim_stamp = None
        self.live_skills = None if observations_only else fit(self.model.skills)
        self.live_book = not observations_only and self.path == MATCH and book is None
        self.report_runtime = path is None and (observations_only or self.live_book) and self.telemetry is not None
        self.book = ReplayBook() if self.live_book else book
        self.dirty = False
        self.saved = self.model.counts["updates"]
        self.refresh_at = 0
        self.pause_file = self.path.with_name("training.paused")
        self.pause_checked_at = None
        self.paused = False
        self.pause_revision = 0

    def check_pause(self, now=None):
        # Share a single poll across cars. Check again before a terminal
        # reward, even if the game clock has stopped since the last packet.
        if (now is not None and self.pause_checked_at is not None
                and -0.5 <= now - self.pause_checked_at < 1):
            return
        self.pause_checked_at = now
        try:
            self.pause_file.stat()
            paused = True
        except FileNotFoundError:
            paused = False
        except OSError:
            paused = True  # Keep driving without learning until readable.
        if self.paused != paused:
            self.paused = paused
            self.pause_revision += 1
            if paused:
                try:
                    self.save()
                except OSError:
                    pass  # Keep the dirty checkpoint for a later retry.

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
            self.prior = candidate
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

    def save(self):
        if self.dirty or self.model.counts["updates"] != self.saved:
            self.model.save(self.path)
            self.saved = self.model.counts["updates"]
            self.dirty = False

    def publish(self, now, copies=None):
        if not self.telemetry:
            return
        # Different sockets may deliver adjacent frames out of order.
        if (self.reported_at is None or now >= self.reported_at + 1
                or now < self.reported_at - 0.5 or copies != self.reported_copies):
            self.reported_at, self.reported_copies = now, copies
            if copies is None:
                self.telemetry.publish(self.model)
            else:
                self.telemetry.publish(self.model, copies=copies)


class Driver:
    def __init__(self, policy: Policy | None = None, *, learning=True, path=None, book=None, telemetry=None,
                 fleet=None):
        # Simulators and frozen policies never write to the active match.
        self.fleet = fleet
        self.live = None
        if policy is None and learning:
            self.live = fleet.live if fleet else LiveLearning(path, book, telemetry)
            policy = Policy(self.live.model, explore=0.06)
            book = self.live.book
        self.policy = policy or Policy(Model.load(MATCH if path is None else path), explore=0.06)
        self.learning = learning
        self.pause_revision = 0
        self.reader = ReplayReader(book) if book is not None else None
        self.controls = Controller()
        self.reset()

    def reset(self):
        if self.live and not self.fleet:
            self.live.refresh_at = 0
        self.controls.reset()
        self.last = None
        self._reset_credit()

    def _reset_credit(self):
        if self.reader:
            self.reader.recent.clear()
        self.policy.history.clear()
        self.start = None
        self.forecast = None
        self.touch = 0
        # Set aside whole drills or uninterrupted live plays for accuracy checks.
        self.check = self.policy.model.counts["updates" if self.live else "drills"] % 5 == 4
        self.key = self.action = ""
        self.touched = False

    def _sync_training(self, now=None):
        live = self.live
        live.check_pause(now)
        if self.pause_revision == live.pause_revision:
            return
        # Each car can miss a whole pause while another keeps playing.
        # Drop forecasts and pending rewards but preserve an ongoing maneuver.
        self.pause_revision = live.pause_revision
        self._reset_credit()
        if self.learning:
            self._explore = self.policy.explore
        self.learning = not live.paused
        self.policy.explore = self._explore if self.learning else 0

    def step(self, frame: Frame) -> Controls:
        if frame.me.demolished:
            self.reset()
            return Controls()
        live = self.live
        if live:
            self._sync_training(frame.time)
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
            if live:
                if frame.time >= live.refresh_at:
                    live.refresh_simulation()
                    if live.live_book:
                        live.book.refresh()
                        checked = True
                    live.refresh_at = frame.time + 10
                self.policy.prior = live.prior
            estimate, advice = self.reader.read(frame) if self.reader else (frame, None)
            model = self.policy.model
            if self.learning and self.forecast:
                start = self.fleet.unique_reads(self.forecast, frame) if self.fleet else self.forecast
                observe(model.skills, start, frame, self.action, self.check)
                if live:
                    live.live_skills = fit(model.skills)
            self.forecast = estimate
            size = str(1 + sum(c.team == frame.me.team for c in frame.others))
            source = self.policy.prior if live else model
            tuning = source.tuning.get(size, {})
            if live and live.live_skills:
                tuning = tuning | live.live_skills
            closure = {}
            if tuning:
                for car in estimate.others:
                    bias = tuning.get(read_key(estimate, car))
                    if bias:
                        closure[car.id] = bias
            state, choices = options(estimate, closure)
            action = self.policy.choose(state, choices, advice)
            self.touch = tuning.get(touch_key(frame, action), 0) if tuning else 0
            if live and self.learning:
                live.dirty = True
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
                if live:
                    # Keep checkpoint cadence roughly constant as cars join.
                    active = len(self.fleet.seats) if self.fleet else 1
                    if model.counts["updates"] - live.saved >= 40 * max(1, active):
                        self.save()
            self.start, self.action, self.key = frame, action, key
            self.touched = False
        self.last = frame
        controls = self.controls.drive(frame, self.action, self.touch)
        if checked and live.report_runtime:
            live.telemetry.runtime(live.book.digest)
        if live:
            live.publish(frame.time, self.fleet.copies() if self.fleet else None)
        return controls

    def finish(self, scores: tuple[int, int]):
        if self.live and self.start:
            self._sync_training()
        if self.start and self.learning:
            team = self.start.me.team
            own = scores[team] - self.start.scores[team]
            other = scores[1 - team] - self.start.scores[1 - team]
            if (own, other) in ((1, 0), (0, 1)):
                # A goal terminates the sequence. Never use the following
                # kickoff to estimate the value of what happened before it.
                self.policy.observe(self.key, 3 * (own - other) - potential(self.start), None)
                if self.fleet:
                    self.fleet.goal(scores)
                else:
                    self.policy.model.counts["scored" if own else "conceded"] += 1
            elif (own, other) == (0, 0):
                self.policy.truncate(self.key)
            if self.fleet:
                self.fleet.finished(self)
            else:
                self.save()
        self.reset()

    def save(self):
        if self.live:
            self.live.save()
