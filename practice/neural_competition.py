"""Training-only sparring. Never substitute actions for a learning car."""
from collections import deque
from pathlib import Path

from neural_branches import fork
from neural_sparring import NextoTeam, available


def source(home):
    folder = Path(home) / "sparring" / "nexto"
    if not (folder / "disabled").exists() and available(folder):
        return folder
    return None


def report(counts, enabled):
    fields = ("games", "wins", "draws", "losses", "goalsFor", "goalsAgainst",
              "starts", "forwards", "scored", "conceded", "retries", "held")
    return dict(enabled=enabled, failures=counts.get("sparring_failures", 0),
                saves={k: counts.get("save_lesson_" + k, 0)
                       for k in ("attempts", "student", "verified", "frames", "used")},
                rows=[dict(size=size, **{k: counts.get(f"sparring_{size}_{k}", 0) for k in fields})
                      for size in (1, 2, 3)])


class Sparring:
    """Rotate stronger teams through a field, preserving ordinary self-play.

    In short plays, keep a few recent physics snapshots in this worker only.
    A conceded goal can earn one fresh seven-second attempt. No old commands,
    outcomes, labels or future positions become observations on the retry.
    """
    def __init__(self, size):
        self.size = size
        self.delay = None
        self.disabled = False
        self.rival = self.pending = None
        self.history = deque(maxlen=6)

    def begin(self, field, folder, *, retry=False):
        self.rival = None
        self.retry = retry
        self.history.clear()
        if not folder or self.disabled:
            return
        if not retry:
            # Stagger the longer fixtures. Rule-based and historical teams
            # keep the majority of games, even after a string of losses.
            interval = 6 - self.size
            if self.delay is None:
                self.delay = 3 - self.size if field.match else field.rng.randrange(interval)
            if self.delay:
                self.delay -= 1
                return
            self.delay = interval - 1
        try:
            self.rival = NextoTeam(folder, field.sim, range(1 - field.team, 2 * self.size, 2))
        except (OSError, RuntimeError, ImportError, ValueError, TypeError, AttributeError):
            self.fail(field.stats)

    def fail(self, stats):
        # Keep the original opponent for fallback. Exclude this entire
        # fixture, even if the failure only happened at the last decision.
        self.rival = self.pending = None
        self.disabled = True
        self.history.clear()
        stats["sparring_failures"] += 1

    def play(self, field, frames):
        if self.rival is not None:
            try:
                actions = self.rival(frames, field.first)
            except (RuntimeError, ValueError, TypeError, KeyError, IndexError, AttributeError):
                self.fail(field.stats)
                return field.rivals(frames, True)
            if (not field.match and not self.retry and field.ticks % 10 == 0
                    and not frames[0].kickoff and abs(frames[0].ball[1]) < 4200):
                self.history.append((field.ticks, fork(field.sim), frames[0].remaining))
            return actions
        return field.rivals(frames, field.first)

    def finish(self, field):
        """One independent score per completed fixture. Never count a training draw as a save."""
        prefix = f"sparring_{self.size}_"
        scored, allowed = field.scores[field.team], field.scores[1-field.team]
        if field.match:
            field.stats[prefix + "games"] += 1
            field.stats[prefix + ("wins" if scored > allowed else "losses" if scored < allowed else "draws")] += 1
            field.stats[prefix + "goalsFor"] += scored
            field.stats[prefix + "goalsAgainst"] += allowed
            return
        field.stats[prefix + "starts"] += 1
        field.stats[prefix + "forwards"] += int(scored > 0 or "advanced" in field.attack.stages)
        field.stats[prefix + "scored"] += int(scored > 0)
        field.stats[prefix + "conceded"] += int(allowed > 0)
        if self.retry:
            field.stats[prefix + "retries"] += 1
            field.stats[prefix + "held"] += int(not allowed)
        elif allowed:
            options = [(sim, clock, field.team) for tick, sim, clock in self.history
                       if 24 <= field.ticks - tick <= 60 and clock >= 7]
            if options:
                self.pending = field.rng.choice(options)
        self.history.clear()
