"""Adjust the frozen opponent's reaction time in short RocketSim training plays."""
from collections import deque
from weakref import ref


# Decisions run at 15 Hz. The last rung uses the unmodified team.
HOLDS = (9, 5, 3, 2, 1)
WINDOW = 24


def _prefix(size, level):
    return f"ladder_{size}_{level}_"


def report(counts, enabled):
    """Keep training starts distinct from regulation matches and retries."""
    metrics = ("starts", "forwards", "scored", "earned", "conceded", "promoted", "demoted")
    rows = []
    for size in (1, 2, 3):
        for level, hold in enumerate(HOLDS, 1):
            prefix = _prefix(size, level)
            rows.append(dict(size=size, level=level, hold=hold,
                             **{k: counts.get(prefix + k, 0) for k in metrics}))
    return dict(enabled=enabled, rows=rows)


class _Committed:
    """Repeat one decision per seat. Only consult the team when a new action is due."""
    def __init__(self, rival, hold):
        self.rival, self.hold = rival, hold
        self.seats = None
        self.left = 0

    def __call__(self, frames, reset):
        seats = tuple((f.me.id, f.me.demolished) for f in frames)
        # Never carry an old jump or boost through a reset or respawn.
        reset = reset or self.seats != seats
        if reset or not self.left:
            self.moves = tuple(self.rival(frames, reset))
            self.seats = seats
            self.left = self.hold
        self.left -= 1
        return list(self.moves)


class Ladder:
    """One field's recent results. Workers share only additive outcome counts."""
    def __init__(self, size, counts=None):
        self.size = size
        self.level = 1
        self._active = None
        self.recent = deque(maxlen=WINDOW)
        # Resume through each boundary with a net promotion for this mode.
        # Never sum ranks from parallel workers or replay their old goals.
        while counts and self.level < len(HOLDS):
            up = counts.get(_prefix(size, self.level) + "promoted", 0)
            down = counts.get(_prefix(size, self.level + 1) + "demoted", 0)
            if up <= down:
                break
            self.level += 1

    def begin(self, rival, field):
        self._active = None
        if rival is None or field.match or field.lane != "situations" or field.sparring.retry:
            return rival
        hold = HOLDS[self.level - 1]
        team = rival if hold == 1 else _Committed(rival, hold)
        # A failed opponent is discarded immediately, even if finish is skipped.
        self._active = ref(team)
        return team

    def finish(self, field):
        """Return whether to exclude this play from full-strength sparring totals."""
        active, self._active = self._active, None
        if active is None or field.sparring.rival is None or field.sparring.rival is not active():
            return False  # Failed or replaced opponents supply no result.
        handicapped = HOLDS[self.level - 1] > 1
        prefix = _prefix(self.size, self.level)
        scored = field.scores[field.team] > 0
        conceded = field.scores[1 - field.team] > 0
        stages = field.attack.stages
        # Count every goal on the scoreboard, but require an uninterrupted
        # learner-created shot or buildup goal to earn a harder opponent.
        earned = scored and ("goals" in stages or bool(field.conversion and field.conversion.scored))
        field.stats[prefix + "starts"] += 1
        field.stats[prefix + "forwards"] += int(scored or "advanced" in stages)
        field.stats[prefix + "scored"] += int(scored)
        field.stats[prefix + "earned"] += int(earned)
        field.stats[prefix + "conceded"] += int(conceded)
        self.recent.append((earned, conceded))
        if len(self.recent) == WINDOW:
            goals, allowed = map(sum, zip(*self.recent))
            if self.level < len(HOLDS) and goals >= 2 and goals >= allowed:
                self.level += 1
                field.stats[prefix + "promoted"] += 1
                self.recent.clear()
            elif self.level > 1 and allowed >= goals + 4:
                self.level -= 1
                field.stats[prefix + "demoted"] += 1
                self.recent.clear()
        return handicapped
