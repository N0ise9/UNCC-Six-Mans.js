"""Shared, causal Phase 2 observations. No exercise keys or future actions."""
import numpy as np

from neural_features import FIELD, History, PLAYERS, V2_WIDTH, V4_WIDTH, V5_WIDTH, WIDTH
from neural_field import PAD_COUNT, TIMES
from neural_memory import TRAITS

# Drop the motor-only Academy objective block entirely. Move other-player
# features together to keep them aligned with the selector's arrival order.
CONTEXT_WIDTH = WIDTH - (V5_WIDTH - V4_WIDTH)
INTERCEPTS = FIELD.start + 1 + 4*PAD_COUNT + 7*len(TIMES)
PAD_FLAGS = slice(FIELD.start+3, FIELD.start+1+4*PAD_COUNT, 4)
BALL_SAMPLES = slice(FIELD.start+1+4*PAD_COUNT, INTERCEPTS, 7)
SEAT_BLOCKS = ((38, 19), (V2_WIDTH, 4), (V4_WIDTH-5, 1), (PLAYERS.start, TRAITS), (INTERCEPTS+8, 8))


class Context(History):
    """One per car per game. New kickoffs retain only the player profiles."""

    def prime(self, frame):
        """Advance through preceding replay frames without encoding unused rows."""
        self.observe(frame, encode=False)

    def new_play(self):
        self.frames.clear()
        self.jump = 0.
        self.fresh = True
        self.match.clear_play()


def measure(counts, raw, seconds):
    """Observe input coverage only. No estimates of policy quality."""
    counts["fieldDecisions"] += 1
    counts["allPads"] += int(np.count_nonzero(raw[PAD_FLAGS]) == PAD_COUNT)
    counts["projected"] += int(raw[BALL_SAMPLES].any())
    counts["playerHistory"] += int(raw[PLAYERS.start:PLAYERS.stop:TRAITS].any())
    counts["historySeconds"] = max(counts["historySeconds"], min(15., seconds))


def encode(frame, mates, rivals, context=None):
    """Use the same car for pose, approach, intercept and tendencies in each slot."""
    raw = Context().observe(frame) if context is None else context
    if raw.shape != (WIDTH,):
        raise ValueError("Bad field observation width")
    # Motor inputs are distance ordered. Stable sort ties in Frame.others order.
    me = frame.me
    by_distance = sorted(frame.others, key=lambda c: sum((a-b)**2 for a,b in zip(c.pos, me.pos)))
    source = {}
    ally, enemy = 0, 2
    for c in by_distance:
        if c.team == me.team:
            source[c.id] = ally
            ally += 1
        else:
            source[c.id] = enemy
            enemy += 1
    result = raw.copy()
    for offset, group in ((0, mates[:2]), (2, rivals[:3])):
        for i, car in enumerate(group, offset):
            j = source[car.id]
            if i == j:
                continue
            for start, width in SEAT_BLOCKS:
                a, b = start+i*width, start+j*width
                result[a:a+width] = raw[b:b+width]
    return np.concatenate((result[:V4_WIDTH], result[V5_WIDTH:]))
