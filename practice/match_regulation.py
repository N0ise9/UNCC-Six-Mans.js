"""Match clock for full games, separate from short fixed-length training windows."""
from simulation import rs

SECONDS = 300
KICKOFF_WAIT = 15
TOTAL_WAIT = 120
ZERO_PLAY = 60
MAX_SECONDS = 2*SECONDS + TOTAL_WAIT + ZERO_PLAY
FLOOR = rs.RLConst.BALL_REST_Z


class BallDown(Exception):
    """Stop a live 0:00 play on a ground collision inside a motor interval."""


class Regulation:
    def __init__(self, hz):
        self.hz = hz
        self.left = SECONDS*hz
        self.ticks = self.overtime_ticks = self.air_ticks = 0
        self.paused = self.waiting = 0
        self.kickoffs = 1
        self.overtime = self.done = self.capped = False
        self.restart = True

    @property
    def remaining(self):
        return self.left/self.hz

    @property
    def live_zero(self):
        return not self.left and not self.overtime

    def advance(self, end, score):
        """Consume one motor window. Only end.scores is a per-play goal delta."""
        self.ticks += 1
        self.restart = False
        goal = any(end.scores)
        # RocketSim drops the kickoff flag on the first contact on either
        # team. Bound both a stalled opening and the total paused time.
        if end.kickoff and not goal:
            if self.waiting < KICKOFF_WAIT*self.hz and self.paused < TOTAL_WAIT*self.hz:
                self.waiting += 1
                self.paused += 1
                return
            self.capped = True
        if self.overtime:
            self.overtime_ticks += 1
            if goal:
                self.done = True
            elif self.overtime_ticks >= SECONDS*self.hz:
                self.done = self.capped = True
            return
        if self.left:
            self.left -= 1
        else:
            self.air_ticks += 1
        if not self.left:
            if not goal and end.ball[2] > FLOOR:
                if self.air_ticks < ZERO_PLAY*self.hz:
                    return
                self.capped = True
            if score[0] != score[1]:
                self.done = True
                return
            self.overtime = True
        if goal or self.overtime:
            self.restart = True
            self.kickoffs += 1
            self.waiting = 0

    def report(self):
        return dict(seconds=SECONDS, overtimeTicks=self.overtime_ticks, kickoffs=self.kickoffs,
                    capped=self.capped, ticks=self.ticks)
