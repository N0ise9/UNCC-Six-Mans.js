"""Follow real contacts in the simulator. No future data enters the policy."""
from math import dist

from neural_coordination import owns_ball


HORIZON = 30  # 2 s at 15 decisions per second
RESULTS = ("scored", "conceded", "received", "retained", "saved", "danger",
           "turnover", "recovered", "neutral", "interrupted")


def under_pressure(frame):
    return any(car.team != frame.me.team and not car.demolished and dist(car.pos, frame.ball) < 620
               for car in frame.others)


class FollowUp:
    """One bounded observation window. Another touch cannot restart the clock."""
    def __init__(self, before, frame, tick, threat, *, second_touch=False):
        self.start = tick
        self.d = frame.me.direction
        self.shot = threat(frame, self.d) > .08
        self.emergency = threat(before, -self.d) > .08
        self.ball = frame.ball
        self.boost = before.me.boost
        self.received = self.lost = False
        self.possession = 0
        self.second_touch = second_touch
        self.clean_next_touch = False
        self.clean_chain = True

    def advance(self, frame, tick, teammate, rival, goal, done, threat):
        """Return a category and a small delayed reward on the deciding tick."""
        if goal:
            return ("scored", .15) if goal > 0 else ("conceded", -.14)
        age = tick - self.start
        if frame.kickoff or frame.me.demolished or (done and age < HORIZON):
            return "interrupted", 0.
        # Simultaneous hits are ambiguous. A save by a goalkeeper is not
        # evidence that the shooter gave the ball away.
        if rival and not frame.touched and not teammate:
            self.lost = True
        if teammate and not self.lost and not frame.touched and age >= 3 and dist(frame.ball, self.ball) >= 600:
            self.received = True
        self.possession = self.possession + 1 if not rival and owns_ball(frame) else 0
        if self.second_touch:
            # Contact in a subsequent physics batch is not automatically a
            # new play: require separation in time, no opposing hit, and
            # sustained possession at the end. Ambiguous hits break the chain.
            self.clean_chain &= not rival
            if age >= 4 and frame.touched and not teammate and not rival:
                self.clean_next_touch = True
            if (age >= HORIZON and self.clean_chain and self.clean_next_touch and self.possession >= 4
                    and threat(frame, -self.d) <= .08
                    and (frame.ball[1] - self.ball[1]) * self.d > 150):
                return "second_touch", .22
        if age < HORIZON:
            return None
        progress = (frame.ball[1] - self.ball[1]) * self.d
        me = frame.me
        if threat(frame, -self.d) > .08:
            return "danger", -.12
        if self.possession >= 3 and progress > 150:
            return "retained", .10
        if self.received and not self.lost:
            return "received", .08
        if self.emergency and (progress > 850 or abs(frame.ball[0]) > 2400):
            return "saved", .10
        if self.lost and not self.shot and not self.emergency:
            # Only charge a turnover when possession actually changed or a
            # counterattack materialised, not every challenge or blocked shot.
            if progress < -400 or any(c.team != me.team and not c.demolished and
                                      dist(c.pos, frame.ball) < 280 for c in frame.others):
                exposed = all(c.demolished or c.pos[1] * self.d > frame.ball[1] * self.d
                              for c in (me, *frame.others) if c.team == me.team)
                wasted = self.boost - me.boost > 35
                return "turnover", -.07 - .04 * exposed - .025 * wasted
        if (self.shot and me.grounded and me.pos[2] < 45 and me.boost >= 10
                and (frame.ball[1] - me.pos[1]) * self.d > 350 and not self.lost):
            return "recovered", .04
        return "neutral", 0.


def report(counts):
    return {key: counts["outcome_" + key] for key in RESULTS}
