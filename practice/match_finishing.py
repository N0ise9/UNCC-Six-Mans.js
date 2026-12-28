"""One opening chance per finishing scrimmage, separate from later open play."""
from math import hypot


class FinishWindow:
    """Call after Outcomes.step with fresh per-game counts at 15 Hz."""

    def __init__(self, side):
        self.side = side
        self.closed = False
        self.clean_contact = False

    def step(self, tick, before, after, counts):
        if self.closed:
            return
        us, them = self.side, 1-self.side
        f, a = before[us], after[us]
        if tick >= 5*15 or f.kickoff or a.kickoff or not counts["finishingStarts"]:
            self.closed = True
            return

        defended = any(car.touched for car in after[them::2])
        if (not counts["finishingTouches"] and not defended and counts["openTouches"]
                and sum(car.touched for car in after[us::2]) == 1):
            self.clean_contact = True
            # Require a horizontal impact and an outgoing path toward goal.
            # Vertical bounces alone cannot turn a graze into an attacking touch.
            x, y, _ = a.ball
            vx, vy, _ = a.velocity
            toward = (a.me.direction*5120-y)*vy - x*vx
            if toward > 0 and hypot(vx-f.velocity[0], vy-f.velocity[1]) >= 180:
                counts["finishingTouches"] = 1

        # Outcomes can confirm the preceding strike from the pre-save frame.
        # A verified shot also proves a meaningful contact on lofted redirects.
        if self.clean_contact and counts["shots"] and not counts["finishingShots"]:
            counts["finishingTouches"] = counts["finishingShots"] = 1
        if defended or any(a.scores):
            if not defended and a.scores[us] and counts["finishingShots"]:
                counts["finishingGoals"] = 1
            self.closed = True
