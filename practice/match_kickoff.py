"""Aim the certified Academy speed flip past the oncoming challenger."""
from dataclasses import replace
from math import cos, hypot, sin

from neural_features import commands


def ready(frame):
    return (frame.kickoff and not frame.touched and hypot(*frame.ball[:2]) <= 1
            and hypot(*frame.velocity) < 5)


def response(weights, index):
    action = weights["opening.responses"][index].copy()
    action[5:] = action[5:] >= .5
    return commands(action)


class Runup:
    """Use the spawn's learned button timing even after adjusting the angle.

    The original nearest-pose lookup loses the flip as soon as the new
    steering line takes the car off the exact Academy trajectory. Follow
    that trajectory's clock at 120 Hz, independent of the LAN packet phase.
    """

    @classmethod
    def begin(cls, frame, weights):
        me = frame.me
        if (not ready(frame) or not me.grounded or hypot(*me.vel) > 160 or
                not any(c.team != me.team and not c.demolished for c in frame.others)):
            return None
        d = me.direction
        for lane, pose in enumerate(weights["opening.poses"][:, 0]):
            x, y = float(pose[0])*50, float(pose[1])*50
            if (hypot(x-d*me.pos[0], y-d*me.pos[1]) > 30 or
                    d*(cos(me.yaw)*pose[6] + sin(me.yaw)*pose[7]) < .999):
                continue
            side = 1 if x > 0 else -1
            if abs(x) > 1000:
                # Skim the ball across the diagonal. Staying on the ground
                # lofts it over the challenge and leaves a dodge available.
                steer, jump = .065*side, False
            elif abs(x) > 100:
                # An opposite offset teammate can collect a ball sent back
                # across the center. Otherwise favor the team's left lane.
                outlet = any(c.team == me.team and not c.demolished and
                             hypot(d*c.pos[0]+x, d*c.pos[1]-y) < 120 for c in frame.others)
                jump = not outlet and x > 0
                steer = (.13 if jump else -.23)*side
            else:
                # The straight back spawn already gets a clean challenge.
                steer, jump = 0., False
            return cls(frame.time, weights, lane, steer, jump)
        return None

    def __init__(self, start, weights, lane, steer, jump):
        self.start, self.weights, self.lane = start, weights, lane
        self.steer, self.jump = steer, jump

    def command(self, frame):
        tick = round(120*(frame.time-self.start))
        phase = tick//8
        if not 0 <= phase < self.weights["opening.counts"].shape[1]:
            return None
        # A wider offset line can reach the ball one interval after the
        # recorded finish. Never replay the flip past the last valid sample.
        slot = self.lane, 32 if self.jump and phase == 33 else phase
        if self.weights["opening.counts"][slot] < 4:
            return None
        pose = self.weights["opening.poses"][slot]
        me, d = frame.me, frame.me.direction
        if hypot(d*me.pos[0]-50*pose[0], d*me.pos[1]-50*pose[1]) > 380:
            return None  # Bumped or left the calibrated route.
        action = response(self.weights, slot)
        if phase == 2:
            return replace(action, steer=self.steer)
        if phase >= 27 and self.steer:
            return replace(action, jump=self.jump and phase >= 30)
        return action
