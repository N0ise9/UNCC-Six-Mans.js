"""Air dribble bump. Keep the ball live throughout the carry, challenge and finish."""
from functools import cache
from math import cos, dist, hypot, pi, sin

import RocketSim as rs

from arena import Controls


def feed(rng, level, d, side):
    """Vary the lob, run-up, attack angle and the keeper's position together."""
    from neural_trials import _car
    u = rng.uniform
    # Short rising feeds and longer crossing lobs. Keep the moving feed
    # reachable after takeoff while changing its speed and time to apex.
    speed, pace, gap, height, rise, runway, eta = rng.choice((
        (800, 600, 290, 210, 300, 2800, .53),
        (1100, 750, 380, 230, 300, 3400, .60),
        (1150, 850, 380, 215, 370, 3780, .73)))
    shift = u(-1, 1)*(10+28*level)
    vertical = u(-1, 1)*(3+10*level)
    lane = pi/2 + u(-1, 1)*(.035+.13*level)
    yaw = d*lane
    slip = side*u(.005, .012+.019*level)
    dx, dy = cos(yaw), sin(yaw)
    depth = d*u(4660, 4930)
    target = u(-1, 1)*(180+260*level)
    runway += shift*(2.-.2*level) + u(-1, 1)*(30+52*level)
    px, py = target-dx*runway, depth-dy*runway
    learner = _car(px, py, 17, yaw, speed+shift, u(82-10*level, 100))
    learner.rot_mat = rs.Angle(yaw=yaw+slip).as_rot_mat()
    keeper = _car(target+u(-1, 1)*(2+7*level), depth, 17, yaw-d*pi, 0., 40)
    gap += u(-1., 1.)*(.6+1.4*level)
    ball = (px+dx*gap, py+dy*gap, height-eta*vertical)
    return learner, keeper, ball, (dx*(pace+shift), dy*(pace+shift), rise+vertical)


def challenge(tick):
    # Jump once and then jump again to cover the rising release.
    return Controls(jump=0 <= tick < 3 or tick == 4)


@cache
def _shadow():
    from simulation import _init_field
    _init_field()
    return rs.Arena(rs.GameMode.SOCCAR)


def covered(team, state, ball, tick):
    """Would this actual unbumped keeper have stopped the same release?"""
    arena = _shadow()
    for old in arena.get_cars():
        arena.remove_car(old)
    arena.reset_kickoff(0)
    car = arena.add_car(team)
    car.set_state(state)
    arena.ball.set_state(ball)
    score = arena.blue_score if team == 1 else arena.orange_score
    for t in range(tick, tick+12):
        car.set_controls(rs.CarControls(jump=challenge(t).jump))
        arena.step(8)
        if car.get_state().ball_hit_info.is_valid:
            arena.step(192)
            return (arena.blue_score if team == 1 else arena.orange_score) == score
    return False


class Carry:
    def __init__(self):
        self.count = 0
        self.failure = ""
        self.separated = False
        self.power = 0.
        self.jump = None
        self.snapshot = None
        self.threat = False
        self.released = False

    def defend(self, sim, task, controls, tick):
        rival = sim._cars[task.rival]
        state, ball = rival.get_state(), sim._arena.ball.get_state()
        d = sim.frame(task.slot).me.direction
        if self.jump is None and 0 < (state.pos.y-ball.pos.y)*d < .40*ball.vel.y*d:
            self.jump = tick
        elapsed = tick-self.jump if self.jump is not None else -1
        controls[task.rival] = challenge(elapsed)
        if self.count >= 2 and self.jump is not None and task.other is None:
            self.snapshot = (rival.team, state, ball, elapsed)

    def fail(self, task, message):
        task.failed, self.failure = True, message
        return 0.

    def observe(self, task, before, after, rival, hits, command):
        me, d = after.me, after.me.direction
        if hits:
            return self.fail(task, "Another car touched the ball.")
        if task.other is not None:
            if after.touched:
                return self.fail(task, "Another touch after the bump changed the shot.")
            if after.time-task.other >= 1.6:
                return self.fail(task, "The released ball did not score in time.")
            return 1. if after.scores[me.team] > before.scores[me.team] else .75
        if task.launched and me.grounded:
            return self.fail(task, "Landed before clearing the keeper.")
        if any(me.id in pair or rival.id in pair for pair in task.bumps):
            if (me.id, rival.id) not in task.bumps or self.count < 2 or after.touched:
                return self.fail(task, "Contact came before a completed carry and release.")
            defender = next(c for c in before.others if c.id == rival.id)
            if (not self.released or self.power < 3 or before.me.grounded or before.me.pos[2] <= 55
                    or (defender.pos[1]-before.ball[1])*d <= 0
                    or not (rival.demolished or dist(rival.vel, defender.vel) > 300)
                    or after.time-self.last > 1.5):
                return self.fail(task, "Did not fly ahead of the released ball and displace the keeper.")
            self.threat = self.snapshot is not None and covered(*self.snapshot)
            if not self.threat:
                return self.fail(task, "That keeper would not have stopped this shot.")
            task.other = after.time
            return .75
        gap = dist(me.pos, after.ball)
        if after.touched:
            if (not task.launched or me.grounded or me.pos[2] < 135 or after.ball[2]-me.pos[2] < 35
                    or after.velocity[1]*d < 500 or dist(me.vel, after.velocity) > 800):
                return self.fail(task, "Keep the moving ball above the car in a controlled flight.")
            if not self.count or self.separated:
                if not self.count:
                    task.first = after.time
                    self.origin = after.ball[1]
                elif (self.power < 3 or after.time-task.first < .32
                      or d*(after.ball[1]-self.origin) < 300):
                    return self.fail(task, "Power through the carry for at least 0.32 seconds and 300 units.")
                self.count += 1
            self.last, self.power, self.separated, self.released = after.time, 0., False, False
        elif self.count:
            self.separated |= gap > 185
            if command.boost:
                self.power += max(0., before.me.boost-me.boost)
            if self.count == 1 and (gap > 445 or after.ball[2] < 150):
                return self.fail(task, "Lost the ball before the second controlled touch.")
            if self.count >= 2 and self.separated and me.pos[2] < after.ball[2]-80:
                self.released = True
        if self.count >= 2:
            return .55 if self.released else .45
        return .23 if self.count else .06 if task.launched else 0.
