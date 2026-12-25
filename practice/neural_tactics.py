"""Resource races, contested plays and defensive finishes in RocketSim."""
from math import atan2, cos, dist, hypot, pi, remainder, sin, tau

import RocketSim as rs

from arena import Controls
from neural_trials import _car

SKILLS = ("boost_steal", "small_pads", "challenge", "corner_clear", "backboard_clear",
          "low_boost_save", "fake_challenge", "squishy_save", "air_bump", "pass_play")
DEMOS = SKILLS


def _steer(car, x, y):
    """Turn toward a point and unwind before the car swings past it."""
    dx, dy = x - car.pos[0], y - car.pos[1]
    c, s = cos(car.yaw), sin(car.yaw)
    error = atan2(c * dy - s * dx, c * dx + s * dy) - .068 * car.angular[2]
    return 1. if error > .04 else -1. if error < -.04 else 0.


def pass_controls(drill, sender, tick, launch, frame):
    """Verified example candidates must aim the release and time the run."""
    if sender:
        if drill.first is not None:
            return Controls()
        return Controls(1., _steer(frame.me, *frame.ball[:2]))
    return Controls(float(drill.first is not None and tick >= launch))


def joint_controls(passing, slot, tick, frame, variant=0, *, release_line=None):
    """Line up a rolling release, then cushion its descent on the receiver's roof."""
    if hasattr(release_line, "controls"):
        return release_line.controls(slot == passing.drill.slot, tick, frame)
    me = frame.me
    x, y, z = frame.ball
    vx, vy, vz = frame.velocity
    speed = hypot(*me.vel[:2])
    if variant % 3 == 2:
        # Also try the original ground reception when a lofted release
        # would leave the passing lane open too long.
        if slot == passing.drill.slot:
            return pass_controls(passing.drill, True, tick, 0, frame)
        c, s = cos(me.yaw), sin(me.yaw)
        gap = (me.pos[0] - x)*c + (me.pos[1] - y)*s
        closing = (vx - me.vel[0])*c + (vy - me.vel[1])*s
        run = passing.released and (gap <= 0 or closing > 300 and gap < .45*closing)
        return Controls(float(run))
    # Vary the pace, catching height and run-up on separate verified trials.
    pace, height, offset = ((1090, 125, 95), (1200, 110, 130))[variant % 3]
    if slot == passing.drill.slot:
        if passing.released:
            return Controls(-1. if speed > 300 else 0.)
        # Aim through the projected contact into the outlet's lane. The
        # receiver can face either direction and may still be rolling.
        outlet = next((c for c in frame.others if c.id == passing.drill.receiver_id and not c.demolished), None)
        if outlet is None:
            return Controls()
        if release_line is not None:
            limit, steer = release_line
            return Controls(float(speed < limit), steer)
        gap = max(0., hypot(x - me.pos[0], y - me.pos[1]) - 140.)
        eta = gap / max(400., speed - hypot(vx, vy))
        px, py = x + vx * eta, y + vy * eta
        line = atan2(outlet.pos[1] - py, outlet.pos[0] - px)
        return Controls(float(speed < pace), _steer(me, px - offset*cos(line), py - offset*sin(line)))
    if not passing.released:
        return Controls()
    # A teammate checking back needs to reverse to match the incoming ball.
    # Accelerating toward the sender often sends it straight back to a rival.
    c, s = cos(me.yaw), sin(me.yaw)
    along = c*vx + s*vy
    direction = 1 if along > 0 else -1
    if passing.receiver is not None:
        # Track the ball's velocity and brake when it drops behind the car.
        # Coasting after reception can leave the ball rolling away untouched.
        tx = vx + 3.*(x-me.pos[0])
        ty = vy + 3.*(y-me.pos[1]-40.*me.direction)
        target = c*tx+s*ty
        turn = atan2(direction*(c*ty-s*tx), max(450., direction*target)) - .072*me.angular[2]
        throttle = (target-c*me.vel[0]-s*me.vel[1])/150.
        return Controls(max(-1., min(1., throttle)), direction*max(-1., min(1., turn/.16)))
    # A short pass can arrive before its descending height crossing. Move
    # with the pass instead of steering in place until the last frame.
    eta = ((me.pos[0]-x)*vx + (me.pos[1]-y)*vy) / max(1., vx*vx+vy*vy)
    if eta <= (.29, .35)[variant % 3]:
        turn = atan2(direction*(c*vy-s*vx), abs(along)) - .07*me.angular[2]
        return Controls(float(direction), direction*max(-1., min(1., turn/.15)))
    # Solve z + vz*t - 325*t^2 = height for the descending crossing. Leave
    # room to accelerate onto the pass rather than waiting underneath it.
    time = max(.04, (vz + max(0., vz*vz + 1300*(z - height))**.5) / 650)
    dx, dy = x + vx*time - me.pos[0], y + vy*time - me.pos[1]
    gap = direction * (c*dx + s*dy)
    turn = atan2(direction * (c*dy - s*dx), max(140., gap)) - .07 * me.angular[2]
    steer = direction * (int(turn > .07) - int(turn < -.07))
    return Controls(float(direction if gap > speed*time + 500*time*time else 0), steer)


def demonstration(name, frame0, rng, *, variant=0):
    """Propose controls for the simulator. Retain only physics-verified successes."""
    if name not in DEMOS:
        raise ValueError("Unknown tactical demonstration")
    option = variant % 3
    if name == "pass_play":
        return _pass_demonstration(frame0, option)
    if name == "air_bump":
        from academy_bump import intercept
        path = intercept(frame0, option)
        if path:
            return path
        # Release a glancing shot, then dip the nose to descend into the
        # goalkeeper's lane. A lateral offset also needs a yaw correction.
        side = frame0.me.direction if frame0.ball[0] > frame0.me.pos[0] else -frame0.me.direction
        if option == 1:
            start = rng.randint(3, 4)
            return [Controls(1., jump=start <= i < start + 2, boost=i < 16) for i in range(36)]
        goal = min((c for c in frame0.others if c.team != frame0.me.team),
                   key=lambda c: dist(c.pos, frame0.ball))
        # Delay the yaw pulse on a nearly straight run to the goalkeeper.
        aligned = abs(goal.pos[0] - frame0.me.pos[0]) < 10
        start, burn, yaw = (2, 14, 9 if aligned else 5) if not option else (2, 12, 4)
        return [Controls(1., pitch=-1. if i == start + 1 else 0.,
                         yaw=-side if i == start + yaw else 0.,
                         jump=start <= i < start + 3, boost=i < burn) for i in range(36)]
    jump = {"challenge": (7, 10), "backboard_clear": (3, 5), "squishy_save": (2, 3)}.get(name)
    start = rng.randint(*jump) if jump else -4
    # Try both a fast descent and a slower one. Timing depends on where
    # the approaching ball will meet the car, and only clean clears survive.
    descend_fast = name == "backboard_clear" and rng.random() < .7
    retreat = None
    def drive(frame):
        nonlocal retreat
        tick = round(frame.time * 15)
        me, d = frame.me, frame.me.direction
        x, y = frame.ball[:2]
        steer = 0.
        if name == "boost_steal":
            # A minimum burst beats the faster rival to the corner. Ease out
            # of the turn continuously to cross the actual centre of the pad.
            dx = (3072 if me.pos[0] > 0 else -3072) - me.pos[0]
            dy = d * 4096 - me.pos[1]
            c, s = cos(me.yaw), sin(me.yaw)
            error = atan2(c*dy - s*dx, c*dx + s*dy)
            steer = (error - .06*me.angular[2])/.15
            return Controls(1., max(-1., min(1., steer)), boost=tick < (2, 3, 0)[option])
        elif name == "small_pads":
            # Join the line from either side. A full-lock pulse followed by
            # a dead zone can hit the pad while missing its centre by 20 uu.
            bearing = atan2(me.pos[0]*d, (370., 350., 400.)[option])
            heading = remainder(me.yaw - d*pi/2, tau)
            steer = max(-1., min(1., (bearing - heading - .055*me.angular[2]) / .176))
        elif name == "low_boost_save":
            # Close the lateral gap before the shot reaches the box.
            steer = _steer(me, x, me.pos[1] + d * (220, 285, 325)[option])
        elif name in ("squishy_save", "backboard_clear"):
            # Steering toward the shot from the goal roof is reversed
            # relative to the same correction while descending the wall.
            if tick < 2:
                side = 1 if x > me.pos[0] else -1
                steer = side * d * (1 if name == "squishy_save" else -1)
        elif name == "corner_clear":
            steer = _steer(me, x, y - d * (140, 180, 210)[option])
        elif name == "challenge":
            steer = _steer(me, x, y)
        elif name == "fake_challenge":
            # Close the lateral gap while selling the challenge. Brake into a
            # retreat, then power the jump through the opponent's heavy touch.
            if retreat is None and (y - me.pos[1])*d < 1240:
                retreat = tick
            age = tick - retreat if retreat is not None else -1
            if age < 3:
                steer = _steer(me, x, me.pos[1] + d * (280, 315, 245)[option])
            return Controls(-1. if 0 <= age < 5 else 1., steer, jump=5 <= age < 8, boost=age >= 5)
        boost = (descend_fast and tick < 8
                 or name == "corner_clear" and tick >= 7)
        return Controls(1., steer, jump=start <= tick < start + 3, boost=boost)
    return [drive] * (70 if name == "small_pads" else 36)


def _pass_demonstration(initial, option):
    """Lead a moving partner, or read the rebound from a solo wall pass."""
    bank = len(initial.others) == 1
    if not bank:
        # The outlet starts near the ball. A covering teammate can move
        # closer later and must not replace the intended receiver mid-run.
        receiver_id = min((c for c in initial.others if c.team == initial.me.team),
                          key=lambda c: dist(c.pos, initial.ball)).id
    release = None
    def drive(frame):
        nonlocal release
        me = frame.me
        x, y = frame.ball[:2]
        if release is None and frame.touched:
            release = frame.time
        if not bank:
            if release is not None:
                return Controls()
            mate = next((c for c in frame.others if c.id == receiver_id and not c.demolished), None)
            if mate is None:
                return Controls()
            lateral = mate.pos[0] + .85 * mate.vel[0] - x
            cut = max(-1., min(1., lateral / 175)) * (120, 105, 130)[option]
            return Controls(1., _steer(me, x - cut, y + 30 * me.direction))
        if release is None:
            return Controls(1., _steer(me, x, y))
        # A nearby side wall pops the ball up the curve. For deeper
        # releases wait to accelerate so the car cannot overrun its own pass.
        gap = 4096 - abs(initial.ball[0])
        delay = max(0, round((gap - 560) / 32))
        jump = (9 if gap < 475 else 4 + delay) + (0, 1, -1)[option]
        age = round((frame.time - release) * 15)
        return Controls(1., jump=jump <= age < jump + 3, boost=age >= delay)
    return [drive] * 48


def _pickup(arena, car, boost_pad, data):
    data.add((car.id, boost_pad.is_big, *boost_pad.get_pos().as_tuple()[:2]))


def _bump(arena, bumper, victim, is_demo, data):
    data.add((bumper.id, victim.id))


def _on_target(frame, d):
    vx, vy, vz = frame.velocity
    x, y, z = frame.ball
    if vy * d < 550:
        return False
    time = (5120 - d * y) / (vy * d)
    return (0 <= time < 2 and abs(x + vx * time) < 800
            and z + time * (vz - 325 * time) < 550)


class Drill:
    def __init__(self, slot, skill, level, size):
        self.slot, self.rival = slot, slot ^ 1
        self.skill, self.level, self.size = skill, level, size
        self.pickups, self.bumps = set(), set()
        self.clean_route = True
        self.collected = 0
        self.success = self.failed = False
        self.progress = 0.
        self.receiver_id = None
        self.first = self.other = self.cue = None
        self.rebound = self.retreated = self.launched = False
        self.braked = self.turned = False
        self.lined_up = False
        self.responded = set()
        self.hold_contest = False
        self.read_touch = self.reengaged = False
        self.collector = None
        self.received_at = self.received_ball = None
        self.pass_failure = ""

    def override(self, sim, controls, tick):
        if self.success or self.failed:
            return
        # In Academy a 50/50 can span several decisions. Don't switch
        # the attacker to an unrelated driving policy between contacts.
        contest = self.hold_contest and self.other is not None and tick/15-self.other < .2
        if self.collector is not None:
            # Start an upfield run when the ball is released. Match pace and
            # cushion the ball, then stay with it through the control window.
            receiver = sim.frame(self.collector)
            command = Controls(.05)
            if self.first is not None and self.received_at is None:
                gap = dist(receiver.me.pos[:2], receiver.ball[:2])
                closing = dist(receiver.me.vel[:2], receiver.velocity[:2])
                eta = max(0., gap-135.) / max(1., closing)
                height = receiver.ball[2]+eta*(receiver.velocity[2]-325.*eta)
                run = hypot(*receiver.me.vel[:2]) < 810.
                command = Controls(1. if run else .10, boost=run, jump=eta < .30 and height > 130.)
            controls[self.collector] = command
        elif self.skill in ("challenge", "boost_steal") and (self.other is None or contest):
            controls[self.rival] = Controls(1., boost=self.level > .6)
        elif self.skill == "fake_challenge" and self.other is None:
            # Commit the attacker to a heavy touch when the defender closes.
            frame = sim.frame(self.slot)
            me = frame.me
            if (self.cue is None and 620 < (frame.ball[1] - me.pos[1]) * me.direction < 1240
                    and abs(me.pos[0] - frame.ball[0]) < 240 and me.vel[1] * me.direction > 800):
                self.cue = frame.time
            controls[self.rival] = (Controls(1., boost=True) if self.cue is not None else Controls(.17))
        elif self.skill == "air_bump" and not self.bumps:
            # A goalkeeper holding the shot line until the challenge.
            controls[self.rival] = Controls()

    def _pads(self, me, rival, after):
        if self.skill == "boost_steal":
            px, py = self.pad
            if (me.id, True, px, py) in self.pickups:
                distance = hypot(rival.pos[0] - px, rival.pos[1] - py)
                approaching = ((px - rival.pos[0]) * rival.vel[0]
                               + (py - rival.pos[1]) * rival.vel[1]) > 0
                # Race through the pad with usable momentum. A rival
                # knocking us onto it or a backwards skid isn't a clean run.
                moving = cos(me.yaw) * me.vel[0] + sin(me.yaw) * me.vel[1]
                if (self.turned and distance < 1150 and approaching and not rival.demolished
                        and moving > 950 and not any(victim == me.id for _, victim in self.bumps)):
                    return 1.
                self.failed = True
            if (rival.id, True, px, py) in self.pickups or after.time > 2.:
                self.failed = True
            return 0.
        # Check each native pickup as it happens. A shove or a drift onto
        # the first pad cannot be repaired by steering after the fact.
        pads = {y * me.direction for who, big, x, y in self.pickups if who == me.id and not big and x == 0.}
        if (any(big and who == me.id for who, big, _, _ in self.pickups)
                or any(victim == me.id for _, victim in self.bumps)):
            self.failed = True
            return 0.
        waypoint = self.route[self.collected]
        if waypoint in pads:
            if not self.turned or not me.grounded or me.vel[1] * me.direction <= 0:
                self.clean_route = False
                self.failed = True
                return 0.
            self.collected += 1
        elif me.pos[1] * me.direction > waypoint + 180 or any(p in pads for p in self.route[self.collected+1:]):
            self.failed = True
            return 0.
        if self.collected < len(self.route):
            return .10 * self.collected
        if me.vel[1] * me.direction > 600 and me.boost >= len(self.route) * 8:
            return 1.
        self.failed = True
        return 0.

    def _missed_pass(self, reason):
        self.failed = True
        self.pass_failure = reason
        return 0.

    def _receive(self, after, hits):
        """Observe the real play after the named runner meets the pass."""
        receiver = next((c for c in after.others if c.id == self.receiver_id), None)
        if receiver is None or receiver.demolished:
            return self._missed_pass("The receiver was unavailable.")
        if after.touched or hits - self.receivers:
            return self._missed_pass("Another car took the ball before the receiver had control.")
        if after.velocity[1]*after.me.direction < 200.:
            return self._missed_pass("The reception sent the ball backward or slowed it below 200 uu/s upfield.")
        if dist(after.ball, receiver.pos) > 400. or dist(receiver.vel, after.velocity) > 800.:
            return self._missed_pass("The ball got more than 400 uu away or moved over 800 uu/s relative to the receiver.")
        if after.time - self.received_at + 1.e-6 < 4./15:
            return .55
        if (after.ball[1]-self.received_ball[1])*after.me.direction < 80.:
            return self._missed_pass("The receiver gained less than 80 uu upfield after the catch.")
        return 1.

    def _pass(self, before, after, hits, command):
        # A partner must be in the lane at release and make the next touch.
        # In solo practice bank a self-pass off the side wall and play it again.
        me, d = after.me, after.me.direction
        if self.received_at is not None:
            return self._receive(after, hits)
        if self.first is None:
            if hits:
                return self._missed_pass("Another car got to the ball before a clean release.")
            if after.touched:
                if not self.turned or dist(before.velocity, after.velocity) < 520:
                    return self._missed_pass("The release needed a turn and a velocity change of at least 520 uu/s.")
                self.first, self.origin = after.time, after.ball
                self.release = command
                self.read_bank = False
                vx, vy = after.velocity[:2]
                self.receivers = set()
                for car in after.others:
                    if car.id != self.receiver_id or car.team != me.team or car.demolished:
                        continue
                    dx, dy = car.pos[0] - after.ball[0], car.pos[1] - after.ball[1]
                    if dx * vx + dy * vy > .70 * hypot(dx, dy) * hypot(vx, vy):
                        self.receivers.add(car.id)
                if hypot(vx, vy) < 760:
                    return self._missed_pass("The pass left the car below 760 uu/s.")
                if self.size > 1 and not self.receivers:
                    return self._missed_pass("The pass missed the intended teammate’s lane.")
                return .12
            return 0.
        age = after.time - self.first
        if age > 3.:
            return self._missed_pass("No clean second touch within 3 seconds.")
        if self.size == 1:
            if hits:
                return self._missed_pass("An opponent intercepted the self-pass.")
            # The second approach must involve a real adjustment after release.
            # An unchanged drive can otherwise bounce the ball back into the car.
            if not after.touched and before.me.grounded:
                self.read_bank |= ((command.boost != self.release.boost and before.me.boost > 0)
                                   or (not command.boost and abs(command.throttle - self.release.throttle) > .25)
                                   or (abs(command.steer - self.release.steer) > .25 and
                                       dist(before.me.vel, me.vel) > 40))
            # The curved lower side wall can redirect a bank upward
            # without reversing the horizontal velocity immediately.
            if (not after.touched and abs(before.ball[0]) > 3800
                    and before.ball[0] * before.velocity[0] > 0
                    and abs(before.velocity[0]) - abs(after.velocity[0]) > 350):
                self.rebound = True
            if after.touched:
                if self.rebound and self.read_bank and age > .30 and after.velocity[1] * d > 400:
                    return 1.
                return self._missed_pass("The retouch came too early, missed the wall or lacked upfield speed.")
            return .25 if self.rebound else 0.
        if after.touched:
            return self._missed_pass("Norm touched the ball again before the receiver.")
        if hits:
            if (len(hits) == 1 and hits <= self.receivers and age > .20
                    and dist(after.ball, self.origin) > 600):
                if hasattr(self, "outlet") and (not hits <= self.responded or d * after.velocity[1] < -250):
                    self.failed = True
                    return 0.
                if self.collector is not None:
                    self.received_at, self.received_ball = after.time, after.ball
                    return self._receive(after, hits)
                return 1.
            return self._missed_pass("Another car intercepted the pass." if hits - self.receivers else
                                     "The receiver touched too early or the pass traveled at most 600 uu.")
        return 0.

    def _aerial_bump(self, before, after, rival, hits):
        me, d = after.me, after.me.direction
        if hits:
            self.failed = True
        if self.first is None:
            if self.bumps:
                self.failed = True
            if (self.launched and after.touched and me.pos[2] > 150 and not me.grounded
                    and d * (after.velocity[1] - before.velocity[1]) > 350 and _on_target(after, d)):
                self.first = after.time
                return .15
            return .06 if self.launched and not me.grounded and me.pos[2] > 120 else 0.
        if self.other is None:
            if (me.id, rival.id) in self.bumps:
                # Require a contest in the shot lane, not contact after
                # the ball has already passed a stranded defender.
                if (not before.me.grounded and before.me.pos[2] > 55
                        and (before.ball[1] - rival.pos[1]) * d < 0
                        and abs(before.ball[0] - rival.pos[0]) < 275
                        and (rival.demolished or hypot(*rival.vel) > 300)
                        and after.time - self.first <= 1.5 and _on_target(before, d)):
                    self.other = after.time
                    return .30
                self.failed = True
        elif after.scores[me.team] and after.time - self.other < 1.6:
            return 1.
        return 0.

    def _defend(self, before, after, rival, hits, command):
        me, d = after.me, after.me.direction
        forward = d * after.velocity[1]
        if hits - {rival.id}:
            self.failed = True
        if rival.id in hits:
            self.other = after.time
        if self.skill == "challenge":
            if after.touched:
                self.first = after.time
            # Judge the deflection on the contested touch. A later rebound
            # or a turn after losing the contest cannot turn it into a win.
            if ((after.touched or rival.id in hits) and self.first and self.other
                    and abs(self.first - self.other) <= .20):
                if (self.turned and dist(me.pos, rival.pos) < 480 and forward > 300
                        and dist(me.pos, after.ball) < 390):
                    return 1.
                return .15
            if after.time > 2.:
                self.failed = True
            return 0.
        if self.skill == "fake_challenge":
            if self.read_touch and self.other is None and (command.jump or command.boost) and self.braked:
                self.failed = True
            if self.cue is not None and self.other is None:
                self.braked |= command.throttle < -.25 or command.handbrake
                self.retreated |= self.braked and me.vel[1] * d < 120
            if self.read_touch and self.retreated:
                # On the decision that produces the attacker's touch Norm
                # cannot yet have seen it. Do not reward an early dive.
                pressing = command.jump or command.boost or command.throttle > .25
                if self.other is None or self.other >= after.time:
                    if pressing:
                        self.failed = True
                elif d*before.velocity[1] < -600 and pressing and d*me.vel[1] > 120:
                    self.reengaged = True
            if after.touched:
                if (self.retreated and self.other and self.cue < self.other < after.time - .13
                        and (not self.read_touch or self.reengaged)
                        and d * before.velocity[1] < -600 and forward > 400):
                    return 1.
                self.failed = True
            return .20 if self.retreated and self.other else 0.
        if self.other:
            self.failed = True
        if self.skill in ("squishy_save", "backboard_clear") and not self.launched:
            # The launch must intercept an off-axis shot. A jump from the
            # spawn or just falling through the shot line cannot qualify.
            if (before.me.grounded and abs(command.steer) > .2
                    and (before.ball[0] - before.me.pos[0]) * me.vel[0] > 0 and abs(me.vel[0]) > 80):
                self.lined_up = True
            if not self.lined_up:
                return 0.
        if self.skill == "squishy_save":
            # Practice the exit from the inside goal ceiling. A passive
            # fall without launching from the inverted roof does not count.
            if (command.jump and before.me.pos[1] * d < -5120 and before.me.pos[2] > 580
                    and cos(before.me.roll) < -.75 and before.me.grounded and not me.grounded
                    and me.vel[2] < -190):
                self.launched = True
            if not self.launched:
                return 0.
        if self.skill == "backboard_clear":
            # Jump off the backboard while the shot is approaching. A ball
            # rebounding from the wall into a sliding car isn't a clearance.
            if (command.jump and before.me.grounded and not me.grounded
                    and before.me.pos[1] * d < -5060 and before.me.pos[2] > 750
                    and before.ball[1] * d < -4490 and me.vel[1] * d > 200):
                self.launched = True
            if not self.launched or d * before.velocity[1] >= 0:
                return 0.
        if self.skill == "low_boost_save" and any(p[0] == me.id for p in self.pickups):
            self.failed = True
        if self.skill == "corner_clear" and self.first is not None:
            # Verify the ball actually escaped up the same wing. A hard hit
            # that bounces straight into the box isn't a successful clear.
            if (after.touched or self.origin[0] * after.ball[0] <= 0 or abs(after.ball[0]) < 1600
                    or forward < 250):
                self.failed = True
            if after.time - self.first >= .33:
                moving = cos(me.yaw) * me.vel[0] + sin(me.yaw) * me.vel[1]
                if (after.ball[1] - self.origin[1]) * d > 220 and moving > 300 and abs(me.angular[2]) < 3.:
                    return 1.
                self.failed = True
            return .25
        if after.touched:
            x, y, z = before.ball
            if self.skill == "corner_clear":
                # Require a directed strike, not the rear of a spinning car
                # clipping a shot that then happens to roll up the wall.
                dx, dy = x - before.me.pos[0], y - before.me.pos[1]
                aim = cos(before.me.yaw) * dx + sin(before.me.yaw) * dy
                exit_x = after.ball[0] + .7 * after.velocity[0]
                if (self.turned and abs(x) > 2500 and y * d < -3400 and forward > 850
                        and aim > .45 * hypot(dx, dy) and abs(exit_x) > 1600 and exit_x * x > 0):
                    self.first, self.origin = after.time, after.ball
                    return .25
                self.failed = True
            elif self.skill == "backboard_clear":
                if y * d < -4660 and z > 680 and me.pos[2] > 520 and forward > 700:
                    return 1.
            elif self.skill == "low_boost_save":
                dx, dy = x - before.me.pos[0], y - before.me.pos[1]
                aim = cos(before.me.yaw) * dx + sin(before.me.yaw) * dy
                if self.turned and abs(aim) > .4 * hypot(dx, dy) and _on_target(before, -d) and forward > 400:
                    return 1.
                self.failed = True
            elif self.launched and _on_target(before, -d) and forward > 400:
                return 1.
        return .12 if self.launched else 0.

    def step(self, sim, before, after, command, done):
        if self.success or self.failed:
            return 0., self.success
        me, rival = after.me, sim.frame(self.rival).me
        if before.me.grounded and abs(command.steer) > .2 and abs(me.angular[2]) > .2:
            if self.skill != "small_pads" or (before.me.pos[0] * me.direction * command.steer > 0
                                             and command.steer * me.angular[2] > 0):
                self.turned = True
        if self.skill == "air_bump" and command.jump and before.me.grounded and not me.grounded:
            self.launched = True
        if me.demolished or after.scores[1 - me.team]:
            self.failed = True
        if self.skill in ("boost_steal", "small_pads"):
            value = self._pads(me, rival, after)
        else:
            hits = {car.id for i, car in enumerate(sim._cars) if i != self.slot and sim.frame(i).touched}
            if self.skill == "pass_play":
                value = self._pass(before, after, hits, command)
            elif self.skill == "air_bump":
                value = self._aerial_bump(before, after, rival, hits)
            else:
                value = self._defend(before, after, rival, hits, command)
        self.success = not self.failed and value >= 1.
        if done or self.success or self.failed:
            if self.skill in ("boost_steal", "small_pads", "low_boost_save"):
                sim._arena.set_boost_pickup_callback(None)
            if self.skill in ("air_bump", "boost_steal", "small_pads"):
                sim._arena.set_car_bump_callback(None)
            if not self.success:
                self.failed = True
                return -max(.18, self.progress + .05), False
        previous = self.progress
        self.progress = 1.10 if self.success else max(previous, value)
        return self.progress - previous, self.success


def _team_start(sim, drill, rng, *, academy=False):
    """A pass, a moving outlet and (in standard) a third player covering."""
    u, level = rng.uniform, drill.level
    slot, size = drill.slot, drill.size
    d, side = (1 if slot % 2 == 0 else -1), rng.choice((-1, 1))
    # Academy practices a breakout. Keep enough field ahead of the
    # runner to finish a controlled carry before reaching the goalmouth.
    x = u(-1250, 1250) if academy else u(-1400, 1400)
    y = d * (u(-2320, -1490) if academy else u(-1100, 1100))
    # Give the passer time to turn onto the passing line. A head-on spawn
    # used to send a pass into a parked teammate without a single command.
    angle = d * (pi / 2 - side * u(0, .83) * level)
    dx, dy = cos(angle), sin(angle)
    gap = u(650, 750) + 310 * level
    lead = u(880, 1030) + 400 * level if academy else u(900, 1080) + 510 * level
    drift = u(-150, 150) * level
    speed = u(0, 280) * level
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y, rs.RLConst.BALL_REST_Z),
                                           vel=rs.Vec(speed * dx, speed * dy, 0)))
    receiver = rng.choice([i for i in range(slot % 2, 2 * size, 2) if i != slot])
    # With limited boost, vary who has to conserve momentum or plan a pad.
    drill.low_boost = rng.random() < .08 + .47 * level
    low = rng.choice((slot, receiver)) if drill.low_boost else None
    aim_error = side * u(.28, .34) * (1 + .65 * level)
    entry = u(480, 660)
    sim._cars[slot].set_state(_car(x - gap * dx, y - gap * dy, 17, angle + aim_error,
                                   entry, u(0, 16) if low == slot else u(32, 85)))
    # Mix runs upfield with checking back toward the passer. A receiver
    # arriving head-on must slow down to avoid returning the ball to a rival.
    spread = .54 if academy else .85
    receive_angle = angle + u(-spread, spread) * level
    if level > 0 and rng.random() < .4:
        receive_angle += side * u(.92 if academy else .78, 1.) * pi
    sim._cars[receiver].set_state(_car(x + lead * dx - dy * drift, y + lead * dy + dx * drift,
                                       17, receive_angle, u(160, 620 if academy else 755) * level,
                                       u(0, 16) if low == receiver else u(32, 85)))
    drill.outlet = receiver
    # Similar approaches can represent a real intercept or a defender
    # turning away. Every car is free to change its plan after the reset.
    approach = (rng.choice(("cross", "cross", "chase", "turn"))
                if rng.random() < .06 + .89 * level else "deep")
    drill.pressured = approach in ("cross", "chase")
    if approach == "deep":
        rx, ry = -side * u(1500, 2100), d * (u(3500, 4210) if academy else u(2650, 3050))
        heading, pace = atan2(y - ry, x - rx), u(200, 570)
        if academy:
            heading += pi
    elif approach == "chase":
        rx, ry = x - side * u(480, 850), y - d * u(1120, 1470)
        heading, pace = atan2(y - ry, x - rx), u(1300, 1820)
    else:
        rx, ry = x - side * u(950, 1680), y + d * u(390, 1050)
        heading = atan2(y + .55 * lead * dy - ry, x + .55 * lead * dx - rx)
        heading += pi if approach == "turn" else 0.
        pace = u(820, 1310) + 230 * level
    if academy and drill.pressured:
        # Cross the release point, not the middle of the receiving lane.
        # A clean turn beats the press. A delayed pass is still vulnerable.
        # Meet the moving ball from the side. A shallower approach can
        # recover onto the runner sooner if the receiver fumbles.
        along = .55 if approach == "cross" else .41
        across = side*d*(1.-along*along)**.5
        cap = rs.RLConst.CAR_MAX_SPEED
        eta = (gap-140.) / (900.+130.*level-speed) + .18
        # Slow entrants need additional time to accelerate during the turn.
        # With a nearly stationary ball contact also occurs at a lower pace.
        eta += max(0., 615.-entry)/1050. + max(0., 145.-speed)/2900.
        distance = cap*eta - (cap-pace)**2 / 2800. + 100.
        tx, ty = x+speed*dx*(eta-.15), y+speed*dy*(eta-.15)
        rx = tx + distance*(dx*along-dy*across)
        ry = ty + distance*(dy*along+dx*across)
        rx = max(-3790., min(3790., rx))
        heading = atan2(ty-ry, tx-rx)
    sim._cars[drill.rival].set_state(_car(rx, ry, 17, heading, pace, u(18, 74)))
    other = 0
    # Preserve the neutral defenders' rotating starts. Extra randomization
    # must not convert every covering player into a second immediate press.
    if academy:
        drill.breakout = True
    for i, car in enumerate(sim._cars):
        if i in (slot, drill.rival, receiver):
            continue
        if i % 2 == slot % 2:
            # Cover either centrally or wider on the opposite wing.
            cx = rng.choice((u(-650, 650), -side * u(1350, 2200)))
            cy = -d * (u(3950, 4450) if academy else u(3200, 3900))
        elif other == 0:
            cx, cy = u(-1350, 1350), d * (u(4050, 4570) if academy else u(3800, 4500))
            other += 1
        else:
            cx, cy = side * u(2550, 3150), d * (u(2950, 3570) if academy else u(1850, 3000))
        heading = atan2(y-cy, x-cx)
        if academy and i % 2 != slot % 2:
            heading += pi
        car.set_state(_car(cx, cy, 17, heading, u(260, 900), u(10, 75)))
    sim._observe()


def _small_pad_start(sim, drill, rng, d, side):
    # Rotate between the back and midfield routes. The next two or three
    # centre pads are always the assignment, with no free initial pickup.
    u, level = rng.uniform, drill.level
    first = -2816 if rng.random() >= .5 else -1024
    px = side * (u(240, 330) + level*u(50, 135))
    py = d * (first - u(840, 1080))
    yaw = d*pi/2 - d*side*u(-.04, .045)*level
    sim._cars[drill.slot].set_state(_car(px, py, 17, yaw, u(680, 840), 6))
    small = (pad.get_pos() for pad in sim._arena.get_boost_pads() if not pad.is_big)
    center = sorted(d*p.y for p in small if p.x == 0 and d*p.y > d*py)
    drill.route = center[:3 if level > .5 else 2]

    # Keep active play on a wing. Having a rival take the assigned pad
    # before the learner can get there turns route training into a lottery.
    x, y = side*u(3000, 3560), d*u(-360, 360)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y, rs.RLConst.BALL_REST_Z)))
    lanes = iter(range(3)), iter(range(3))
    for i, car in enumerate(sim._cars):
        if i == drill.slot:
            continue
        lane = next(lanes[i % 2])
        cx = side * ((1300, 2230, 3050)[lane] + u(-120, 120))
        cy = (1 if i % 2 else -1) * ((2750, 3140, 3500)[lane] + u(-125, 125))
        car.set_state(_car(cx, cy, 17, atan2(y-cy, x-cx), u(200, 700), 45))
    sim._observe()


def reset(sim, size, slot, skill, rng, level, *, joint=False, academy=False):
    if (type(size) is not int or size not in (1, 2, 3) or len(sim._cars) != 2 * size
            or type(slot) is not int or not 0 <= slot < 2 * size
            or skill not in SKILLS or not 0 <= level <= 1
            or (joint and (size == 1 or skill != "pass_play"))):
        raise ValueError("Invalid tactical drill")
    sim._begin(False)
    drill = Drill(slot, skill, level, size)
    if joint:
        _team_start(sim, drill, rng, academy=academy)
        drill.receiver_id = sim.frame(drill.outlet).me.id
        return drill
    d, side = (1 if slot % 2 == 0 else -1), rng.choice((-1, 1))
    yaw, shift = d * pi / 2, side * rng.uniform(120, 420) * level
    # The default trajectory misses the target, even on introductory starts.
    lateral = side * 208 + .55 * shift
    x, y, z = rng.uniform(-500, 500), d * rng.uniform(-400, 400), rs.RLConst.BALL_REST_Z
    vx = vy = vz = 0.
    rival = _car(side * 1400, d * 2050, 17, -yaw, 520 + 400 * level, 50)
    receiver = None
    if skill in ("boost_steal", "small_pads", "low_boost_save"):
        sim._arena.set_boost_pickup_callback(_pickup, drill.pickups)
    if skill in ("air_bump", "boost_steal", "small_pads"):
        sim._arena.set_car_bump_callback(_bump, drill.bumps)
    if skill == "boost_steal":
        px, py = drill.pad = side * 3072, d * 4096
        learner = _car(px - side * rng.uniform(560 + 70 * level, 675), py - d * 1100, 17, yaw, 970, 15)
        rival = _car(px - side * (1630 - 250 * level), py, 17, 0 if side > 0 else pi, 620, 5)
        x, y = side * 1650, d * 3650
    elif skill == "small_pads":
        _small_pad_start(sim, drill, rng, d, side)
        return drill
    elif skill in ("challenge", "fake_challenge"):
        bait = skill == "fake_challenge"
        drill.hold_contest = academy and not bait
        drill.read_touch = academy and bait
        if drill.read_touch:
            # Face a moving possession. Account for travel during the sell
            # and vary when the attacker reaches the ball on either flank.
            pace = rng.uniform(310, 380+80*level)
            vy = -d*pace
            learner_gap = 1640 + pace*.7 + rng.uniform(-120, 65)
            rival_gap = 1160 - pace*.9 + rng.uniform(-65, 125)
        else:
            learner_gap = 1640 if bait else 1020
            rival_gap = 1160 if bait else 960 + 100 * level
        learner = _car(x + (shift * .5 if bait else lateral + 40 * side),
                       y - d * learner_gap, 17, yaw, 880, 60)
        rival = _car(x, y + d * rival_gap, 17, -yaw,
                     520 + 240 * level if bait else 840, 60)
    elif skill == "corner_clear":
        x, y = side * rng.uniform(2720, 3050), -d * 3760
        vy = -d * (160 + 510 * level)
        # Fast returns reach the bumper before the defender can unwind
        # the turn and face upfield. Keep the strike deep in the corner.
        if academy:
            y += d * 170 * level
        learner = _car(x - side * rng.uniform(400 - 60 * level, 445), -d * 4780, 17, yaw, 620, 45)
    elif skill == "backboard_clear":
        x, y, z = side * rng.uniform(340, 900), -d * 4330, 1030 + level * 110
        vy = -d * (1250 + 370 * level)
        line = rng.choice((-1, 1)) * rng.uniform(115, 145 + 25 * level)
        if academy:
            # Faster centers must start farther out. Otherwise the ball
            # can ricochet before the defender can descend to clear it.
            flight = rng.uniform(.548, .589)
            y = -d * 5025 - vy * flight
            if side * line < 0:
                # A player approaching from the post needs to get across
                # the shot in time to hit it back up that same wing.
                # Leave a lateral gap even at the projected wall crossing.
                vx = side * min(rng.uniform(132, 175), (abs(line)-42)/flight)
        learner = _car(x - line, -d * 5103, 1570 + level * 120, yaw, 590, 70, pitch=-pi / 2)
    elif skill in ("low_boost_save", "squishy_save"):
        x = side * (rng.uniform(455, 665) if skill == "low_boost_save" else rng.uniform(260, 520))
        if skill == "low_boost_save":
            y, vy = -d * rng.uniform(1650, 1810), -d * (1630 + 780 * level)
            vz = 280 * level
            gap = rng.uniform(355, 425)
            if academy:
                # A central pad lies directly in front of the goal. Keep
                # the same run across goal but leave a lane beside the pad.
                x = side * (gap + 190. + (abs(x)-455.)*.67)
                y += d * 440. * max(0., level-.5)
            learner = _car(x - side * gap, -d * 4650, 17, yaw + d * side * .16,
                           250, rng.uniform(0, 9))
        else:
            y, vy, z, vz = -d * 3840, -d * (1650 + 440 * level), 420, 90
            line = rng.choice((-1, 1)) * rng.uniform(105, 160 + 32 * level)
            learner = _car(x - line, -d * 5670, 625, yaw, 1100, 50, roll=pi)
    elif skill == "air_bump":
        # A glancing touch can send the ball past the goalkeeper while
        # the attacking car continues into the defender's lane.
        x, y, z, vy, vz = -side * rng.uniform(200, 340), d * 3500, 300, d * 600, 300
        learner = _car(x - side * 65 - shift * .2, y - d * (950 + 100 * level), 17, yaw, 800, 85)
        rival = _car(x - side * 65, d * 4800, 17, -yaw, 0, 35)
    elif size == 1:
        x = side * (3800 - 550 * level)
        angle = atan2(d, side * 1.1)
        if academy:
            # A full passing lane's lateral spread can start the car
            # beyond the bank angle. Vary the approach on the inside.
            shift *= .12
        learner = _car(x - 650 * cos(angle) + shift, y - 650 * sin(angle), 17,
                       angle + .28 * d * side, 720, 85)
    else:
        learner = _car(x, y - d * 730, 17, yaw + side * (.32 + .23 * level), 640, 70)
        receiver = (slot + 2) % (size * 2)
        if academy:
            drill.collector = receiver
            # Vary the lane and the run independently. The teammate starts
            # nearer than the 600 uu minimum and must run onto a lead pass.
            lane = side * rng.uniform(.04, .15 + .10*level)
            run = lane + rng.uniform(-1., 1.)*(.05 + .13*level)
            gap = rng.uniform(515., 540.)
            target = _car(x + gap*sin(lane), y + d*gap*cos(lane), 17,
                          atan2(d*cos(run), sin(run)), rng.uniform(82., 100.), 40)
        else:
            target = _car(x + shift, y + d * 1390, 17, yaw, 240, 40)
        sim._cars[receiver].set_state(target)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y, z), vel=rs.Vec(vx, vy, vz)))
    sim._cars[slot].set_state(learner)
    sim._cars[drill.rival].set_state(rival)
    lanes = [iter((side, -side)), iter((-side, side))]
    for i, car in enumerate(sim._cars):
        if i in (slot, drill.rival, receiver):
            continue
        ally = i % 2 == slot % 2
        cx = next(lanes[i % 2]) * rng.uniform(1450, 1900)
        cy = d * (-1 if ally else 1) * rng.uniform(2990, 3400)
        if academy and skill == "low_boost_save" and ally:
            # A teammate in the incoming shot lane can reach the ball
            # before the low-reserve goalkeeper has time to intervene.
            cx += 1150 if cx > 0 else -1150
        car.set_state(_car(cx, cy, 17, atan2(y - cy, x - cx), 380 + 360 * level, 55))
    sim._observe()
    if receiver is not None:
        drill.receiver_id = sim.frame(receiver).me.id
    return drill
