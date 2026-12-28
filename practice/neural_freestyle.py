"""Optional trick practice. Partial movements pay once and never count as completions."""
from math import atan2, ceil, cos, dist, hypot, pi, remainder, sin, tau

import RocketSim as rs

from arena import Controls
from neural_air import _on_target, _rebounded, _run_up, controlled_exit, wheel_aim
from neural_trials import _car


SKILLS = ("pancake", "shuffle", "horse_dash", "ceiling_musty_double", "hel_jump",
          "turtle", "sonic_flip", "two_wheel_drift", "stall", "pogo", "lix_jump")
STAGED = ("shuffle", "horse_dash", "hel_jump", "lix_jump", "ceiling_musty_double", "sonic_flip")
DEMOS = ("stall", "pancake", "pogo", "two_wheel_drift", "turtle", *STAGED)


def reset(sim, size, slot, skill, rng, level, *, academy=False):
    if (size not in (1, 2, 3) or len(sim._cars) != 2 * size or not 0 <= slot < size * 2
            or skill not in SKILLS or not 0 <= level <= 1):
        raise ValueError("Invalid freestyle drill")
    if academy and skill == "lix_jump" and sim._arena.tick_count == 0:
        # A new pitch's first suspension impulse differs from any later
        # wall launch. Warm it before the reset, outside the timed drill.
        sim._arena.step(1)
        sim.fresh_cars()
    sim._begin(False)
    d, side = (1 if slot % 2 == 0 else -1), rng.choice((-1, 1))
    u = rng.uniform
    x, y = u(-500, 500), u(-2100, -1250)
    yaw = d * pi / 2 + u(-.2, .2) * level
    learner = _car(x, d * y, 17, yaw, 750 + u(-230, 230) * level, 100)
    ball, motion = (x, d * (y + 3550), 100), (0, d * 300, 0)
    # The first fifth covers the clean approach used for verified examples.
    spread = max(0., (level - .2) / .8)
    if academy and skill == "ceiling_musty_double":
        # Set up a descending or rising feed for the instant the backflip
        # reaches the ball. Independent random heights and gaps previously
        # put the feed outside the car's reach during that narrow window.
        # Vary the time on the ceiling as well as both speeds and the lane.
        delay = rng.randrange(1 + round(level * 2))
        wait = delay / 15
        speed = 1700 + u(-1, 1) * (12 + 18*level)
        pace = 220 + u(-1, 1) * (18 + 27*level)
        vz = u(-1, 1) * (18 + 22*level)
        # Leave a longer return for a faster launch. Account for car
        # travel before releasing the wheels and gravity on the feed.
        y = (u(1650, 1790) - 3*(speed-1700) + 1.6*(pace-220) - 1.4*vz - speed*wait)
        learner = _car(x, d * y, 2031, d * pi/2, speed, 100, roll=pi)
        # About 0.7 s from launch to nose contact. The wheels lose height
        # each tick on the ceiling, lowering the subsequent dodge arc.
        gap = 1160 + .705*(speed-pace-1480) + wait*(speed-pace) + 1.4*delay
        height = 1805 - 19.5*delay + 325*wait*(1.4+wait) - vz*(.7+wait)
        ball, motion = (x, d * (y + gap), height), (0, d * pace, vz)
    elif skill == "ceiling_musty_double":
        # A faster run-up and a high target leave room for the backflip
        # before contact, then a real rebound above the opponent's crossbar.
        # With this much room behind the first touch, coasting after the
        # flip misses the rebound. Boost has to set up the second impact.
        y = u(1855, 1890) - 700 * spread
        learner = _car(x, d * y, 2031, d * pi / 2 + u(-.07, .07) * spread,
                       1700 + u(-90, 90) * spread, 100, roll=pi)
        ball = (x, d * (y + 1160 + u(-90, 90) * spread), u(1804, 1806) + u(-85, 65) * spread)
        motion = (0, d * (220 + u(-80, 80) * spread), 0)
    elif skill == "shuffle" and academy:
        # Enter the rounded seam with enough upward momentum to reach
        # both wheel transfers. Start a faster lateral run farther infield
        # so it reaches the same part of the curve about 0.1 s later.
        vx = 745 + u(-35, 35)*level
        cx = 3840 - .1*(vx-710) + u(-3, 3)*level
        learner = _car(side*cx, d*y, 1982 + u(-1, 1)*level,
                       d*pi/2 + side*d*(.14 + u(-.015, .015)*level), 0, 100,
                       pitch=.226 + u(-.007, .007)*level,
                       roll=pi + side*d*(.27 + u(-.015, .015)*level), airborne=True)
        learner.vel = rs.Vec(side*vx, d*(1320 + u(-35, 35)*level), 326 + u(-10, 10)*level)
    elif skill == "shuffle":
        # Carry momentum through the curved ceiling transition. A flat
        # upside-down spawn falls away before the second weight transfer.
        learner = _car(side * (3840 + u(-55, 55) * spread), d * (-880 + spread * (y + 880)), 1980,
                       d * pi / 2 + side * d * (.14 + u(-.08, .08) * spread), 1300, 100,
                       pitch=.15, roll=pi + side * d * .6, airborne=True)
        learner.vel = rs.Vec(side * (600 + u(-180, 180) * spread), d * 1100, 400)
    elif skill == "pancake":
        # Wheels face the wall. No remaining jump until a genuine reset.
        learner = _car(side * (3730 - 230 * level), d * y, 810, yaw, 670, 90,
                       roll=side * d * (pi / 2 + 1.08 + u(0, .46) * level), airborne=True)
        learner.vel = rs.Vec(side * 555, d * 670, 50)
        ball, motion = (side * 3997, d * (y + 8), 810), (0, d * 650, 20)
    elif skill == "horse_dash":
        learner = _car(x, d * y, 17, d * pi / 2 + u(-.2, .2) * spread, 750 + u(-220, 220) * spread, 100)
    elif skill == "hel_jump":
        # The wheels must pop free with enough upward momentum for boost
        # to overcome gravity. Start slowly before varying entry speed.
        learner = _car(x, d * y, 17, d * pi / 2 + u(-.1, .1) * spread,
                       u(295, 315) + 330 * spread, 100)
    elif skill == "lix_jump" and academy:
        # Sample the transition as the front wheels clear the ramp. The
        # angular velocity from climbing the curve is essential to a wall
        # catch. A fast straight vertical start can only run to the ceiling.
        vy = round(u(160-24*level, 192+24*level))
        vz = round(u(1306-8*level, 1314+10*level))
        turn = side*d
        # The launch assumes the rear wheels still straddle the bend.
        # Above 293 uu the same pose starts past the suspension impulse
        # and the wall catch slides free. Vary the entry continuously
        # within the transition, widening both speed ranges with level.
        learner = _car(side*4081, d*round(y), u(287-level, 292+level),
                       d*pi/2+turn*.0492, 0, 80, pitch=1.43, roll=turn*1.62)
        learner.vel = rs.Vec(side*32, d*vy, vz)
        learner.ang_vel = rs.Vec(-d*.05, -side*1.23, turn*.35)
    elif skill == "lix_jump":
        # First rehearse the wall jump, side dodge and release together.
        # Later repetitions include driving up from the ground.
        if level < .2 or rng.random() > level:
            learner = _car(side * 4079, d * y, 330, d * pi / 2, 2270 - 384 * spread,
                           80, pitch=1.29 - .32 * spread, roll=side * d * pi / 2)
        else:
            learner = _car(side * (3410 - 530 * level), d * y, 17, atan2(d * .32, side), 2190, 80)
    elif skill == "turtle" and academy:
        # An impact hundreds of units before the ramp launches the ball
        # out of reach. Start from a moving, angled carry and vary the
        # approach while keeping the ball within one chase of the roof.
        cx = side*round(u(3340-70*level, 3420))
        cy = d*round(y)
        vx, vy = side*round(u(1340-60*level, 1440)), d*round(u(-75, 75)*level)
        learner = _car(cx, cy, 50, atan2(vy, vx), hypot(vx, vy), 100, roll=pi, airborne=True)
        learner.vel = rs.Vec(vx, vy, 0.)
        gap = round(u(183, 198)+15*level)
        cross = round(u(-24, 24)*level)
        ball = (cx+side*gap, cy+round(.19*cross+u(-6, 6)*level), 108)
        motion = (vx-side*round(u(158, 215)+85*level), vy-cross, 0)
    elif skill == "turtle":
        # Start close enough to practise the curved transition. Later
        # attempts add a longer carry, a crossing angle and lateral offset.
        wall = 3390 - 400 * spread
        learner = _car(side * wall, d * y, 50, atan2(.15 * d * spread, side), 1400 - 200 * spread, 100,
                       roll=pi, airborne=True)
        ball = (side * (wall + 190 + 70 * spread), d * (y + 40 * spread), 108)
        motion = (side * (1210 - 570 * spread), d * 140 * spread, 0)
    elif skill == "two_wheel_drift":
        # Slide across the loaded wheels, mirrored in the car's local frame
        # on both teams. The student has to countersteer to hold the edge.
        learner = _car(x, d * y, 31 + 9 * level, yaw, 1120, 100,
                       roll=side * (.4 + .24 * level), airborne=True)
        if academy:
            # Sample slip in the car's frame. An independent world-axis
            # velocity can cancel the skid when the entry yaw changes.
            pace = 1080 + u(-70, 70)*level
            slip = side*(610 - u(30, 125)*level)
            learner.vel = rs.Vec(pace*cos(yaw) - slip*sin(yaw), pace*sin(yaw) + slip*cos(yaw),
                                 -24 - 21*level)
        else:
            learner.vel = rs.Vec(-side * d * (610 - 270 * level), d * 1080, -24 - 21 * level)
    elif skill == "stall":
        learner = _car(x, d * y, 960, yaw, 700, 80, airborne=True, roll=side * level)
        learner.has_double_jumped = False
        learner.vel = rs.Vec(0, d * 700, -360)
    elif skill == "pogo":
        learner = _car(x, d * y, 610 + 420 * level, yaw, 600, 90,
                       pitch=-2.03 + u(-.32, .32) * level,
                       roll=side * (.9 + u(-.36, .36) * level), airborne=True)
        learner.vel = rs.Vec(0, d * 1130, -1795)
    elif skill == "sonic_flip":
        # A rolling approach leaves enough time for a real front flip,
        # landing, second takeoff and low dodge at the 15 Hz action rate.
        learner = _car(x, d * y, 17, d * pi / 2 + u(-.2, .2) * spread, 1380 - 260 * spread, 0)
        # Keep the approach clear of the parked ball during the second takeoff.
        ball, motion = (side * 2200, -d * 2000, 93), (0, 0, 0)
    feed = rs.BallState(pos=rs.Vec(*ball), vel=rs.Vec(*motion))
    if academy and skill == "pancake":
        # Short pins left just four control decisions to roll and brake.
        # Start earlier on the same flight. The wall pass, slip and
        # intercept must all survive this change of starting time.
        gap = abs(feed.pos.x - learner.pos.x)
        extra = ceil(6 - 15*(gap - 112.) / abs(learner.vel.x))
        if extra > 0:
            _run_up(learner, ticks=extra)
            _run_up(feed, ball=True, ticks=extra)
    sim._arena.ball.set_state(feed)
    for i, car in enumerate(sim._cars):
        if i == slot:
            car.set_state(learner)
        else:
            car.set_state(_car((-1 if i % 2 else 1) * 2700, 1700 + (i // 2) * 900, 17, -pi / 2, 0, 40))
    sim._observe()
    return _Trick(skill, slot, sim.frame(slot), academy=academy)


def prerequisite(name, frame0, rng):
    """Propose short setups. Each must pass the real drill's milestone check."""
    if name in STAGED:
        return demonstration(name, frame0, rng)
    raise ValueError("Unknown freestyle prerequisite")


def demonstration(name, frame0, rng, *, variant=0):
    shift = (0, -1, 1)[variant]
    if name == "hel_jump":
        # Tilt slightly before the low backward dodge, counterpitch on
        # partial wheel contact and lift on boost with the reset intact.
        lean = rng.choice((-1, 1))
        # Let the suspension settle for at least two decisions. At 15 Hz
        # a full brake sheds about 230 uu/s, a coast about 34. Ease back
        # into the throttle after braking to avoid drifting sideways on
        # the climb. Retries change entry speed, preserving the low dodge.
        speed = hypot(*frame0.me.vel[:2])
        goal = (346., 356., 336.)[variant]
        brake = speed > 535.
        lead = [Controls(throttle=-1. if brake else 0.)]
        speed -= 230. if brake else 33.
        coast = min(4, max(int(speed >= goal), round((speed-goal)/34.)))
        if coast:
            lead += [Controls()] * coast
            speed -= 34.*coast
        if coast < 4 and (not coast or speed < goal-4.):
            lead.append(Controls(throttle=max(.02, min(1., (goal-speed)/84.))))
        jump = [Controls(jump=i in (0, 16), roll=lean if i in (14, 15) else 0,
                         pitch=-1 if i in (0, 17, 18) else int(i in (15, 16, 19, 20)),
                         boost=i > 16) for i in range(55)]
        return lead + jump
    if name in ("lix_jump", "shuffle"):
        wall = frame0.me.direction * (1 if frame0.me.pos[0] > 0 else -1)
        if name == "shuffle":
            # Countersteer as the weight moves across the wheel pairs.
            return [Controls(throttle=1, roll=-lean, steer=lean, yaw=lean)
                    for lean in (wall, -wall) * 10]
        # Bank before the sideways dodge, then turn infield and boost
        # off the wall without spending the recovered flip.
        launch = [Controls(throttle=1, jump=i == 0, pitch=1, roll=wall, yaw=wall) for i in range(2)] + [
            Controls(jump=True, pitch=1, yaw=-wall),
            Controls(pitch=-1, steer=wall),
        ]
        if frame0.me.pos[2] > 100:
            return launch + [Controls(pitch=-1, steer=wall, roll=-wall, yaw=wall, boost=True)] * 22

        # Advanced starts are on the floor. Keep the jump until the car
        # has rounded the ramp and is climbing on the wall. The retries
        # turn into the wall sooner to reduce drift along it on the exit.
        height, turn = ((210, 0.), (310, .09), (310, .13))[variant]
        sequence = iter(launch + [Controls(roll=wall, boost=True)] * 28)
        launched = False

        def climb(frame):
            nonlocal launched
            m = frame.me
            launched |= m.grounded and abs(m.pos[0]) > 4060 and m.pos[2] > height and m.vel[2] > 180
            if launched:
                return next(sequence, Controls())
            return Controls(throttle=1, steer=-turn * wall, boost=variant == 1)

        return [climb] * 45
    if name == "horse_dash":
        # Land on the rear wheels, drive the nose down and use each
        # partial wheel lift after a reset to reverse the next dodge.
        return [Controls(throttle=1, jump=i in (0, 16, 20, 22),
                         pitch=-1 if i in (16, 22) else int(i < 4 or i == 20)) for i in range(26)]
    if name == "ceiling_musty_double":
        if frame0.velocity[2]:
            from academy_chain import ceiling_return
            return ceiling_return(frame0, variant)
        # Pitch forward while inverted. Dodge backward as the nose passes
        # vertical, then boost into the path of the return. Only the second
        # touch after a verified rebound can count as a successful shot.
        return [Controls(jump=i in (0, 1, 8+shift), pitch=int(i <= 8+shift), boost=i < 6 or 13 <= i < 17)
                for i in range(42)]
    if name == "sonic_flip":
        # Release jump before each dodge. Pitch up after the second
        # takeoff so the rear wheels reach the ground ahead of the nose.
        path = [Controls(throttle=1, jump=i in (7, 9, 26, 39),
                         pitch=-1 if i in (9, 39) else int(26 <= i <= 30)) for i in range(42)]
        heading = frame0.me.direction * pi / 2
        if abs(remainder(heading - frame0.me.yaw, tau)) > .001:
            # Preserve the straight dodge. Correct yaw during the run-up
            # and leave two decisions for the wheels to settle before lift.
            def align(frame):
                m = frame.me
                error = remainder(heading - m.yaw, tau) - .055 * m.angular[2]
                return Controls(throttle=1, steer=max(-1., min(1., error / .17)))

            path[:5] = [align] * 5
        return path
    if name == "two_wheel_drift":
        lean = 1 if frame0.me.roll > 0 else -1
        # Hold the edge for six decisions (0.4 s). Full opposite lock
        # then starts a new skid instead of aligning the exit with travel.
        trim = lean * (.125, .2, .3)[variant]
        return ([Controls(throttle=1, roll=lean, steer=-lean, yaw=-lean)] * 6
                + [Controls(throttle=1, roll=-lean, steer=trim, yaw=trim)] * 10)
    if name == "turtle":
        def follow_ramp(frame):
            return Controls(throttle=1, boost=True, pitch=-int(abs(frame.me.pos[0]) < 3750+80*shift))
        return [follow_ramp] * 24
    if name == "pogo":
        # Rotate the nose into the impact, check the spin and fly out.
        return [Controls(pitch=-1 if i < 2 or i >= 5 else int(i < 4), boost=i > 6+shift) for i in range(20)]
    if name == "pancake":
        trim = (.10, 0., -.10)[variant]
        return [lambda frame: wheel_aim(frame, wall=True, trim=trim)] * 18
    if name == "stall":
        # Both mirror inputs cancel torque. Pick one from the visible
        # bank so identical attitudes never teach contradictory axes.
        side = -1 if frame0.me.roll > 0 else 1
        return [Controls(jump=True, roll=side, yaw=-side)] + [Controls()] * 5
    raise ValueError("Unknown freestyle demonstration")


class _Trick:
    def __init__(self, name, slot, start, *, academy=False):
        self.name, self.slot, self.start = name, slot, start
        self.academy = academy
        self.paid = self.duration = 0.
        self.closed = self.jump = self.departed = self.rolled = self.bounced = False
        self.guided = False
        self.turn = self.burn = 0.
        self.dash = self.last_side = self.chain = 0
        self.milestone = 0
        self.flip = self.touch = -10.

    def _pay(self, progress, success=False):
        # Keep trick bonuses smaller than game objectives, even on completion.
        value = .6 if success else min(.45, progress)
        amount = max(0., value - self.paid)
        self.paid += amount
        self.closed |= success
        return amount, success

    def step(self, sim, before, after, command, done):
        if self.closed:
            return 0., False
        dt = after.time - before.time
        me, old, name = after.me, before.me, self.name
        if (me.demolished or me.id != self.start.me.id or not 0 < dt <= .068 or
                after.scores[1 - me.team] or (name in ("pancake", "ceiling_musty_double", "turtle") and
                any(sim.frame(i).touched for i in range(len(sim._cars)) if i != self.slot))):
            self.closed = True
            return 0., False
        self.closed = done
        native = sim._cars[self.slot].get_state()
        wheels = native.wheels_with_contact
        count = sum(wheels)
        x, y, z = me.pos
        elapsed = after.time
        if after.touched:
            self.touch = elapsed
        pressed = command.jump and not self.jump
        self.jump = command.jump
        can_dodge = pressed and not old.grounded and before.flip_available
        flip = can_dodge and native.has_flipped
        if (can_dodge and not flip and name in ("sonic_flip", "horse_dash", "hel_jump") and me.grounded
                and z < 50 and not after.touched and native.car_contact_cooldown_timer <= 0
                and abs(command.pitch) > .5 and not command.yaw and not command.roll):
            # A low dodge can land within one 8-tick action. RocketSim clears
            # has_flipped on wheel contact, but retains the dodge torque. The
            # last torque alone can be stale, so also require a fresh impulse
            # in the matching direction beyond any normal drive acceleration.
            change = ((me.vel[0] - old.vel[0]) * cos(old.yaw) + (me.vel[1] - old.vel[1]) * sin(old.yaw))
            flip = native.flip_rel_torque.y * command.pitch < -.5 and change * command.pitch < -180
        if flip:
            self.flip = elapsed
        if name == "pancake":
            # Align the wheels before the impact, then verify wheel support
            # while the ball is actually held against the wall.
            if not after.touched and not count and self.touch < 0:
                if abs(command.roll) > .5 and abs(cos(me.roll)) < abs(cos(old.roll)):
                    self.turn += abs(cos(old.roll)) - abs(cos(me.roll))
                self.rolled |= (self.turn > .30 and abs(after.ball[0] - x) < 210
                                and native.rot_mat.up.x * x < -.85 * abs(x) and hypot(*me.angular) < 4)
            wall = self.rolled and abs(after.ball[0]) > 3950 and 350 < z < 1690 and abs(x) < 3970
            fresh = elapsed - self.touch < .14 and dist(after.ball, me.pos) < 220
            self.guided |= wall and count >= 2 and dist(after.ball, me.pos) < 150
            return self._pay(.20 if self.guided and fresh else .09 if wall else 0.,
                             self.guided and wall and fresh and not me.grounded and native.got_flip_reset()
                             and after.flip_available and abs(after.velocity[0]) < 420
                             and controlled_exit(me, command))
        if name == "shuffle":
            if z < 1950 or command.jump or command.boost:
                self.closed = True
                return 0., False
            if (0 < count < 4 and abs(me.roll) > 2.45 and command.throttle > 0
                    and abs(command.roll) > .5 and abs(command.steer) > .1 and command.steer * command.roll < 0):
                # Count reversals under partial wheel load. A roll tap
                # before contact cannot demonstrate a controlled shuffle.
                self.turn += int(self.dash * command.roll < 0)
                self.guided = self.turn >= 2
                self.dash = command.roll
                side = (wheels[0] + wheels[2]) - (wheels[1] + wheels[3])
                if side:
                    if self.last_side * side < 0:
                        self.chain += 1
                    self.last_side = side
                self.duration += dt
                if side and abs(command.roll) > .5:
                    self.milestone = max(self.milestone, 2 if self.chain else 1)
            # Reward each real side transfer before demanding the full hold.
            progress = self.duration * .4 + min(self.chain, 2) * .08
            return self._pay(progress, self.guided and self.duration > .65 and self.chain >= 2
                             and me.direction * (y - self.start.me.pos[1]) > 500)
        if name == "two_wheel_drift":
            slip = abs(me.vel[0] * sin(me.yaw) - me.vel[1] * cos(me.yaw))
            edge = count == 2 and (wheels[0] and wheels[2] or wheels[1] and wheels[3])
            if command.jump or abs(me.roll) > 1.4 or z > 110:
                self.closed = True
                return 0., False
            if not self.guided:
                drifting = (edge and .16 < abs(me.roll) < 1.3 and slip > 180
                            and hypot(*me.vel[:2]) > 600 and abs(command.steer) > .1 and command.steer * me.roll < 0)
                self.duration = self.duration + dt if drifting else 0.
                self.guided = self.duration >= .39
            else:
                # Countersteer out of the slide and drive away under control.
                self.rolled |= (abs(command.steer) > .1 and command.steer * self.start.me.roll > 0
                                and abs(me.roll) < abs(old.roll))
            return self._pay(.7 * self.duration, self.guided and self.rolled and count == 4
                             and abs(me.roll) < .15 and slip < 180 and hypot(*me.vel[:2]) > 730)
        if name == "turtle":
            if abs(me.roll) < 1.95 and abs(x) < 3750:
                self.closed = True
            inverted = abs(me.roll) > 2.25 or abs(me.pitch) > .9 and not count
            if inverted and command.boost and command.pitch < -.5 and not count:
                self.burn += max(0., old.boost - me.boost)
            self.guided |= self.burn > 5 and abs(x) - abs(self.start.me.pos[0]) > 200
            if inverted and after.touched and abs(x) < 3750:
                self.rolled = True
            carrying = self.guided and self.rolled and inverted and not count and dist(me.pos, after.ball) < 255
            # Gravity and the curved ramp can deliver the whole play with
            # pitch held down. Ease off while climbing and touch the ball
            # again up the wall before it can count as a controlled carry.
            if carrying and abs(x) > 3750 and me.vel[2] > 100:
                if self.departed and after.touched and z > 155:
                    self.chain = 1
                self.departed |= command.pitch >= 0 and command.boost and old.boost > me.boost
            climbing = carrying and abs(x) > 3800 and me.vel[2] > 150 and after.ball[2] > 170
            return self._pay(.34 if climbing and self.departed else .22 if carrying
                             else .09 if self.guided and self.rolled else 0.,
                             carrying and self.chain > 0 and abs(x) > 3800 and z > 355 and after.ball[2] > 410
                             and elapsed - self.touch < .38)
        if name == "pogo":
            if me.grounded or count or elapsed > 1.8:
                self.closed = True
                return 0., False
            if not self.bounced and me.vel[2] < -650 and command.pitch:
                self.turn += abs(me.pitch - old.pitch)
            if (self.turn > .1 and old.vel[2] < -650 and me.vel[2] > 180 and min(z, old.pos[2]) < 125
                    and abs(old.pitch) > .7 and not command.jump and not command.boost):
                self.bounced = True
            if self.bounced and command.boost and me.pitch > .2:
                self.burn += max(0., old.boost - me.boost)
            return self._pay(.26 if self.bounced else .06 if self.turn > .1 and z < 135 and abs(me.pitch) > 1 else 0.,
                             self.bounced and self.burn > 3 and z > 190 and me.vel[2] > 0 and abs(me.roll) < .9)
        if name == "stall":
            cancel = (pressed and command.yaw * command.roll < -.9 and abs(command.pitch) < .1
                      and before.flip_available and not after.flip_available and z > 420)
            if cancel and native.has_flipped and hypot(*native.flip_rel_torque.as_tuple()) < .02:
                self.rolled = True
            # The zero-torque dodge arrests the fall several ticks after the press.
            return self._pay(.19 if self.rolled else 0., self.rolled and elapsed - self.flip < .4
                             and abs(me.vel[2]) < 85 and dist(me.vel[:2], self.start.me.vel[:2]) < 110
                             and not command.boost and hypot(*me.angular) < 1.5)
        if name == "ceiling_musty_double":
            if (z < 175 or (me.grounded and z < 1900)
                    or (not self.chain and y * me.direction > 4800)
                    or (self.rolled and not self.chain and elapsed - self.flip >= .55)):
                self.closed = True
                return 0., False
            self.departed |= z < 1840 and not me.grounded
            if (flip and self.departed and command.pitch > .5 and old.pitch < -.75
                    and native.flip_rel_torque.y < -.6):
                self.rolled = True
            if not self.chain and after.touched:
                if not (self.rolled and elapsed - self.flip < .55 and after.velocity[1] * me.direction > 800):
                    self.closed = True
                    return 0., False
                self.chain = 1
            if self.chain and not after.touched and command.boost and me.pitch > .2:
                self.burn += max(0., old.boost - me.boost)
            if self.chain and not after.touched and _rebounded(before, after):
                self.bounced = True
            gap = dist(after.ball, me.pos)
            closing = gap < dist(before.ball, old.pos)
            setup = (self.departed and after.flip_available and me.pitch < -.7 and closing and gap < 650
                     and (after.ball[1] - y) * me.direction > 0)
            if self.departed and old.pitch < -.7 and (before.flip_available or self.rolled):
                self.milestone = max(self.milestone, 2 if self.rolled else 1)
            lined_up = self.rolled and elapsed - self.flip < .55 and closing and gap < 280
            return self._pay(.4 if self.bounced else .29 if self.chain else .23 if lined_up
                             else .18 if self.rolled else .12 if setup
                             else .06 if self.departed and old.pitch < -.7 else 0.,
                             self.burn > 3 and self.bounced and after.touched and _on_target(after))
        if name == "lix_jump":
            # A car driven all the way to the ceiling can drop with a
            # flip intact without ever executing a wall release.
            if self.academy and (z > 1920 or z >= 1750 and count):
                self.closed = True
                return 0., False
            if (pressed and abs(x) > 3780 and 65 < z < 560 and old.grounded
                    and not me.grounded and native.has_jumped):
                self.departed = True
            if self.departed and flip and abs(x) > 3860 and abs(command.yaw) > .5:
                self.rolled = True
            if self.rolled and abs(x) > 3990 and count:
                self.bounced = True
            if self.bounced and abs(x) > 3990 and z < 1750 and not native.has_jumped and after.flip_available:
                self.guided = True
            if self.bounced and (z < 100 or (z >= 1750 and not self.guided)):
                self.closed = True
                return 0., False
            if self.departed:
                self.milestone = 2 if self.bounced else 1
            climbing = (abs(x) > 3780 and 40 < z < 560 and me.vel[2] > 180 and count and command.throttle > 0)
            airborne = self.departed and not count and after.flip_available and abs(x) > 3860
            return self._pay(.42 if self.guided else .35 if self.bounced else .24 if self.rolled else .17 if airborne
                             else .12 if self.departed else .04 if climbing else 0.,
                             self.guided and abs(x) < 3880 and z > 400 and not me.grounded
                             and after.flip_available and not native.has_jumped and abs(me.vel[0]) > 200
                             and (not self.academy or me.vel[0]*x < 0))
        if name == "hel_jump":
            if pressed and old.grounded and old.pos[2] < 38:
                self.departed = True
            if self.departed and flip and command.pitch > .5 and z < 100 and old.vel[2] < 0:
                self.chain = 1
            if self.chain and elapsed - self.flip < .2 and z < 100 and count in (1, 2, 3) and me.pitch > .08:
                self.rolled = True
            approach = self.departed and 35 < z < 125 and me.vel[2] < -70 and .15 < me.pitch < 1.2
            if approach or self.rolled:
                self.milestone = 2 if self.rolled else 1
            rising = self.rolled and command.boost and old.boost > 0 and me.pitch > .50 and me.vel[2] > 0
            reset = not native.has_jumped and after.flip_available and not me.grounded
            if rising and reset and z < 100:
                self.guided = True
            if self.guided and (pressed or me.grounded or not reset):
                self.closed = True
                return 0., False
            return self._pay(.4 if rising and self.guided
                             else .32 if rising else .17 if self.rolled else .1 if approach else .05 if self.departed else 0.,
                             self.guided and z > 300 and me.vel[2] > 220 and command.boost and old.boost > 0
                             and abs(x) < 3300 and abs(y) < 4070)
        if name == "sonic_flip":
            if command.boost or elapsed > 2.8:
                self.closed = True
                return 0., False
            if flip and command.pitch < -.5 and not command.yaw and not self.departed:
                self.departed = True
            if self.departed and me.grounded and .38 < elapsed - self.flip < 1.25:
                self.rolled = True
            if self.rolled and pressed and old.grounded:
                self.bounced = True
            if self.departed:
                self.milestone = 2 if self.bounced else 1
            if self.bounced and flip and command.pitch < -.5 and z < 95 and old.vel[2] < 50:
                self.chain = 1
            return self._pay(.38 if self.chain else .28 if self.bounced else .17 if self.rolled
                             else .09 if self.departed else 0.,
                             bool(self.chain and me.grounded and native.is_supersonic
                                  and elapsed - self.flip < .25 and me.vel[1] * me.direction > 2050))
        # Horse dash needs alternating, low, directional dodges with a wheel
        # landing in between. A held jump or a regular forward flip earns none.
        if self.chain and elapsed - self.flip > .55:
            self.closed = True
            return 0., False
        if flip and z < 105 and old.vel[2] < 80 and abs(command.pitch) > .5:
            if not self.dash or self.dash * command.pitch < 0 and self.bounced:
                self.chain += 1
                self.dash = command.pitch
                self.bounced = False
        if self.chain and count and elapsed - self.flip < .22:
            self.bounced = True
        # The first low dodge needs a real jump followed by a release,
        # nose tilt and descent. Later stages still require alternating
        # directional dodges and verified wheel contact between them.
        if pressed and old.grounded and old.pos[2] < 40 and native.has_jumped:
            self.departed = True
        ready = (self.departed and not command.jump and not me.grounded and after.flip_available
                 and z < 95 and me.vel[2] < -40 and .08 < abs(me.pitch) < .7)
        if ready or self.bounced:
            self.milestone = 2 if self.bounced else max(1, self.milestone)
        progress = .13 * self.chain + .04 * self.bounced if self.chain else .08 if ready else 0.
        return self._pay(progress, self.chain >= 3 and self.bounced)
