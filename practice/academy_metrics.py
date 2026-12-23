"""Physical errors for Academy practice and frozen exams, using 15 Hz observations.

These are secondary measurements. A small error never establishes that a car
performed the maneuver. The native drill still verifies the complete sequence.
"""
from collections import deque
from math import acos, atan2, cos, degrees, dist, hypot, isfinite, pi, remainder, sin, tau

from arena import Controls, Frame


# After a shot, evaluate the last qualifying car's outgoing horizontal aim.
# Ball flight, vertical placement, bounces and scoring are checked separately
# by each drill. A goal need not arrive inside the recorded decision interval.
_SHOTS = {
    "ground": "Ground shot",
    "aerial": "Aerial hit",
    "wall": "Wall touch into the attacking lane",
    "flick": "Flick",
    "delayed_flick": "Delayed flick",
    "fake": "Touch after the fake",
    "trajectory": "Touch after the side-wall rebound",
    "double_jump": "Double-jump hit",
    "air_roll_shot": "Air-roll shot",
    "power_shot": "Power shot",
    "reverse_aerial": "Inverted finish",
    "flip_shot": "Flip shot",
    "wall_shot": "Wall shot",
    "doomsee": "Back-wall finish",
    "hook_shot": "Hook shot",
    "fast_aerial": "Fast aerial hit",
    "ceiling_shot": "Ceiling shot",
    "chip_shoot": "Chip finish",
    "redirect": "Redirect",
    "wall_pinch": "Wall pinch",
    "musty_wall": "Wall musty",
    "musty_ceiling": "Ceiling musty",
    "ceiling_pinch": "Ceiling pinch",
    "ground_pinch": "Ground pinch",
    "kuxir": "Kuxir pinch",
}
_REBOUNDS = ("double_touch", "triple_touch", "quad_touch", "backboard", "ceiling_musty_double")
_CLEAR = ("defense", "save", "backboard_clear", "low_boost_save", "squishy_save")
_UPFIELD = ("kickoff", "corner_clear", "fake_challenge")
_LAND = ("wave_dash", "speed_flip", "half_flip", "sonic_flip")
_CARRIES = ("ground_dribble", "air_dribble", "ground_air", "bounce_dribble", "catch")

# Description, physical unit, initial practice tolerance. Tighter levels use
# the same unit and the same event, irrespective of team, seed or difficulty.
METRICS = {
    **{k: (f"{label} angle from goal center", "degrees", 40) for k, label in _SHOTS.items()},
    **{k: ("Rebound finish angle to the open goal lane", "degrees", 55) for k in _REBOUNDS},
    **{k: ("Clearance angle from the near 45° outlet", "degrees", 100) for k in _CLEAR},
    **{k: ("Ball angle from straight upfield at contact", "degrees", 65) for k in _UPFIELD},
    "kickoff": ("Ball angle from straight upfield on the opening touch", "degrees", 65),
    **{k: ("Travel angle from upfield after landing", "degrees", 35) for k in _LAND},
    **{k: ("Worst travel angle from upfield during the ⅓ s drive out", "degrees", 35)
       for k in ("half_flip", "speed_flip")},
    **{k: ("Sideways ball drift from the car centerline", "game units", 105) for k in _CARRIES},
    "recovery": ("Heading error against landing momentum", "degrees", 50),
    "control": ("Ball and car travel angle after control", "degrees", 45),
    "pacing": ("Relative speed mismatch after settling", "percent", 60),
    "speed": ("Approach speed below the 2300 limit", "percent", 22),
    "boost": ("Boost spent off the approach line", "boost points", 14),
    "pathing": ("Extra distance over a direct intercept", "percent", 10),
    "direction": ("Deviation from the open 30° lane after 1,200 uu", "degrees", 20),
    "placement": ("Distance from the open 550-unit mark at goal", "game units", 300),
    "car_control": ("Heading error to ball before impact", "degrees", 30),
    "flick_45": ("Turn error at the 45° dodge", "degrees", 18),
    "flick_90": ("Turn error at the 90° dodge", "degrees", 18),
    "powerslide": ("Exit velocity angle to ball after sliding", "degrees", 50),
    "demo": ("Closing angle to the victim before impact", "degrees", 60),
    "avoid_demo": ("Return angle to the ball after evasion", "degrees", 25),
    "reaction": ("Steering delay beyond the first possible response", "decisions", 10),
    "positioning": ("Shadow angle off the ball-to-net line", "degrees", 30),
    "challenge": ("Winning deflection angle from a 60° wing exit", "degrees", 65),
    "flip_reset": ("Wheel alignment to the ball at reset", "degrees", 45),
    "chain_reset": ("Worst wheel alignment across both resets", "degrees", 45),
    "air_control": ("Nose angle to the ball before aerial contact", "degrees", 30),
    "boost_steal": ("Pickup line offset from the large pad center", "game units", 220),
    "small_pads": ("Line offset at the final central pad", "game units", 160),
    "air_bump": ("Closing angle to the keeper before impact", "degrees", 65),
    "pass_play": ("Release angle to the moving receiver or bank finish to goal", "degrees", 55),
    "joint_pass": ("Release angle to the moving receiver", "degrees", 55),
    "diagonal_flip": ("Heading error against diagonal landing momentum", "degrees", 55),
    "dodge": ("Heading error from upfield after the side dodge", "degrees", 55),
    "pancake": ("Wheel alignment while pinning the ball", "degrees", 50),
    "shuffle": ("Side slip after the wheel transfers", "degrees", 40),
    "horse_dash": ("Yaw drift over the dash sequence", "degrees", 35),
    "hel_jump": ("Drift out of the car's vertical launch plane", "degrees", 45),
    "turtle": ("Ball offset along the wall during the climb", "game units", 210),
    "two_wheel_drift": ("Side slip after countersteering", "degrees", 25),
    "stall": ("Equivalent drift distance after the stall", "game units", 12),
    "pogo": ("Lateral drift angle on the rebound", "degrees", 45),
    "lix_jump": ("Velocity out of the vertical wall-jump plane", "degrees", 45),
}


def _angle(a, b):
    """Unsigned angle between 2D or 3D vectors. No direction is a full miss."""
    denominator = hypot(*a) * hypot(*b)
    if denominator < 1e-8:
        return 180.
    cosine = sum(x * y for x, y in zip(a, b)) / denominator
    return degrees(acos(max(-1., min(1., cosine))))


def _offset(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _goal(frame, before, *, rebound=False):
    x, y = frame.ball[:2]
    if y * frame.me.direction >= 5120:
        # Close finishes can cross the plane in the same decision as the hit.
        # The reference direction at impact must still point into the goal.
        x, y = before.ball[:2]
    # An overhead rebound can be just inches from the line. Drive the ball
    # directly through an already open lane rather than across the goal mouth.
    target = max(-500., min(500., x)) if rebound else 0.
    return _angle(frame.velocity[:2], (target - x, 5120 * frame.me.direction - y))


def _wheel_angle(me, ball):
    """Compare the wheel-facing axis to the ball in world coordinates."""
    cp, sp = cos(me.pitch), sin(me.pitch)
    cy, sy = cos(me.yaw), sin(me.yaw)
    cr, sr = cos(me.roll), sin(me.roll)
    down = (cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, -cr * cp)
    # The practice car's axle midpoint is 8.75 units ahead of the body origin
    # (RocketSim front and rear wheel anchors at +51.25 and -33.75).
    forward = (cp * cy, cp * sy, sp)
    center = tuple(x + 8.75 * v for x, v in zip(me.pos, forward))
    return _angle(down, _offset(ball, center))


def _lateral_offset(frame):
    """Ball displacement along the car's right axis, including bank in flight."""
    me = frame.me
    dx, dy, dz = _offset(frame.ball, me.pos)
    cy, sy = cos(me.yaw), sin(me.yaw)
    flat_right = dy * cy - dx * sy
    # RocketSim rotates about the forward axis for roll. Projecting only
    # onto the horizontal plane would hide vertical misses on a banked car.
    up = dz * cos(me.pitch) - (dx * cy + dy * sy) * sin(me.pitch)
    return flat_right * cos(me.roll) - up * sin(me.roll)


def _pass_angle(frame, receiver):
    # In the receiver's moving frame, a direct lead pass has zero angle
    # between the relative ball velocity and the receiver's displacement.
    for car in frame.others:
        if car.id == receiver and not car.demolished:
            return _angle(_offset(frame.velocity[:2], car.vel[:2]), _offset(car.pos[:2], frame.ball[:2]))


class Precision:
    """Capture technique at its physical event, independent of success labels."""

    def __init__(self, skill: str, initial: Frame, *, receiver_id=None, final_pad_y=None):
        if skill not in METRICS:
            raise ValueError("Unknown Academy skill")
        self.skill, self.start = skill, initial
        self.final_pad_y = final_pad_y
        self.value = self.cue = self.takeoff = None
        self.contacts = 0
        self.own_hit = self.rival_hit = None
        self.reset_angle = None
        self.rebounded = self.separated = False
        self.landed = False
        self.travel = self.spent = self.burn_until = 0.
        self.boosting = False
        self.window = deque(maxlen=6)
        keeper = next((c for c in initial.others if c.team != initial.me.team), None)
        self.rival = keeper.id if keeper else None
        self.open_side = -1 if keeper and keeper.pos[0] > 0 else 1
        if skill in ("pass_play", "joint_pass"):
            # Keep the assigned outlet even when another car starts closer.
            # A solo bank pass has no teammate to aim toward.
            allies = [c for c in initial.others if c.team == initial.me.team]
            if receiver_id is not None:
                if not any(c.id == receiver_id for c in allies):
                    raise ValueError("Expected a teammate as the pass receiver")
                self.receiver = receiver_id
            else:
                outlet = min(allies, key=lambda c: dist(c.pos, initial.ball), default=None)
                self.receiver = outlet.id if outlet else None

    def error(self) -> float:
        # No event is never a perfect result, even with a perfectly aimed spawn.
        if self.value is None or not isfinite(self.value):
            return 2. * METRICS[self.skill][2]
        return abs(float(self.value))

    def reset_contact(self, car, ball):
        """Stage the last free-flight pose until the reset is confirmed."""
        self.reset_angle = _wheel_angle(car, ball)

    def _window(self, value):
        self.window.append(value)
        self.value = hypot(*self.window) / len(self.window)**.5

    def _finish(self, before, after):
        """Score only a separated finishing touch, never the setup shot."""
        from neural_air import _TOUCHES, _rebounded
        chip = self.skill == "chip_shoot"
        musty = self.skill == "ceiling_musty_double"
        needed = 2 if chip or musty else _TOUCHES.get(self.skill, 1)
        gap = dist(after.ball, after.me.pos)
        if not after.touched:
            self.separated |= gap > 185
            if not chip and _rebounded(before, after):
                self.rebounded = self.contacts >= needed - 1
            return
        # Mirror the drill's separation rule for multi-tick collisions.
        # Ceiling Musty instead verifies its flip and a clean wall bounce.
        fresh = musty or self.separated and gap < (540 if chip else 520)
        self.separated = False
        if fresh:
            self.contacts += 1
            if self.contacts >= needed and (chip or self.rebounded):
                self.value = _goal(after, before, rebound=not chip)

    def _pad(self, before, after):
        # A pickup fires inside a radius, usually *before* crossing the
        # center. Measure perpendicular miss of the actual pickup track.
        x, y = before.me.pos[:2]
        dx, dy = _offset(after.me.pos[:2], (x, y))
        length = hypot(dx, dy)
        if not length or after.me.boost <= before.me.boost:
            return
        for pad, current in zip(before.pads, after.pads):
            px, py, big, timer = pad
            if (timer > 0 or current[3] <= 0 or big != (self.skill == "boost_steal")
                    or (self.final_pad_y is not None and py != self.final_pad_y)
                    or (not big and px != 0) or dist(current[:2], after.me.pos[:2]) > 350):
                continue
            miss = abs((px - x) * dy - (py - y) * dx) / length
            self.value = miss

    def _impact(self, before, after):
        if self.value is not None:
            return  # A later collision with the goal floor is not the bump.
        old = next((c for c in before.others if c.id == self.rival), None)
        now = next((c for c in after.others if c.id == self.rival), None)
        if old and now and not old.demolished and (now.demolished or
                self.skill == "air_bump" and dist(before.me.pos, old.pos) < 310
                and dist(now.vel, old.vel) > 250):
            self.value = _angle(_offset(before.me.vel[:2], old.vel[:2]),
                                _offset(old.pos[:2], before.me.pos[:2]))

    def _reaction(self, before, after, command):
        if self.cue is None:
            if not after.touched and abs(after.velocity[0] - before.velocity[0]) > 320:
                turn = after.me.direction * (-1 if after.velocity[0] > 0 else 1)
                self.cue = after.time, command.steer, turn
        elif self.value is None:
            time, steer, turn = self.cue
            if command.steer * turn > .25 and (command.steer - steer) * turn > .25:
                self.value = max(0., (before.time - time) * 15)

    def observe(self, before: Frame, after: Frame, command: Controls, *, rival_touched=False):
        skill, old, me = self.skill, before.me, after.me
        d = me.direction
        if me.demolished:
            return
        if skill in _REBOUNDS or skill == "chip_shoot":
            self._finish(before, after)
            return
        if after.touched:
            self.contacts += 1
        if skill in _SHOTS:
            if after.touched:
                self.value = _goal(after, before)
        elif skill in _CLEAR and after.touched:
            side = 1 if before.ball[0] > 0 else -1
            self.value = _angle(after.velocity[:2], (side, d))
        elif skill in _UPFIELD and after.touched and (skill != "kickoff" or self.contacts == 1):
            # Judge the opening strike. A follow-up can change possession,
            # but cannot replace the original angle during the reply window.
            self.value = _angle(after.velocity[:2], (0, d))
        elif skill == "challenge" and (after.touched or rival_touched):
            # The opponent may be the second car to make contact. Measure
            # the resulting exit and never the uncontested setup touch.
            if after.touched:
                self.own_hit = after.time
            if rival_touched:
                self.rival_hit = after.time
            if (self.own_hit is not None and self.rival_hit is not None
                    and abs(self.own_hit-self.rival_hit) <= .20):
                self.value = _angle((abs(after.velocity[0]), after.velocity[1]), (sin(pi / 3), d * .5))
        elif skill in _CARRIES and self.contacts:
            if skill in ("ground_dribble", "catch") or (
                    after.touched and (skill != "ground_air" or not me.grounded)):
                self._window(_lateral_offset(after))
        elif skill in ("control", "pacing") and self.contacts:
            self.value = (_angle(me.vel[:2], after.velocity[:2]) if skill == "control" else
                          100 * dist(me.vel[:2], after.velocity[:2]) / max(1., hypot(*me.vel[:2])))
        elif skill == "speed" and after.touched:
            self.value = 100 * max(0., 2300 - hypot(*old.vel[:2])) / 2300
        elif skill == "pathing":
            self.travel += dist(old.pos, me.pos)
            if after.touched:
                direct = dist(self.start.me.pos, me.pos)
                self.value = 100 * max(0., self.travel - direct) / max(1., direct)
        elif skill == "boost":
            # Mirror the native minimum 100 ms burn, including pad pickups
            # that conceal some of the expenditure from the boost gauge.
            if command.boost and not self.boosting:
                self.burn_until = before.time + .1
            self.boosting = command.boost
            dt = after.time - before.time
            burn = dt if command.boost else min(dt, max(0., self.burn_until - before.time))
            spent = max(old.boost - me.boost, min(old.boost, burn * 100 / 3))
            # The time limit can require boost. Penalize thrust across the
            # intercept line, not boost that actually closes the distance.
            dx, dy = _offset(before.ball[:2], old.pos[:2])
            ahead = dx * cos(old.yaw) + dy * sin(old.yaw)
            waste = abs(dx * sin(old.yaw) - dy * cos(old.yaw)) / max(1., hypot(dx, dy))
            self.spent += spent * (waste if ahead > 0 else 1.)
            if after.touched:
                self.value = self.spent
        elif skill == "direction" and after.touched:
            self.value = _angle(after.velocity[:2], (self.open_side * .5, d * cos(pi / 6)))
        elif skill == "placement" and self.contacts:
            # Interpolate at the actual goal plane, not where the simulation
            # happened to sample the ball one decision after crossing it.
            y0, y1 = d * before.ball[1], d * after.ball[1]
            if y0 < 5120 <= y1:
                x = before.ball[0] + (after.ball[0] - before.ball[0]) * (5120 - y0) / (y1 - y0)
                self.value = abs(x - self.open_side * 550)
        elif skill in ("car_control", "powerslide") and after.touched:
            approach = (cos(old.yaw), sin(old.yaw)) if skill == "car_control" else old.vel[:2]
            self.value = _angle(approach, _offset(before.ball[:2], old.pos[:2]))
        elif skill in ("flick_45", "flick_90") and command.jump:
            if old.grounded and not me.grounded:
                self.takeoff = old.yaw
            elif self.takeoff is not None and before.flip_available and not after.flip_available:
                angle = abs(degrees(remainder(old.yaw - self.takeoff, tau)))
                self.value = abs(angle - (45 if skill == "flick_45" else 90))
        elif skill in ("demo", "air_bump"):
            self._impact(before, after)
        elif skill == "avoid_demo" and me.grounded:
            self.value = _angle(me.vel[:2], _offset(after.ball[:2], me.pos[:2]))
        elif skill == "reaction":
            self._reaction(before, after, command)
        elif skill == "positioning":
            depth = d * (after.ball[1] - me.pos[1])
            if me.grounded and not self.contacts and 680 < depth < 2750:
                goal = (0, -5120 * d)
                self._window(_angle(_offset(after.ball[:2], goal), _offset(me.pos[:2], goal)))
        elif skill in ("flip_reset", "chain_reset", "pancake"):
            if not before.flip_available and after.flip_available and dist(me.pos, after.ball) < 205:
                angle = self.reset_angle if self.reset_angle is not None else _wheel_angle(me, after.ball)
                self.value = max(self.value or 0., angle)
            self.reset_angle = None
        elif skill == "air_control" and after.touched:
            nose = (cos(old.yaw) * cos(old.pitch), sin(old.yaw) * cos(old.pitch), sin(old.pitch))
            self.value = _angle(nose, _offset(before.ball, old.pos))
        elif skill in ("boost_steal", "small_pads"):
            self._pad(before, after)
        elif skill in ("pass_play", "joint_pass") and after.touched:
            if self.contacts == 1:
                self.value = _pass_angle(after, self.receiver)
            elif skill == "pass_play" and self.receiver is None:
                self.value = _goal(after, before)
        elif skill in _LAND and me.grounded and after.time > self.start.time:
            angle = _angle(me.vel[:2], (0, d))
            if skill in ("half_flip", "speed_flip"):
                # Exclude the approach and initial tire contact. Measure
                # every interval from the second grounded sample to the last.
                if not old.grounded:
                    self.landed = True
                    self.value = None
                elif self.landed:
                    self.value = max(self.value or 0., angle)
            elif skill != "wave_dash" or not old.grounded or self.value is not None:
                # A ground run-up has no landing angle until airborne wheels return.
                self.value = angle
        elif skill == "dodge" and me.grounded:
            self.value = _angle((cos(me.yaw), sin(me.yaw)), (0, d))
        elif skill in ("recovery", "two_wheel_drift", "diagonal_flip") and me.grounded:
            self.value = _angle((cos(me.yaw), sin(me.yaw)), me.vel[:2])
        elif skill == "shuffle" and me.pos[2] > 1950:
            self.value = _angle((cos(me.yaw), sin(me.yaw)), me.vel[:2])
        elif skill == "horse_dash":
            self.value = abs(degrees(remainder(me.yaw - self.start.me.yaw, tau)))
        elif skill == "turtle" and self.contacts and abs(me.pos[0]) > 3750:
            self.value = abs(me.pos[1] - after.ball[1])
        elif skill == "stall" and not after.flip_available:
            # The zero-velocity instant falls between 15 Hz decisions.
            # Express residual vertical energy as free-fall height at 650
            # units/s², plus one decision's drift from the original line.
            self.value = hypot(me.vel[2]**2 / 1300, dist(me.vel[:2], self.start.me.vel[:2]) / 15)
        elif skill == "hel_jump" and me.vel[2] > 0:
            ahead = me.vel[0] * cos(me.yaw) + me.vel[1] * sin(me.yaw)
            side = me.vel[0] * sin(me.yaw) - me.vel[1] * cos(me.yaw)
            self.value = degrees(atan2(abs(side), hypot(ahead, me.vel[2])))
        elif skill == "pogo" and me.vel[2] > 0:
            self.value = degrees(atan2(abs(me.vel[0]), hypot(*me.vel[1:])))
        elif skill == "lix_jump" and not me.grounded and me.pos[0] * me.vel[0] < 0:
            self.value = degrees(atan2(abs(me.vel[1]), hypot(me.vel[0], me.vel[2])))
