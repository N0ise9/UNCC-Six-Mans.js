"""Outcome requirements shared by Academy practice, instructor trials and exams.

A drill's own mechanic is always required. When the drill would stop at
contact we continue the free ball with its actual spin in a separate arena.
The continuation cannot provide an observation or an action to the player.
"""
from math import atan2, degrees, dist, hypot

from academy_deflections import Deflections, SKILLS as DEFLECTIONS, free_ball, requirement
from neural_trials import GroundFlight, ground_flight


# These lessons keep all cars on the field until RocketSim awards a goal.
LIVE_GOALS = frozenset(("placement", "power_shot", "flip_shot", "hook_shot", "air_roll_shot",
                        "reverse_aerial", "wall_shot", "ceiling_shot", "doomsee", "air_bump", "kuxir"))
# Ground shooting has the same flight test built into CoreAttempt.
FINISHES = frozenset(("chip_shoot", "redirect", "backboard", "double_touch", "triple_touch",
                      "quad_touch", "ceiling_musty_double"))
# These full-field finishes also need a clean flight from the striking
# contact. Wall pinches and backboard attacks have different legal paths.
DIRECT_LIVE = frozenset(("placement", "power_shot", "flip_shot", "hook_shot"))
SHOOTING = DIRECT_LIVE | {"ground", "direction", "chip_shoot"}
SHOT_SKILLS = LIVE_GOALS | FINISHES | SHOOTING
# Actual distance in the attacking direction. Launch drills require a
# strong exit, whereas a carry must leave a reachable ball for the next touch.
ADVANCE = {
    "direction": 1200, "car_control": 225, "powerslide": 225, "speed": 300, "pathing": 300,
    "boost": 300, "double_jump": 225, "aerial": 150, "fast_aerial": 225, "wall": 325,
    "air_control": 275, "ground_air": 45, "air_dribble": 45, "bounce_dribble": 40,
    "flick": 575, "delayed_flick": 575, "flick_45": 575, "flick_90": 575,
    "musty_wall": 450, "musty_ceiling": 450, "ground_pinch": 600, "wall_pinch": 600,
    "ceiling_pinch": 600,
}
# The native drill already tracks the ball through a hold, rebound or
# contest. Do not replace those multi-car outcomes with a free-ball forecast.
LIVE_OUTCOMES = frozenset(("control", "pacing", "ground_dribble", "catch", "turtle", "pancake",
                           "kickoff", "fake", "corner_clear", "ground"))
RESETS = frozenset(("flip_reset", "chain_reset"))
# Explicitly separate drills without an intended ball action. Adding a lesson
# requires choosing an outcome rather than silently accepting the first hit.
NO_BALL = frozenset(("driving", "recovery", "half_flip", "dodge", "diagonal_flip", "wave_dash",
                     "speed_flip", "small_pads", "demo", "avoid_demo", "boost_steal", "stall",
                     "pogo", "two_wheel_drift", "shuffle", "horse_dash", "hel_jump", "sonic_flip",
                     "lix_jump"))
COVERAGE = (NO_BALL, LIVE_OUTCOMES, LIVE_GOALS, FINISHES, frozenset(ADVANCE), RESETS, DEFLECTIONS)
CARRIES = ("air_dribble", "ground_air", "bounce_dribble")


def travel(frame, skill, side=0, *, record=False):
    """Measure displacement through a plane, never infer a hit from velocity."""
    arena = free_ball(frame)
    d = frame.me.direction
    start = prev = frame.ball
    blue, orange = arena.blue_score, arena.orange_score
    goal = ADVANCE.get(skill)
    carrying = skill in CARRIES or skill in RESETS
    steps = 3 if carrying else 30 if skill == "direction" else 12
    path, reason = [], ""
    scored = False
    crossing = None
    for step in range(1, steps+1):
        arena.step(8)
        b = arena.ball.get_state()
        point = b.pos.as_tuple()
        if record:
            path.append(point)
        if arena.blue_score > blue or arena.orange_score > orange:
            scored = (arena.blue_score > blue) == (d == 1)
            if not scored or carrying or side:
                reason = "The ball left the open lane" if side else "The ball did not travel far enough upfield"
            break
        gain = d*(point[1]-start[1])
        if side and (abs(point[0]) >= 3980 or point[2] > 1940):
            reason = "The ball hit a wall or ceiling before reaching the target"
            break
        if goal and crossing is None and gain >= goal:
            prior = d*(prev[1]-start[1])
            crossing = tuple(a+(c-a)*(goal-prior)/(gain-prior) for a, c in zip(prev, point))
            if side and not .32*goal < side*(crossing[0]-start[0]) < goal:
                reason = "The ball left the open lane"
            if not carrying:
                break
        prev = point
    if not scored and not reason:
        if goal and (crossing is None or gain < goal or b.vel.y*d <= 0):
            reason = "The ball did not travel far enough upfield"
        elif carrying:
            # Short free-flight exit against the car's unaccelerated path.
            # This is a reachability bound, never a synthetic extra touch.
            dt = steps/15
            car = frame.me
            coast = tuple(x + dt*v for x,v in zip(car.pos, car.vel))
            if dist(point, coast) > (490 if skill in RESETS else 450):
                reason = "The ball escaped beyond reach after the touch"
    return GroundFlight(scored, not reason, reason, tuple(path), crossing, step/15)


class Strike:
    """Separate the driver's actual impact from the later scoreboard event."""

    def __init__(self, skill):
        self.live = skill in LIVE_GOALS
        self.carry = skill == "air_bump"
        self.min_speed = 600 if skill in SHOOTING else 350
        # A chip already has momentum. Require a real horizontal redirect
        # as well as the drill's separate pop, chase and total velocity change.
        self.min_change = 220 if skill == "chip_shoot" else 500 if skill in SHOOTING else 250
        self.min_total = 350 if skill == "chip_shoot" else 0
        self.min_forward = 1000 if skill in DIRECT_LIVE else 0
        self.hit = None
        self.failure = ""

    def observe(self, before, after, other_touch, final):
        if other_touch:
            self.failure = "Another car touched the shot"
        if not after.touched or not (self.live or final):
            return
        if self.hit is not None:
            # Air dribble bumps require repeated controlled contacts. The
            # live task rejects loss of control and any post-bump touch.
            if not self.carry:
                self.failure = "An extra touch changed the original shot"
            elif self.hit.me.id != after.me.id or self.hit.me.team != after.me.team:
                self.failure = "The original driver lost possession"
            return
        self.hit = after
        if self.failure:
            return
        car = before.me
        if (car.id != after.me.id or car.team != after.me.team or car.demolished
                or after.me.demolished or after.scores[1-car.team] > before.scores[1-car.team]):
            self.failure = "The original driver did not make the scoring touch"
        elif hypot(*car.vel) < self.min_speed:
            self.failure = f"The car was moving at less than {self.min_speed} uu/s before impact"
        elif dist(before.velocity[:2], after.velocity[:2]) < self.min_change:
            self.failure = f"The hit changed horizontal ball velocity by less than {self.min_change} uu/s"
        elif self.min_total and dist(before.velocity, after.velocity) < self.min_total:
            self.failure = f"The hit changed total ball velocity by less than {self.min_total} uu/s"
        elif car.direction * after.velocity[1] < self.min_forward:
            self.failure = "The strike lacked goalward speed"

    def explain(self, evidence, *, reached=True):
        label = (f"Strike at ≥{self.min_speed} uu/s and change horizontal ball velocity "
                 f"by ≥{self.min_change} uu/s without another car’s touch")
        if self.min_forward:
            label += f" · ≥{self.min_forward:,} uu/s toward goal"
        if self.min_total:
            label += f" · ≥{self.min_total} uu/s total change"
        evidence.check(label, None if not reached else False if self.failure else True if self.hit else None,
                       self.failure or "No finishing contact")


class Outcome:
    def __init__(self, skill, record=False):
        self.skill, self.record = skill, record
        self.deflections = Deflections(skill, record) if skill in DEFLECTIONS else None
        self.strike = Strike(skill) if skill in SHOT_SKILLS else None
        self.lane = None
        self.flight = self.kind = None
        self.failure = ""

    def observe(self, before, after, size, success, passing, precision, *, terminal_hit=False, other_touch=False):
        key = self.skill
        if self.strike:
            self.strike.observe(before, after, other_touch, success or terminal_hit)
        if self.deflections:
            self.failure = self.deflections.observe(before, after, size, success, passing)
            self.flight, self.kind = self.deflections.flight, "clear"
        elif success and key in LIVE_GOALS:
            if after.scores[after.me.team] <= before.scores[after.me.team]:
                self.failure = "The ball never crossed the attacking goal line"
            elif key in DIRECT_LIVE and self.strike.hit is not None:
                # Full-field decisions and replay continue through the goal.
                # Verify the same shot could clear the posts on its own.
                flight = ground_flight(self.strike.hit, scored=self.strike.hit is after)
                self.failure = flight.reason
        elif (success or terminal_hit) and key in FINISHES:
            self.flight = ground_flight(after, record=self.record,
                                        scored=after.scores[after.me.team] > before.scores[after.me.team])
            self.kind = "goal"
            self.failure = self.flight.reason
        elif (success or terminal_hit) and (key in ADVANCE or key in RESETS):
            side = precision.open_side if key == "direction" else 0
            self.flight = travel(after, key, side, record=self.record)
            self.kind = "lane"
            self.failure = self.flight.reason
            if side and self.flight.crossing is not None:
                dx = side*(self.flight.crossing[0] - after.ball[0])
                precision.value = abs(degrees(atan2(dx, ADVANCE[key])) - 30.)
            if side:
                self.lane = self.flight
                self.flight = ground_flight(after, record=self.record,
                                            scored=after.scores[after.me.team] > before.scores[after.me.team])
                self.kind = "goal"
                self.failure = self.failure or self.flight.reason
                if not self.failure and side * self.flight.crossing[0] <= 0:
                    self.failure = "The shot missed the open half of the goal"
        if success and self.strike:
            if not self.strike.hit or (not self.strike.live and not after.touched):
                self.strike.failure = "No finishing contact by Norm"
            self.failure = self.strike.failure or self.failure
        return self.failure

    def explain(self, evidence, success):
        key = self.skill
        if key in ("backboard", "double_touch", "triple_touch", "quad_touch"):
            # A terminal collision can produce a replay projection even
            # when the drill rejected the contact. Only report shot tests
            # after a qualifying impact, independently of the final grade.
            hit = self.strike.hit if evidence.rebound_contact else None
            self.strike.explain(evidence, reached=hit is not None)
            scored = hit is not None and hit.scores[hit.me.team] > 0
            evidence.check("Send the rebound ≥500 uu/s toward goal or score on contact",
                           (scored or hit.me.direction * hit.velocity[1] >= 500) if hit else None,
                           "The finishing touch sent the ball toward goal at less than 500 uu/s.")
            flight = self.flight if hit is not None else None
            evidence.check("Score directly in under 2 s in unopposed flight · floor bounces allowed",
                           (flight.direct and (scored or flight.seconds < 2)) if flight else None,
                           flight.reason if flight and flight.reason else "The ball took at least 2 s to score.")
            return
        if self.strike:
            self.strike.explain(evidence)
        if key in DIRECT_LIVE:
            evidence.check("Score directly without banking off a wall, post or crossbar",
                           success if self.strike.hit else None, self.failure or "No clean goal")
            return
        if key in ADVANCE:
            label = f"Move the ball {ADVANCE[key]} uu upfield"
            if key == "direction":
                label += " through the open lane · measure angle over actual travel"
                evidence.check(label, self.lane.direct if self.lane else None,
                               self.lane.reason if self.lane else "No shot through the lane")
                label = "Finish the same shot directly in the open half of the attacking goal"
            elif key in CARRIES:
                label += " and keep it within 450 uu of the car’s path after 0.2 s"
        elif key in RESETS:
            label = "Keep the ball within 490 uu of the car’s path for the next 0.2 s"
        elif key in FINISHES:
            # The chip drill already reports its own identical 6 s check.
            if key == "chip_shoot":
                return
            label = "Clear the posts and crossbar and score from the final hit"
        elif key in DEFLECTIONS:
            label = requirement(key)
        else:
            return
        reached = success or self.flight is not None or bool(self.failure)
        evidence.check(label, not self.failure if reached else None, self.failure)
