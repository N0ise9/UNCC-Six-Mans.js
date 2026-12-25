"""Verify the ball's destination after an Academy intervention.

The learner never sees this arena. A save must change a real scoring shot,
and a clearance must take the ball out of danger on its own. No car can
rescue the result after the final graded contact.
"""
from dataclasses import replace
from functools import cache

import RocketSim as rs

from neural_trials import GroundFlight, ground_flight
from simulation import _init_field


_SAVES = {"save", "defense", "low_boost_save", "squishy_save"}
# Require at least half a second of the prescribed upfield speed as net
# displacement over the next 2/3 second. Friction and a floor bounce are OK.
_UPFIELD = {"challenge": 150, "fake_challenge": 200, "reaction": 50,
            "trajectory": 175, "positioning": 250, "pass_play": 200,
            "backboard_clear": 350}
SKILLS = frozenset(_UPFIELD) | _SAVES | {"joint_pass"}


def requirement(skill):
    if skill in _SAVES:
        return "Stop a shot that would score within 3 s and keep the net safe for 3 s"
    if skill == "joint_pass":
        return "Control or relay a completed pass, or score from the receiver’s shot"
    if skill == "pass_play":
        return ("Keep the ball within 400 uu and 800 uu/s relative to the receiver for 0.27 s, "
                "gaining 80 uu at ≥200 uu/s upfield, or advance the solo bank 200 uu in ⅔ s")
    return f"Move the ball at least {_UPFIELD[skill]} uu upfield in ⅔ s and keep it moving forward"


@cache
def _arena():
    _init_field()
    return rs.Arena(rs.GameMode.SOCCAR)


def free_ball(frame):
    arena = _arena()
    arena.reset_kickoff(0)
    arena.ball.set_state(rs.BallState(pos=rs.Vec(*frame.ball), vel=rs.Vec(*frame.velocity),
                                     ang_vel=rs.Vec(*(frame.spin or (0., 0., 0.)))))
    return arena


def _threat(frame):
    """Would the original shot actually have gone in without intervention?"""
    arena = free_ball(frame)
    score = arena.orange_score if frame.me.team == 0 else arena.blue_score
    arena.step(360)
    return (arena.orange_score if frame.me.team == 0 else arena.blue_score) > score


def _clearance(skill, frame, record):
    arena = free_ball(frame)
    d = frame.me.direction
    blue, orange = arena.blue_score, arena.orange_score
    path = []
    defensive = skill in _SAVES or skill == "backboard_clear"
    # A contested challenge need only escape the immediate scrum. A save
    # should also survive a bounce off the corner or inside of the goal.
    steps = 45 if defensive else 10
    origin = d * frame.ball[1]
    escaped = origin > -4000 or abs(frame.ball[0]) > 1100
    reason = ""
    scored = False
    for step in range(1, steps + 1):
        arena.step(8)
        ball = arena.ball.get_state()
        x, y, z = point = ball.pos.as_tuple()
        if record:
            path.append(point)
        if arena.blue_score > blue or arena.orange_score > orange:
            scored = (arena.blue_score > blue) == (frame.me.team == 0)
            if not scored:
                reason = "The ball still went into the own goal"
            break
        depth = d * y
        gain = depth - origin
        if defensive:
            # Putting a cross back in front of the net leaves the team's
            # goal exposed even if the empty simulation narrowly misses.
            in_box = depth < -4000 and abs(x) < 1100 and z < 650
            if escaped and in_box and d * ball.vel.y < 0:
                reason = "The ball returned across the goal mouth"
            escaped |= not in_box
            if step == 30 and not escaped:
                reason = "The ball did not escape the goal mouth"
        if step == 10 and skill in _UPFIELD:
            if gain < _UPFIELD[skill]:
                reason = "The ball did not travel far enough upfield"
            elif ball.vel.y * d <= 0:
                reason = "The ball came back toward the defense"
    return GroundFlight(scored, not reason, reason, tuple(path), None, step / 15)


class Deflections:
    """Add outcome requirements only after the drill's own conditions pass."""

    def __init__(self, skill, record=False):
        self.skill, self.record = skill, record
        self.incoming = self.flight = None

    def observe(self, before, after, size, success, passing=None):
        skill = self.skill
        if skill not in SKILLS:
            return ""
        # Save already observes 0.38 s of live play. Keep the frame before
        # the original block so later touches can't invent a goal threat.
        if skill in _SAVES and after.touched and self.incoming is None:
            self.incoming = before
        if not success:
            return ""
        if skill == "pass_play" and size > 1:
            # Team success includes four live frames of controlled advancement
            # after reception. Only the solo retouch needs a free-flight check.
            return ""
        if skill == "joint_pass":
            # A live relay earns onward for either controlled reception OR
            # a projected shot. In the latter case verify the shot even
            # though onward is already true. Academy ends at this first win,
            # so the shared ball and spin still belong to the shooter's hit.
            if passing is None or passing.retained or passing.carried or not passing.shot:
                return ""
            shot = ground_flight(after, scored=after.scores[after.me.team] > before.scores[after.me.team])
            return "" if shot.scored else shot.reason
        threatened = skill not in _SAVES or (self.incoming is not None and _threat(self.incoming))
        flight = _clearance(skill, after, self.record and skill != "save")
        if not threatened:
            flight = replace(flight, direct=False, reason="The original shot would miss the goal")
        if skill != "save":
            self.flight = flight
        return flight.reason
