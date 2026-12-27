"""Read-only evidence for the latest Academy development test.

An attempt can reach a milestone without completing the whole sequence. Keep
that distinct from the official grade. Never use these observations as labels
for learning, or combine steps from different starts to certify a maneuver.
"""
from collections import Counter
from math import cos, dist, hypot, sin

import academy_air_checks
import academy_tactic_checks
import academy_trick_checks
import neural_ground
import neural_trials


class Execution:
    """Record each requirement once per start, even if it spans many ticks."""

    def __init__(self, skill):
        self.skill = skill
        self.rows = {}
        self.touched = False
        self.collision = None
        self.separated = False
        self.rebound_contact = False

    def bump(self, arena, bumper, victim, is_demo, data):
        # RocketSim can report the same contact from both directions.
        # Report context, never award or deduct points for an impact.
        if data in (bumper.id, victim.id):
            if is_demo and data == victim.id:
                self.collision = "a demolition"
            elif self.collision is None:
                self.collision = "a car collision"

    def check(self, label, condition, reason):
        # None = the relevant event never happened. A failed measurement
        # may improve later in this play, e.g. during a continuous hold.
        state = 0 if condition is None else 2 if condition else 1
        if label not in self.rows or state >= self.rows[label][0]:
            self.rows[label] = (state, reason)

    def observe(self, sim, drill, passing, trial, before, after, command, success):
        check, skill = self.check, self.skill
        old, frame = before[0], after[0]
        if drill:
            check(f"Actively control the car on at least {drill.required_inputs} decision"
                  + ("s" if drill.required_inputs > 1 else ""),
                  drill.inputs >= drill.required_inputs and not drill.passive_finish,
                  "Too few effective inputs before the attempt ended")
        task = drill.task if drill else passing
        if skill in neural_ground.SKILLS or skill in neural_trials.SKILLS:
            first = frame.touched and not self.touched
            if skill != "recovery" and not self.touched:
                other = any(car.touched for car in after[1:])
                if skill == "kickoff":
                    other = trial.beaten or any(car.touched for car in after[2::2]) or (other and not first)
                reason = ("Another car reached the ball earlier in this decision" if skill == "kickoff" and trial.beaten else
                          "Another car also touched within the same 1/15 s decision" if first and other else
                          "A teammate got there first" if any(f.touched for f in after[2::2]) else
                          "An opponent got there first" if other else "No contact before the attempt ended")
                check("Reach the ball first or tie the opponent" if skill == "kickoff" else "Make the first uncontested touch",
                      first and not other, reason)
                if first or other:
                    self.touched = True
            if trial:
                _core(check, skill, trial, old, frame, first, success, self.collision)
            else:
                # A second impact in the same interval changes the outgoing
                # ball. Do not diagnose the resulting shot as the learner's.
                # Pacing and control reject a hard initial hit *before* marking
                # contact. Show its measured failure instead of "unreached".
                measured = first and (task.contact or (skill in ("pacing", "control")
                                                       and not any(f.touched for f in after[1:])))
                _ground(check, skill, task, old, frame, command, measured, success)
                if skill in neural_ground.FLICKS:
                    other = any(f.touched for f in after[1:])
                    check("Keep the ball uncontested through the flick",
                          not other if task.contact and (other or task.closed) else None,
                          "A teammate touched the ball during the carry or release" if any(
                              f.touched for f in after[2::2]) else
                          "An opponent touched the ball during the carry or release")
        elif skill in academy_air_checks.SKILLS:
            contact = academy_air_checks.observe(check, skill, task, old, frame, command, success,
                                                other_touch=any(c.touched for c in after[1:]),
                                                separated=self.separated, sim=sim)
            # The scorer clears separation on the hit. Keep the value it
            # saw at the beginning of the next decision for diagnostics.
            self.separated = getattr(task, "separated", False)
            self.rebound_contact |= bool(contact)
        elif skill in academy_trick_checks.SKILLS:
            academy_trick_checks.observe(check, skill, task, old, frame, command, success, sim=sim)
        else:
            academy_tactic_checks.observe(check, skill, task, old, frame, command, success)


def summarize(trials, minimum, radius, deadline):
    """Send counts and measured shortfalls only. The optimizer never sees them."""
    labels = dict.fromkeys(label for t in trials for label in t["checks"])
    checks = []
    for label in labels:
        marks = [t["checks"].get(label, (0, "")) for t in trials]
        failures = Counter(reason for status, reason in marks if status == 1)
        checks.append(dict(target=label, passed=sum(status == 2 for status, _ in marks),
                           unreached=sum(status == 0 for status, _ in marks),
                           misses=[dict(reason=why, count=n) for why, n in failures.most_common()]))
    difficulty = [t["difficulty"] for t in trials]
    averages = {}
    for key, field, limit, upper in (("precision", "error", radius, True), ("speed", "seconds", deadline, True),
                                     ("efficiency", "efficiency", minimum, False),
                                     ("stability", "stability", minimum, False)):
        misses = [t[field] for t in trials if t["success"] and
                  (t[field] > limit if upper else t[field] < limit)]
        if misses:
            averages[key] = float(sum(misses) / len(misses))
    return dict(checks=checks, minimum=minimum, difficulty=[min(difficulty), max(difficulty)], averages=averages)


def _core(check, skill, t, before, after, first, success, collision=None):
    car = after.me
    forward = after.velocity[1] * car.direction
    if skill == "recovery":
        check("Right the car in the air by at least 0.5 on the upright scale", t.adjusted,
              "Airborne pitch and roll corrections fell short")
        contacts = [s for s in (collision, "ball contact" if t.contacted_ball else None) if s]
        impact = " after " + " and ".join(contacts) if contacts else ""
        roof = t.recovery_failure == "roof"
        bounce = t.recovery_failure == "bounce"
        interrupted = car.demolished and t.landing is None
        check("Before the first wheel lands, be upright > 0.92 with horizontal spin < 3 rad/s "
              "and total spin < 3.6 rad/s while coasting or countering roll",
              False if roof or interrupted else t.stable if t.landing is not None or bounce else None,
              "Demolished before landing" if interrupted else
              ("The car came down roof first" if roof else "Unstable tilt or spin before wheel contact") + impact)
        check("Land within 0.35 rad pitch and 0.4 rad roll",
              abs(car.pitch) <= .35 and abs(car.roll) <= .4 if t.landing == after.time - t.start.time else None,
              "The wheels did not land level enough" + impact)
        settled = t.landing is not None and after.time - t.start.time - t.landing >= .13
        check("Stay grounded continuously for 0.13 s",
              False if bounce or (car.demolished and t.landing is not None) else True if settled else None,
              "Demolished during the exit" if car.demolished else "The car bounced off the ground" + impact)
        check("Exit within 3 s below 45 uu, pitch and roll under 0.2 rad and forward speed "
              "above 350 uu/s and 70% of flat speed",
              success if settled and not bounce else None, "The exit was late, slow, tilted or sideways" + impact)
        return
    if skill == "kickoff":
        check("Spend boost and either steer into the play or jump", t.accelerated and (t.adjusted or t.launched),
              "Missing effective boost or a steering or jump action")
        check("By 2.8 s, end kickoff with > 300 uu/s upfield or the ball > 350 uu across midfield",
              t.contact is not None if after.touched else None, "The start, timing or first deflection failed the kickoff check")
        check("Keep the ball over midfield at 0.39 s after contact or score",
              success if t.contact is not None else None, "The reply stopped the attack or another teammate took over")
        return
    if skill == "ground":
        check("Steer before contact to turn ≥ 0.003 rad and vary steering magnitude by ≥ 0.01",
              t.adjusted, "The approach lacked a controlled turn or steering adjustment")
    else:
        check("Adjust the car with an effective steering or air input", t.adjusted,
              "No qualifying turn or air adjustment")
    check("Touch between 0.2 and 3.5 s", .2 <= after.time-t.start.time <= 3.5 if first else None,
          "First touch outside the time window")
    check("Change ball velocity by at least 250 uu/s", dist(before.velocity, after.velocity) >= 250 if first else None,
          "The first touch changed ball velocity too little")
    if skill == "aerial":
        check("Use boost, launch if grounded and aim in the air or turn before contact",
              t.accelerated and (not t.start.me.grounded or t.launched) and (t.aimed or t.peak_turn > .12),
              "Missing acceleration, takeoff or an aimed approach")
        check("Hit while airborne above 220 uu with the ball above 320 uu",
              not car.grounded and car.pos[2] > 220 and after.ball[2] > 320 if first else None,
              "The car was grounded or the aerial hit was too low")
        check("Send the ball upfield above 300 uu/s", forward > 300 if first else None, "Too little upfield speed")
    elif skill == "wall":
        check("Approach above 210 uu and more than 3,650 uu sideways from center",
              abs(before.me.pos[0]) > 3650 and before.me.pos[2] > 210 if first else None,
              "The approach was too low or too far off the wall")
        check("Hit above 240 uu on the wall with the ball above 230 uu",
              abs(car.pos[0]) > 3700 and car.pos[2] > 240 and after.ball[2] > 230 if first else None,
              "Contact missed the required wall position or height")
        check("Send the ball upfield above 650 uu/s", forward > 650 if first else None, "Too little upfield speed")
    elif skill == "defense":
        check("Move sideways more than 130 uu and intercept a shot coming in above 600 uu/s",
              abs(car.pos[0]-t.start.me.pos[0]) > 130 and before.velocity[1]*car.direction < -600 if first else None,
              "Insufficient lateral movement or incoming speed")
        check("Clear above 350 uu/s upfield or above 700 uu/s sideways beyond the 1,100 uu danger lane",
              neural_trials.skill_success(skill, t.start, after, True) if first else None,
              "The clearance stayed too slow or too central")
    else:
        check("Drive before contact with throttle magnitude > 0.1 or powered boost",
              t.driven, "No active ground approach")
        check("Drive into the shot without jumping · car below 45 uu before impact, car < 160 and ball < 320 at impact",
              t.ground_hit if t.flight else None, "Jumped or hit above the ground-shot limit")
        check("Send the ball toward the opponent's goal above 700 uu/s upfield",
              forward > 700 if t.flight else None, "The first hit lacked upfield speed")
        check("Score directly within 6 s of contact in unopposed flight · floor bounces allowed",
              t.flight.direct if t.flight else None, t.flight.reason if t.flight else "")


def _ground(check, skill, task, before, after, command, first, success):
    car = after.me
    fwd = car.direction * after.velocity[1]
    if skill != "ground_dribble":
        minimum = .06 if skill in neural_ground.FLICKS else .12
        check(f"Drive on the ground for at least {minimum} s before the first hit",
              task.driving >= minimum, "The car had too little active ground input")
    if skill in ("control", "ground_dribble", "pacing", *neural_ground.FLICKS):
        _possession(check, skill, task, before, after, first, success)
        return
    if skill in ("car_control", "powerslide"):
        if skill == "powerslide":
            held = task.slide >= neural_ground.SLIDE_HOLD
            check(f"Hold handbrake and steer toward the ball for ≥ {neural_ground.SLIDE_HOLD} s "
                  f"above {neural_ground.SLIDE_SPEED:g} uu/s with yaw speed > {neural_ground.SLIDE_YAW} rad/s",
                  held, "No continuous handbrake turn at the required speed")
            check(f"Slide sideways at ≥ {neural_ground.SLIDE_LATERAL:g} uu/s with ≥ {neural_ground.SLIDE_ANGLE}° "
                  f"between facing and travel for ≥ {neural_ground.SLIDE_HOLD} s",
                  task.drifted if held else None, "The tires barely slipped or the skid was too short")
            check(f"Turn travel and facing ≥ 90° before grip returns, moving ≥ {neural_ground.SLIDE_SPEED:g} uu/s "
                  "toward the turn",
                  task.redirected if task.drifted else None, "The slide ended before the car changed direction")
            check(f"Complete the pivot within {neural_ground.SLIDE_WIDTH:g} uu sideways and "
                  f"{neural_ground.SLIDE_DEPTH:g} uu along the starting line",
                  task.slid if task.redirected else None, "The car drove too wide an arc before turning")
            check("Release the handbrake and recover grip on the ground before contact",
                  task.released_slide if task.slid else None, "Grip did not return after the slide")
            check("Complete a turn over 84.26° from both spawn and slide entry by contact",
                  cos(car.yaw-task.start.me.yaw) < .10 and cos(car.yaw-task.pivot) < .10
                  if first and task.slid else None, "The turn was too shallow")
        moving = car.vel[0]*cos(car.yaw) + car.vel[1]*sin(car.yaw)
        check("Face the ball with alignment > 0.90 and yaw speed < 2.6 rad/s",
              neural_ground._aligned(car, after.ball) > .9 and abs(car.angular[2]) < 2.6 if first else None,
              "The car faced off target or was still spinning")
        check("Hit on the ground by 2.8 s with forward car speed > 740 uu/s",
              car.grounded and after.time <= 2.8 and moving > 740 if first else None,
              "The car was airborne, late or moving too slowly")
        check("Send the ball upfield above 450 uu/s", fwd > 450 if first else None, "Too little upfield speed")
        return
    check("Steer through at least 0.08 rad of ground turn by contact",
          task.turn >= .08, "Not enough steering-induced turn on the approach")
    if skill in ("speed", "boost", "pathing"):
        check("Send the ball upfield at least 600 uu/s on the first hit", fwd >= 600 if first else None,
              "First hit sent the ball too slowly upfield or in the wrong direction")
        if skill == "pathing":
            check("Keep direct displacement ≥ 94% of distance driven",
                  dist(task.start.me.pos, car.pos) >= .94 * task.path if first and task.contact else None,
                  "The approach took too long a route to the intercept")
            check("Make contact by 2.12 s + 0.52 s × difficulty", after.time <= 2.12+.52*task.level if first else None,
                  "Arrived after the intercept deadline")
        elif skill == "speed":
            check("Approach at ≥ 1,850 + 300 × difficulty uu/s",
                  hypot(*before.me.vel[:2]) >= 1850+300*task.level if first else None,
                  "The car was too slow just before the hit")
            check("Make contact by 1.58 s + 0.20 s × difficulty", after.time <= 1.58+.2*task.level if first else None,
                  "Arrived after the sprint deadline")
        else:
            check("Boost on the ground over 300 units out, with ≥ 0.95 alignment and a speed gain over 20 uu/s",
                  task.accelerated, "There was no effective boost acceleration toward the ball before contact")
            check("Finish the boost burn before contact, spend ≤ 13 points and keep ≥ 18",
                  not command.boost and not task.burning and task.used <= 13 and car.boost >= 18
                  if first and task.contact else None,
                  "Boost was still burning, spending was too high or reserves were too low")
            check("Make contact by 1.93 s + 0.45 s × difficulty",
                  after.time-task.start.time <= 1.93+.45*task.level if first else None, "Arrived too late")
    else:
        if first:
            old = before.me
            rolling = old.vel[0]*cos(old.yaw)+old.vel[1]*sin(old.yaw)
            aligned = abs(rolling) >= .7*hypot(*old.vel[:2]) and abs(neural_ground._aligned(old, before.ball)) >= .4
        check("Line up at least 70% of speed with the car axis and ≥ 0.4 alignment with the ball",
              aligned if first else None, "Approached the hit too far sideways")
        if skill == "direction":
            check("Hit above 750 uu/s upfield", fwd > 750 if first else None, "Too little upfield speed")
            check("Send the ball toward the open side at > 32% and < 100% of upfield speed",
                  .32*fwd < task.side*after.velocity[0] < fwd if first else None, "The touch missed the open lane")
        elif skill == "placement":
            check("Score in one touch at least 300 uu toward the open post at the line and at scoring",
                  success if task.contact else None, "The shot missed or only reached the open side inside the net")
        else:
            check("Deflect a threatening shot by more than 550 uu/s", task.saving if task.contact else None,
                  "The first hit missed the threat or changed velocity too little")
            check("Keep the ball safe for ≥ 0.38 s upfield or moving out past 1,100 uu to the side",
                  success if task.saving else None, "The clearance did not stay safe long enough")


def _possession(check, skill, task, before, after, first, success):
    if skill in ("control", "pacing"):
        limit = 450 if skill == "pacing" else 490
        check("Turn to reduce sideways speed mismatch below 65% of the initial ball speed across the field",
              task.tracking, "Too much lateral slip before the first touch")
        check(f"Meet the ball with horizontal speed mismatch ≤ {limit} uu/s",
              dist(before.me.vel[:2], before.velocity[:2]) <= limit if first else None, "First touch was too hard")
    carry = skill not in ("pacing", "control")
    check("Control the carry within 98 uu with the ball at 122 to under 215 uu high" if carry
          else "Stay within 260 uu with the ball below 215 uu and relative speed under 450 uu/s",
          task.hold_start is not None if task.contact else None, "No controlled run began close enough to a touch")
    if skill in neural_ground.FLICKS:
        check("Carry for ≥ 0.19 s and over 75 uu with drive input ≥ 0.06 s",
              task.loaded if task.hold_start else None, "The carry broke before the flick was loaded")
        check("Jump from the carry and dodge within 0.85 s", task.angle is not None if task.loaded else None,
              "No valid airborne dodge after the jump")
        if skill == "delayed_flick":
            check("Wait ≥ 0.4 s before dodging", task.delay >= .4 if task.angle is not None else None,
                  "Dodged too soon after takeoff")
        elif skill in ("flick_45", "flick_90"):
            diagonal = skill == "flick_45"
            check("Turn 0.51 to under 1.05 rad before the dodge" if diagonal else "Turn 1.31 to 1.83 rad before the dodge",
                  (.51 <= task.angle < 1.05 if diagonal else 1.31 <= task.angle <= 1.83) if task.angle is not None else None,
                  "The car turned outside the required range")
        check("Hit the ball within 0.25 s of the dodge",
              task.flick_impact is not None if task.angle is not None else None,
              "No uncontested launch touch before the window closed")
        # A dodge can produce multiple contacts. Only compare the same
        # final impact on all three axes, never the best of separate hits.
        impact = task.flick_impact if task.closed else None
        targets = (("Lift the ball", "The launch was too low"),
                   ("Send the ball upfield", "The ball lacked upfield speed"),
                   ("Change ball velocity", "The touch changed ball velocity too little"))
        for i, ((label, reason), limit) in enumerate(zip(targets, neural_ground.FLICK_LAUNCH)):
            check(f"{label} by > {limit:,} uu/s" if i == 2 else f"{label} at > {limit:,} uu/s",
                  impact[i] > limit if impact is not None else None, reason)
        return
    if skill == "pacing":
        check(f"Match horizontal velocity within {neural_ground.PACE_SLIP:g} uu/s for 2 consecutive decisions",
              task.matched >= 2 if task.hold_start else None, "Speed did not settle over consecutive decisions")
        check("Adjust the pedal by > 0.1 after contact or stay speed-matched throughout the hold",
              (task.pace_adjusted or (task.held >= neural_ground.PACE_HOLD and task.matched > round(task.held*15)))
              if task.hold_start else None, "No pedal adjustment after a speed mismatch")
        check(f"Hold ≥ {neural_ground.PACE_HOLD} s and travel > 165 uu before 2.3 s with drive input ≥ 0.12 s",
              success if task.hold_start else None, "Could not sustain control at the required pace")
        return
    check("Hold for ≥ 0.60 s + 0.80 s × difficulty" if carry else "Hold for ≥ 0.45 s + 0.55 s × difficulty",
          task.held >= (.60+.80*task.level if carry else .45+.55*task.level) if task.hold_start else None,
          "Lost control before the hold time was met")
    travel = (after.ball[1]-task.hold_start[1])*after.me.direction if task.hold_start else None
    check("Carry at least 320 + 400 × difficulty uu" if carry else "Advance at least 180 + 300 × difficulty uu",
          travel >= (320+400*task.level if carry else 180+300*task.level) if travel is not None else None,
          "Controlled travel fell short")
    check("Keep driving for ≥ 0.18 s during control", task.following >= .18 if task.hold_start else None,
          "Too little throttle or boost during continuous control")
    if carry:
        check("Touch the ball again at least 0.23 s into the carry", task.rebalanced if task.hold_start else None,
              "No timely balancing touch")
    else:
        check("Finish the hold with a playable next touch within 260 uu after 0.35 s of projected travel",
              success if task.hold_start else None, "The full hold broke or the ball was escaping at the end")
