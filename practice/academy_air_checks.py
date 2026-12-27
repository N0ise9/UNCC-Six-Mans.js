"""Read-only milestones from the Academy's flight, movement and attack scorers.

Use the scorer's own event flags wherever possible. A launch, contact or
landing can satisfy one milestone without completing the whole sequence.
"""
from math import cos, dist, hypot, sin

import neural_air
import neural_attacks
import neural_movement


SKILLS = (*neural_air.SKILLS, *neural_attacks.SKILLS, *neural_movement.SKILLS)


def _when(reached, passed):
    return bool(passed) if reached else None


def _align(check, approach):
    check("Turn onto the intercept line · close at least 0.065 rad and finish under 0.16 rad off line",
          approach.aligned, "The turn did not reduce the starting error enough or left the car off line.")


def _read(check, task, before, after, other_touch):
    # The ball can reverse correctly even if the car never turns to meet it.
    # The scorer records task.rebound only when both conditions coincide.
    clean = not (after.touched or other_touch) and neural_air._rebounded(before, after)
    check("Get a clean backboard reversal at 740-1,760 uu high, within 2,850 uu of center",
          clean, "No untouched reversal from over 250 uu/s toward goal to over 120 uu/s away "
          "at the required height and position.")
    check("At the bounce, turn onto the intercept line by at least 0.065 rad and finish under 0.16 rad off line",
          _when(clean, task.rebound),
          "The ball rebounded cleanly, but the car was off line or had not turned enough at the bounce.")


def _rebound_contact(skill, task, before, after, other_touch, separated, sim):
    if other_touch:
        return "Another car touched the returning ball."
    if not after.touched:
        return "No finishing touch followed the rebound."
    gap = dist(after.me.pos, after.ball)
    if not separated or gap >= 520:
        return "The hit lacked a separate approach or ended at least 520 uu from the ball."
    if after.me.demolished:
        return "The car was demolished before the finishing touch."
    if after.me.pos[2] < 160 or after.ball[2] < 200:
        return "The car or ball dropped below the finish height."
    if after.me.grounded and not (
            skill in neural_air._TOUCHES and not before.me.grounded
            and neural_air._airborne_contact(sim._cars[task.slot].get_state(), after.me, gap)):
        return "The simulator reported grounding without a verified airborne wheel contact on the ball."
    return ""


def _flight(check, skill, task, before, after, success, other_touch, separated, sim):
    if skill == "flip_reset":
        check("Rotate wheels up · reduce the vertical up-axis component by at least 0.18",
              task.inverted >= .18, "The car did not actively rotate far enough toward the ball.")
        check("Settle within 210 uu · up-axis below −0.7 and spin under 3.9 rad/s",
              _when(task.inverted >= .18, task.settled),
              "The car was too far away, too upright or still spinning on approach.")
        check("Make a distinct ball contact after separating by more than 185 uu",
              task.contact >= 0, "No separate airborne contact was recorded.")
        check("Regain the flip within 205 uu of the ball",
              _when(task.contact >= 0 or task.acquired >= 0, task.acquired >= 0),
              "The simulator did not restore the flip close enough to the ball.")
        check("Confirm the airborne reset within 0.14 s of both events · exit spin under 3.6 rad/s",
              _when(task.acquired >= 0 and task.contact >= 0, task.reset),
              "The wheel reset, timing and controlled roll exit did not coincide.")
        return

    if skill == "backboard":
        _read(check, task, before, after, other_touch)
    else:
        _align(check, task.approach)
    if skill == "air_dribble":
        check("Cushion the ball at least 35 uu above the car · forward speed ≥ 250 uu/s, velocity gap ≤ 800 uu/s",
              _when(task.approach.aligned or after.touched, task.count >= 1),
              "No first touch kept the ball above the car and moving forward within the speed limit.")
        check("Connect a second touch · separate by over 185 uu, stay within 445 uu and use at least 3 boost",
              _when(task.count >= 1, task.count >= 2),
              "The follow-up lost control, separation or powered pursuit.")
        check("Connect a third controlled touch without landing",
              _when(task.count >= 2, task.count >= 3),
              "The airborne carry ended before the third distinct touch.")
        check("Carry the ball at least 300 uu upfield over at least 0.48 s by a qualifying touch",
              _when(task.count >= 3, success),
              "The carry fell short of the required duration or forward distance.")
        return

    setup = neural_air._TOUCHES.get(skill, 1) - 1
    if setup:
        touches = "touch" if setup == 1 else "touches"
        check(f"Make exactly {setup} separate setup {touches} before the rebound · each at ≥ 350 uu/s upfield",
              _when(task.approach.aligned or after.touched,
                    task.count == setup and not task.extra_setup and (task.rebound or task.closed)),
              "An extra setup touch occurred before the rebound." if task.extra_setup else
              "Too few setup touches met the separation, flight and forward-speed rules.")
        check("Read a clean backboard reversal · 740–1,760 uu high, within 2,850 uu of center",
              _when(task.count >= setup, task.rebound),
              "The ball must reverse from over 250 uu/s toward goal to over 120 uu/s away from goal.")
    if setup > 1:
        # The last setup touch can leave the car on the rebound line.
        # The scorer allows coasting from that touch into the finish.
        check("Spend at least 3 boost between each pair of setup touches",
              _when(task.count >= setup-1 or (task.count and task.closed and task.follow < 3), task.follow >= 3),
              "Powered pursuit fell short of 3 boost between setup touches.")
    else:
        check("Spend at least 3 boost pursuing the finish between contacts",
              _when(task.count >= setup, task.follow >= 3),
              "Powered pursuit fell short of 3 boost before the finishing touch.")
    reason = _rebound_contact(skill, task, before, after, other_touch, separated, sim) if task.rebound else ""
    check("Finish the rebound with a distinct airborne hit · separate by >185 uu, car ≥160 uu and ball ≥200 uu high",
          _when(task.rebound, not reason), reason)
    return task.rebound and not reason


def _movement(check, skill, task, after):
    if skill == "air_control":
        check("Use air roll to reduce the roll angle by more than 0.03 rad in one step",
              task.corrected_roll, "The car did not actively roll toward upright.")
        check("Hold aim for 3 steps · alignment > 0.93, roll under 0.45 rad and spin under 2.75 rad/s",
              _when(task.corrected_roll, task.stable >= 3),
              "Aim or rotation left the allowed range before three consecutive steps.")
        check("Boost for at least 2 steps while aligned",
              _when(task.stable > 0, task.boosted >= 2),
              "The stable approach included fewer than two boost inputs with fuel left.")
        check("Hit the ball upfield at over 550 uu/s while airborne",
              _when(task.stable > 0 or after.touched, after.touched and not after.me.grounded
                    and after.me.direction * after.velocity[1] > 550),
              "There was no airborne hit with enough forward ball speed.")
        return
    flipped = task.flip is not None
    if skill == "wave_dash":
        check("Start in flight or jump from the ground by 0.55 s and release jump in the air",
              not task.ground_wave or task.released,
              "No ground takeoff by 0.55 s." if task.jump is None else "Jump stayed held after takeoff.")
        check("Raise the nose by more than 0.02 rad in one airborne step",
              task.pitched_up, "The car never pitched up enough before the dodge.")
        check("Dodge forward below 57 uu while falling faster than 40 uu/s · pitch above 0.08 rad, gain over 290 uu/s",
              _when(task.pitched_up, flipped),
              "The dodge missed the descent window, nose angle or forward speed gain.")
        check("Land within 0.2 s of the dodge with at least 235 uu/s more upfield speed than at the start",
              _when(flipped, task.stable > 0),
              "The car missed the landing window, lost speed or touched down off balance.")
    else:
        reverse = skill == "half_flip"
        check("Jump by 0.55 s" + (" while reversing at ≥ 250 uu/s" if reverse else ""),
              task.jump is not None, "No valid jump was recorded in the opening 0.55 s.")
        check(("Backflip" if reverse else "Dodge diagonally forward") + " within 0.35 s of jumping",
              _when(task.jump is not None, flipped),
              "The simulator did not register the required dodge direction and timing.")
        check("Cancel the flip within " + ("0.41 s" if reverse else "0.14 s"),
              _when(flipped, task.cancel), "The opposite pitch input missed the flip-cancel window.")
        if not reverse:
            check("Boost for 3 airborne steps and reach supersonic at over 2,050 uu/s upfield before 0.75 s after the flip",
                  _when(flipped, task.fast), "The boost count or supersonic speed target was missed.")
    pace = {"half_flip": "gain ≥ 90 uu/s", "speed_flip": "maintain ≥ 1,800 uu/s", "wave_dash": "gain ≥ 235 uu/s"}
    check(f"Land for {task.landing_steps} steps facing upfield · pitch ≤ 0.22 rad, roll ≤ 0.25 rad, " + pace[skill],
          _when(flipped, task.stable >= task.landing_steps),
          "The car did not hold a level, forward landing at the required speed.")


def _landing(check, skill, task):
    check("Jump off the ground", task.jump is not None, "The simulator did not register a takeoff.")
    diagonal = skill == "diagonal_flip"
    check(("Dodge diagonally forward" if diagonal else "Dodge sideways") + " · gain over 130 uu/s toward the target side",
          _when(task.jump is not None, task.diagonal if diagonal else task.lateral),
          "The dodge direction or change in sideways velocity did not qualify.")
    check("Land at least 175 uu sideways with upfield speed ≥ 500 uu/s · pitch ≤ 0.24 rad, roll ≤ 0.28 rad",
          _when(task.flip is not None, task.landed >= 1),
          "The landing missed the distance, direction, speed or balance limits.")
    check("Hold that landing for 2 steps by 2.3 s without touching the ball",
          _when(task.landed >= 1, task.landed >= 2),
          "The second grounded step did not preserve the landing before time ran out.")


def _catch(check, task, after):
    caught = task.caught_at is not None
    check("Actively drive before the first contact", task.approaching,
          "No throttle, steering or boost was applied before the first touch.")
    check("Catch the ball falling at ≥ 220 uu/s · horizontal velocity gap ≤ 450 uu/s",
          _when(task.approaching or after.touched, caught),
          "No first contact matched the required drop speed and approach.")
    check("Make 2 active corrections · required slip reduction is 25% of the gap, limited to 1–10 uu/s",
          _when(caught, task.corrections >= 2),
          "Fewer than two active corrections reduced slip by the required amount.")
    check("Stay within 40 uu horizontally with slip under 65 uu/s for 6 consecutive steps",
          _when(caught, task.matched >= 6),
          "Ball position or speed did not stay matched for six steps.")
    check("Hold for ≥ 0.72 s with renewed contact · car over 260 uu/s upfield, ball vertical speed under 115 uu/s",
          _when(caught, caught and after.time - task.caught_at >= .72 and task.supported
                and after.me.direction * after.me.vel[1] > 260 and abs(after.velocity[2]) < 115),
          "No follow-up contact met the hold duration and car and ball speed targets.")


def _rise(check, skill, task, after):
    fast = skill == "fast_aerial"
    check("Jump off the ground", task.jump is not None, "The simulator did not register a takeoff.")
    check("Use a second jump within " + ("0.4 s" if fast else "0.65 s without boosting"),
          _when(task.jump is not None, task.double is not None and task.jump is not None
                and task.double - task.jump <= (.4 if fast else .65) and (fast or not task.boosted)),
          "The second jump was missing, late or replaced by a dodge." if fast else
          "The second jump was missing, late, replaced by a dodge or assisted by boost.")
    if fast:
        check("Boost for at least 0.33 s · pitch over 0.3 rad and climb faster than 170 uu/s at contact",
              _when(task.double is not None, after.touched and task.boosted >= .33
                    and after.me.pitch > .3 and after.me.vel[2] > 170),
              "The car lacked powered lift or nose angle at contact.")
    height, limit = (545, 1.45) if fast else (225, 1.1)
    check(f"Touch above {height} uu of car height by {limit} s",
          _when(task.double is not None, after.touched and after.time <= limit and after.me.pos[2] > height),
          "The car did not make contact above the required height in time.")
    check("Send the ball upfield at over 450 uu/s", _when(after.touched, after.me.direction * after.velocity[1] > 450),
          "The touch lacked forward ball speed.")


def _shot(check, skill, t, before, after, success):
    m, old = after.me, before.me
    hit = after.touched and t.strike_at in (None, after.time)
    recent = t.flip is not None and 0 <= after.time - t.flip < .42
    if skill == "power_shot":
        check("Jump and strike in the air after moving sideways over 65 uu",
              _when(t.jump is not None or hit, hit and t.jump is not None and not m.grounded
                    and abs(m.pos[0] - t.start.me.pos[0]) > 65),
              "No airborne strike followed enough sideways movement.")
        check("Approach at over 1,450 uu/s", _when(hit, hypot(*old.vel) > 1450),
              "Car speed was too low just before impact.")
        check("Launch at ≥ 2,050 + 530 × scenario difficulty (0–1) uu/s · change ball velocity by ≥ 1,600 uu/s",
              _when(hit, hypot(*after.velocity) >= 2050 + 530*t.level and dist(before.velocity, after.velocity) >= 1600),
              "The ball left too slowly or the hit changed its velocity too little.")
    elif skill == "air_roll_shot":
        check("Air roll over 0.55 rad and boost for at least 0.13 s",
              abs(t.roll) > .55 and t.boosted >= .13, "The approach lacked active roll or boost.")
        lateral = (before.ball[1] - old.pos[1]) * cos(old.yaw) - (before.ball[0] - old.pos[0]) * sin(old.yaw)
        check("Bank toward the ball · roll between 0.55 and 2.55 rad before contact",
              _when(hit, lateral * sin(old.roll) > 0 and .55 < abs(old.roll) < 2.55),
              "The bank angle or direction missed the ball-side target.")
        check("Hit above 245 uu · upfield alignment over 0.994, spin under 2.5 rad/s",
              _when(hit, m.pos[2] > 245 and old.direction * sin(old.yaw) > .994 and hypot(*old.angular) < 2.5),
              "The car was too low, off line or spinning too quickly.")
    elif skill == "reverse_aerial":
        check("Roll over 1 rad and boost upside down for more than 0.18 s",
              abs(t.roll) > 1 and t.inverted > .18, "The inverted boost or controlled roll fell short.")
        check("Strike above 300 uu while inverted · up-axis below −0.65, approach spin under 4.8 rad/s",
              _when(hit, m.pos[2] > 300 and cos(m.roll)*cos(m.pitch) < -.65 and hypot(*old.angular) < 4.8),
              "The strike missed the height, inversion or rotation limits.")
    elif skill == "flip_shot":
        _align(check, t.approach)
        check("Jump and dodge forward into the hit · contact less than 0.42 s after dodging",
              _when(t.approach.aligned, hit and t.jump is not None and t.forward and recent),
              "No forward dodge connected inside the timing window.")
    elif skill == "wall_shot":
        check("Jump from the side wall · over 4,050 uu from center and above 280 uu",
              t.wall and t.jump is not None, "The jump did not start on the required wall surface.")
        check("Pitch inward before contact and point away from the wall",
              _when(t.jump is not None, hit and t.turned_in and t.side * cos(old.yaw) < -.07),
              "The car did not turn in and face away from the wall at contact.")
        check("Strike in the air before 1.65 s · above 245 uu and over 3,550 uu from the center line",
              _when(t.jump is not None, hit and not m.grounded and after.time < 1.65
                    and m.pos[2] > 245 and abs(m.pos[0]) > 3550),
              "The strike missed the time, height or wall position window.")
    elif skill == "hook_shot":
        check("Stay grounded without jumping · strike below 35 uu at over 980 uu/s",
              _when(hit, m.grounded and m.pos[2] < 35 and t.jump is None and hypot(*m.vel[:2]) > 980),
              "The car was airborne, too high or too slow at the strike.")
        check("Turn through the shot · starting alignment below 0.85 and upfield alignment over 0.85 at contact",
              _when(hit, cos(m.yaw - t.start.me.yaw) < .85 and sin(m.yaw) * m.direction > .85),
              "The turn was too shallow or the exit faced away from the upfield line.")
    elif skill == "ceiling_shot":
        check("Drop from the ceiling above 2,000 uu without jumping and keep the dodge",
              t.detached and t.jump is None, "The car did not detach with its dodge available.")
        check("Strike above 460 uu less than 0.42 s after dodging",
              _when(t.detached, hit and recent and m.pos[2] > 460),
              "The dodge missed the airborne contact window.")
    elif skill == "doomsee":
        check("Jump from the backboard above 280 uu", t.wall and t.jump is not None,
              "The jump did not start on the attacking backboard.")
        check("Hit in the air within 1,130 uu of center, past 4,310 uu upfield and under 0.42 s after dodging",
              _when(t.jump is not None, hit and recent and not m.grounded and m.direction*m.pos[1] > 4310
                    and abs(m.pos[0]) < 1130),
              "The airborne hit missed the post area or dodge timing.")
    minimum = 220 if skill == "doomsee" else 500
    check(f"Send the ball upfield at ≥ {minimum} uu/s on the first hit",
          _when(hit, m.direction * after.velocity[1] >= minimum),
          "The first hit lacked forward ball speed.")
    check("Score with the same shot within 3.5 s, with no further touches",
          _when(t.strike_at is not None, success),
          "The shot did not score in time without another touch.")


def observe(check, skill, task, before, after, command, success, *, other_touch=False, separated=False, sim=None):
    """Report each milestone independently. Only the native judge decides completion."""
    if skill in neural_air.SKILLS:
        return _flight(check, skill, task, before, after, success, other_touch, separated, sim)
    elif skill in neural_movement.SKILLS:
        _movement(check, skill, task, after)
    elif skill in ("diagonal_flip", "dodge"):
        _landing(check, skill, task)
    elif skill == "catch":
        _catch(check, task, after)
    elif skill in ("double_jump", "fast_aerial"):
        _rise(check, skill, task, after)
    elif skill in neural_attacks.SKILLS:
        _shot(check, skill, task, before, after, success)
