"""Read native tactical drill milestones after each development-test decision."""
from math import cos, dist, hypot, sin

import neural_awareness
import neural_tactics
from academy_deflections import requirement


SKILLS = (*neural_awareness.SKILLS, *neural_tactics.SKILLS, "joint_pass")


def _turn(check, task):
    check("Turn on the ground with steering above 0.2 and yaw speed above 0.2 rad/s",
          task.turned, "Steering and yaw speed never cleared both thresholds together on the ground.")


def _awareness(check, skill, task, before, after):
    me, d = after.me, after.me.direction
    cue = task.cue is not None
    response = task.response is not None
    if skill == "demo":
        _turn(check, task)
        hit = (me.id, after.others[0].id) in task.demos
        check("Demolish the designated opponent yourself", hit,
              "No demolition of the target was credited to Norm.")
        check("Make the demolition within 2.2 s", after.time <= 2.2 if hit else None,
              "The demolition came after 2.2 s.")
    elif skill == "avoid_demo":
        check("Face a collision course closing above 800 uu/s with less than 0.9 s to impact",
              cue, "The pursuer must exceed 2,180 uu/s and project a miss under 85 units while Norm is grounded.")
        check("Jump or steer away with less than 0.55 s to impact", task.evaded if cue else None,
              "No takeoff or steering above 0.25 with sideways speed over 100 uu/s in the escape window.")
        check("Let the pursuer pass by over 110 units within 1.4 s of the threat",
              response if task.evaded else None,
              "The escape needed height over 75 or a lateral gap over 100 that changed by over 80 units.")
        _turn(check, task)
        check("Return on the ground at over 400 uu/s toward the ball on a line less than 130 units off",
              task.success if response else None,
              "The return must settle within 1,300 units of the ball, more than 0.2 s and at most 1.9 s after evading.")
    elif skill == "fake":
        check("Approach above 780 uu/s within 130 units sideways from over 190 units behind the ball",
              cue, "The attack must draw the jump inside the start’s 380–440 unit limit with the defender over 470 units away.")
        check("Brake or use the handbrake before touching the ball", task.braked if cue else None,
              "No throttle below −0.25 or handbrake input registered after the approach.")
        check("Lose over 260 uu/s of forward speed while the defender is airborne",
              response if task.braked else None, "The slowdown and the defender’s jump did not coincide before contact.")
        check("Touch underneath a defender above 160 units and send the ball forward above 450 uu/s",
              task.touch is not None if response else None, "No qualifying touch came before the ball passed the defender.")
        check("Push the ball over 160 units past the defender while staying within 850 units",
              task.success if task.touch is not None else None,
              "The escape needed over 450 uu/s upfield within 1.6 s of the fake, without interference.")
    elif skill == "reaction":
        check("Wait for the opponent to change the ball’s sideways velocity by over 320 uu/s",
              cue, "The required deflection did not occur before Norm touched the ball or the attempt ended.")
        check("Steer into the deflection within the start’s 0.34–0.60 s response window",
              response if cue else None,
              "Both steering into the new lane and the change from the previous input must exceed 0.25.")
        contact = response and after.time > task.response and after.touched
        check("Gain over 90 uu/s sideways toward the deflection before contact",
              task.side * (before.me.vel[0] - task.cue_vx) > 90 if contact else None,
              "The car did not pick up enough speed toward the deflection before the touch.")
        check("Send the ball upfield above 100 uu/s within 2.6 s of the deflection",
              after.velocity[1] * d > 100 and after.time - task.cue <= 2.6 if contact else None,
              "The touch came too late or the ball left without enough forward speed.")
    elif skill == "trajectory":
        _turn(check, task)
        check("Wait for the side-wall rebound from over 500 uu/s outward to over 300 uu/s inward",
              cue, "No qualifying rebound occurred beyond 3,800 units sideways before contact.")
        side = 1 if before.ball[0] > 0 else -1
        check("Move toward the wall at 100 uu/s or faster just before the rebound",
              before.me.vel[0] * side >= 100 if task.cue == after.time else None,
              "Norm was too slow toward the wall before the ball reversed direction.")
        check("Hit the rebound upfield above 350 uu/s within 2.3 s",
              after.velocity[1] * d > 350 and after.time - task.cue <= 2.3 if cue and after.touched else None,
              "The rebound touch missed the deadline or lacked forward speed.")
    elif skill == "positioning":
        _turn(check, task)
        check("Move over 100 units closer to the shot line and cover it from 680–2,750 units behind the ball",
              task.hold > 0, "Stay within the lane’s 375–450 unit limit, over 650 from teammates and above 180 uu/s upfield.")
        check("Hold that coverage on the ground for at least 0.4 s",
              cue if task.hold > 0 else None, "The coverage broke before 0.4 consecutive seconds.")
        check("Clear upfield above 500 uu/s within 2.3 s of establishing cover",
              task.success if cue else None, "No clean clearance before the deadline or the ball got over 180 units behind.")


def _pass(check, task, after, joint):
    drill = task.drill if joint else task
    _turn(check, drill)
    release = drill.first is not None
    check("Turn and change the ball’s velocity by at least 520 uu/s on the first touch", release,
          "No qualifying first touch after turning. A glancing contact can miss the velocity threshold.")
    if joint:
        check("Release at ≥760 uu/s within 45.6° of the intended receiver",
              task.released if release else None,
              drill.pass_failure or "The intended receiver was outside the release lane.")
        received = drill.success and task.receiver == drill.outlet // 2
        check("Receiver moves >55 uu, changes velocity by >120 uu/s and uses ≥2 active inputs. Take the next touch after >600 uu in 0.2–3 s",
              received if task.released else None,
              task.failure or "No clean touch from the intended receiver within the passing window.")
        check("Keep active upfield control at 0.8 s for ≥3 ticks, carry >350 uu upfield over ≥8 controlled ticks, shoot or complete a relay",
              (task.retained or task.carried or task.shot or task.onward) if received else None,
              task.failure or "Reception alone did not create sustained possession, a carry, a qualifying shot or another pass.")
        return

    # Development combines 1v1 self-passes with team passes. Report each
    # equivalent stage once so solo starts never require a second player.
    check("Release with horizontal ball speed of at least 760 uu/s",
          hypot(*after.velocity[:2]) >= 760 if drill.first == after.time else None,
          "The ball was too slow immediately after release.")
    # The lane and bank observations are initialized on a valid release.
    setup = release and (drill.rebound and drill.read_bank if drill.size == 1 else bool(drill.receivers))
    check("Aim within about 45.6° of the intended teammate or adjust for a side-wall bank in 1v1",
          setup if release else None, "The intended teammate was outside the lane or the solo bank lacked a driving adjustment.")
    received = drill.success if drill.size == 1 else drill.received_at is not None
    check("Within 3 s, find the receiver after >600 uu and >0.2 s, or retouch the solo bank after >0.3 s above 400 uu/s upfield",
          received if setup else None, drill.pass_failure or "No clean second touch in the required window.")
    if drill.size > 1 and received and drill.failed:
        check(requirement("pass_play"), False, drill.pass_failure or "Possession ended before control was established.")


def _pads(check, skill, task, after):
    me = after.me
    if skill == "boost_steal":
        _turn(check, task)
        picked = (me.id, True, *task.pad) in task.pickups
        check("Take the designated large boost pad ahead of the opponent",
              picked, "Norm did not collect the target pad before the race ended.")
        check("Keep forward speed above 950 uu/s at pickup",
              cos(me.yaw) * me.vel[0] + sin(me.yaw) * me.vel[1] > 950 if picked else None,
              "The car was too slow along its nose direction, even if it was sliding quickly.")
        check("Win without being bumped while the opponent approaches within 1,150 units",
              not any(victim == me.id for _, victim in task.bumps) and _approaching(after.others[0], task.pad)
              if picked else None,
              "Norm was bumped or the opponent was demolished, too far away or no longer approaching.")
    else:
        check("Turn inward before pickup with steering > 0.2 and yaw speed > 0.2 rad/s", task.turned,
              "The car never made an active inward turn on the ground.")
        pads = {y * me.direction for who, big, x, y in task.pickups if who == me.id and not big and x == 0.}
        check("Collect the first central small pad", task.route[0] in pads,
              "The opening pad was missed. Passing a required pad by over 180 units ends the run.")
        all_pads = all(y in pads for y in task.route)
        clean = task.clean_route and not any(victim == me.id for _, victim in task.bumps)
        check("Drive upfield on the wheels through each pad without being bumped",
              clean if all_pads or not clean else None,
              "The car was pushed, airborne or moving the wrong way at pickup.")
        check("Collect all 2 or 3 assigned central pads without taking a large one",
              all_pads and not any(big and who == me.id for who, big, _, _ in task.pickups)
              if task.route[0] in pads else None, "At least one required pickup was missing or a large pad was taken.")
        check("Finish at over 600 uu/s upfield", me.vel[1] * me.direction > 600 if all_pads else None,
              "The car lost too much forward speed by the last pad.")
        check("Keep at least 8 boost per required pad at the finish",
              me.boost >= len(task.route) * 8 if all_pads else None, "Boost remaining was below 16 or 24 for the route.")


def _approaching(rival, pad):
    dx, dy = pad[0] - rival.pos[0], pad[1] - rival.pos[1]
    return not rival.demolished and hypot(dx, dy) < 1150 and dx * rival.vel[0] + dy * rival.vel[1] > 0


def observe(check, skill, task, before, after, command, success):
    """Count observed stages without treating a partial maneuver as a completed drill."""
    if skill in neural_awareness.SKILLS:
        return _awareness(check, skill, task, before, after)
    if skill in ("pass_play", "joint_pass"):
        return _pass(check, task, after, skill == "joint_pass")
    if skill in ("boost_steal", "small_pads"):
        return _pads(check, skill, task, after)
    me, d = after.me, after.me.direction
    forward = d * after.velocity[1]
    if skill == "challenge":
        _turn(check, task)
        check("Touch the ball in the challenge", task.first is not None, "Norm did not reach the ball.")
        together = (task.first is not None and task.other is not None
                    and abs(task.first - task.other) <= .20 and after.time in (task.first, task.other))
        check("Contest the ball within 0.20 s of the opponent’s touch",
              together if task.first is not None else None, "The opponent never touched within 0.20 s of Norm.")
        check("Contest within 480 units of the opponent and 390 of the ball",
              dist(me.pos, after.others[0].pos) < 480 and dist(me.pos, after.ball) < 390 if together else None,
              "Norm was too far from the ball or the opponent during the contest.")
        check("Deflect the ball upfield above 300 uu/s in the contest",
              forward > 300 if together else None, "The contested ball lacked forward speed.")
    elif skill == "fake_challenge":
        check("Close to 620–1,240 units at over 800 uu/s upfield with under 240 units of sideways error",
              task.cue is not None, "The approach did not draw the attacker into a heavy touch.")
        check("Brake to below 120 uu/s upfield before the opponent touches",
              task.retreated if task.cue is not None else None,
              "Brake with throttle below −0.25 or the handbrake and slow down before the attacker hits.")
        if task.read_touch:
            check("Hold off, then drive at the loose ball after the attacker hits it toward you above 600 uu/s",
                  task.reengaged if task.retreated else None,
                  "Stay grounded and hold back until the heavy touch. Then accelerate to intercept it.")
        check("Wait over 0.13 s after the attacker’s touch for a ball coming at over 600 uu/s",
              task.other is not None and task.other < after.time - .13 and before.velocity[1] * d < -600
              if task.retreated and after.touched else None, "The challenge came too early or the incoming ball was too slow.")
        check("Return the ball above 400 uu/s upfield",
              forward > 400 if task.retreated and after.touched else None, "The return did not travel upfield fast enough.")
    elif skill == "air_bump":
        check("Jump off the ground", task.launched, "No jump from the surface registered.")
        carry = task.carry
        check("Cushion the ball overhead while airborne at 135 units or higher",
              carry.count >= 1 if task.launched else None,
              "Keep the ball at least 35 units above the car, moving upfield at 500+ uu/s, within 800 uu/s of car velocity.")
        check("Carry for at least 300 units and 0.32 s, separate beyond 185 units and reconnect",
              carry.count >= 2 if carry.count else None,
              carry.failure or "Stay within 445 units and spend at least 3 boost pursuing the next touch.")
        check("Release the ball and fly underneath it",
              carry.released if carry.count >= 2 else None, "Let the ball separate and drop at least 80 units below it.")
        check("Spend at least 3 boost after release contact and bump the jumping keeper within 1.5 s",
              task.other is not None if carry.released else None,
              carry.failure or "Stay airborne above 55 units. Beat the ball there and displace the keeper by over 300 uu/s or demo.")
        check("Clear a keeper who would otherwise save this ball",
              carry.threat if carry.snapshot is not None and task.bumps else None,
              "The unbumped keeper must stop the same ball in a separate simulation.")
        check("Score under 1.6 s after the bump without another touch",
              task.success if task.other is not None else None, carry.failure or "The release did not score in time.")
    elif skill == "corner_clear":
        _turn(check, task)
        check("Strike from the corner above 850 uu/s upfield and aim over 1,600 units from the centerline",
              task.first is not None, "No directed corner touch projected the ball up the same wing 0.7 s later.")
        elapsed = after.time - task.first if task.first is not None else 0.
        check("Stay wide on the same wing at 250 uu/s or faster for at least 0.33 s after contact",
              elapsed >= .33 and not after.touched and task.origin[0] * after.ball[0] > 0
              and abs(after.ball[0]) >= 1600 and forward >= 250 if elapsed > 0 else None,
              "The ball lost width or speed, another touch intervened or the escape ended too early.")
        check("Advance the ball over 220 units by the 0.33 s check",
              (after.ball[1] - task.origin[1]) * d > 220 if elapsed >= .33 else None,
              "The ball did not move far enough up the wing.")
        check("Drive forward above 300 uu/s with yaw speed below 3 rad/s at the 0.33 s check",
              cos(me.yaw) * me.vel[0] + sin(me.yaw) * me.vel[1] > 300 and abs(me.angular[2]) < 3
              if elapsed >= .33 else None, "The car was too slow moving forward or still turning too fast.")
    elif skill in ("backboard_clear", "squishy_save"):
        check("Steer above 0.2 along the surface and move toward the ball sideways above 80 uu/s",
              task.lined_up, "The lateral approach did not line up before takeoff.")
        if skill == "backboard_clear":
            check("Jump off the backboard above 750 units and move upfield above 200 uu/s",
                  task.launched if task.lined_up else None, "No qualifying jump while the ball was deep in the goal area.")
            check("Intercept the incoming ball above 680 units while the car is above 520 and clear above 700 uu/s",
                  task.success if task.launched else None, "No high forward clearance before the incoming shot bounced back.")
        else:
            check("Jump upside down from inside the goal above 580 units and descend faster than 190 uu/s",
                  task.launched if task.lined_up else None, "The inverted launch was too low, too slow or outside the goal.")
            check("Meet the on-target shot and clear above 400 uu/s upfield",
                  task.success if task.launched else None, "No clean, fast clearance while the shot was still on target.")
    elif skill == "low_boost_save":
        _turn(check, task)
        check("Intercept an on-target shot", neural_tactics._on_target(before, -d) if after.touched else None,
              "The ball was no longer heading into the goal at contact.")
        picked = any(p[0] == me.id for p in task.pickups)
        check("Avoid collecting boost before the save", not picked if after.touched or picked else None,
              "Norm picked up boost before completing the interception.")
        dx, dy = before.ball[0] - before.me.pos[0], before.ball[1] - before.me.pos[1]
        aim = cos(before.me.yaw) * dx + sin(before.me.yaw) * dy
        check("Meet the shot within about 66.4° of the car’s nose or tail",
              abs(aim) > .4 * hypot(dx, dy) if after.touched else None, "The car approached the ball too far side-on.")
        check("Clear above 400 uu/s upfield", forward > 400 if after.touched else None,
              "The ball did not leave the save fast enough toward the other half.")
