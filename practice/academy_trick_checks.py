"""Read the specialty and freestyle scorers' events after each development step."""
from math import dist, hypot

import neural_freestyle
import neural_specials
from neural_air import _on_target


SKILLS = (*neural_specials.SKILLS, *neural_freestyle.SKILLS)


def _when(reached, condition):
    """Keep an unattempted follow-up distinct from a measured miss."""
    return bool(condition) if reached else None


def _setup(check, skill, task, before, after, success):
    pop = task.first is not None
    if skill == "bounce_dribble":
        # The scorer clears bounced on the pop to look for a second bounce.
        check("Let the ball bounce before the pop", task.bounced or pop,
              "No floor bounce before the first touch")
    check("Pop from the ground at ball height ≤215 uu with ≥220 uu/s forward and ≥200 uu/s up",
          _when(after.touched, pop), "No qualifying low, upward first touch")
    if skill == "ground_air":
        check("Jump, then spend boost in the air with pitch >0.25 rad between touches",
              _when(pop, task.lifted), "No boosted climb after the pop")
        check("Touch in flight at height ≥135 uu with the ball ≥25 uu above the car",
              _when(task.lifted, task.count >= 1),
              "No controlled air touch with ≥260 uu/s forward and a velocity gap ≤950 uu/s")
        check("Make a second controlled air touch within 3 s", _when(task.count, task.count >= 2),
              "Lost the carry before the second touch or moved >780 uu from the ball")
        check("On touch two or later, get the ball above 350 uu and >340 uu upfield from the pop",
              _when(task.count >= 2, success), "The carry fell short of the height or distance target")
        return
    follow = ("Use grounded throttle >0.1 or powered ground boost between touches"
              if skill == "bounce_dribble" else "Use forward throttle or powered boost between touches")
    check(follow, _when(pop, task.follow), "No active follow-up after the pop")
    if skill == "bounce_dribble":
        check("Let the ball bounce again after the pop", _when(pop, task.bounced),
              "No second floor bounce before the next touch or timeout")
        check("Within 3 s, touch from the ground >180 uu upfield at ball height <230 uu",
              _when(pop and task.bounced and task.follow, success),
              "No qualifying second pop at >185 uu/s up and strictly between 230 and 1,800 uu/s forward")
    else:
        setup = task.setup_flight
        check("Set up a chip that needs a second hit to score",
              not setup.scored if setup is not None else None,
              "The first pop would already have scored without a second shot")
        flight = task.finish_flight
        second = flight is not None
        check("Hit again within 3 s after moving the ball >165 uu upfield",
              _when(task.follow, second and (after.ball[1] - task.first.ball[1]) * after.me.direction > 165),
              "The second touch was late, too close to the pop or missing")
        check("Shoot at >1,150 uu/s forward", _when(second, after.velocity[1] * after.me.direction > 1150),
              "The second touch lacked upfield speed")
        check("Score directly within 6 s of the second touch in unopposed flight",
              flight.direct if second else None,
              flight.reason if second and flight.reason else "The second touch did not score directly within six seconds")


def _pinch(check, skill, task, before, after, success, sim):
    # Read the native collision sample, not the ball's later position.
    hit = None
    if after.touched and sim is not None:
        hit = sim._cars[task.slot].get_state().ball_hit_info
    surface = {"ground_pinch": "floor", "ceiling_pinch": "ceiling"}.get(skill, "side wall")
    axis = 0 if surface == "side wall" else 2
    geometry = False
    if hit and hit.is_valid:
        x, _, z = hit.ball_pos.as_tuple()
        if axis == 0:
            clearance, inward = 4096 - abs(x), -1 if x > 0 else 1
        else:
            clearance, inward = (z, 1) if surface == "floor" else (2048 - z, -1)
        geometry = (60 <= clearance <= 106 and hit.relative_pos_on_ball.as_tuple()[axis] * inward > 34
                    and before.me.vel[axis] * inward < -425 and after.velocity[axis] * inward >= -65)
    squeeze = _when(hit is not None, geometry)
    check(f"Drive toward the {surface} at >425 uu/s with ball center 60–106 uu from it at impact",
          squeeze, "The squeeze missed the surface, contact offset (>34 uu) or exit limit (≤65 uu/s toward the surface)")
    pinch = _when(geometry, hit and neural_specials._pinched(skill, hit, before, after))
    check("Launch along the surface at >1,700 uu/s and add >850 uu/s to ball speed",
          pinch, "The launch missed a speed target or failed to exceed 108% of the car’s incoming speed")
    if skill == "kuxir":
        if task.power_pinch:
            check("Dodge into the pinch within 0.20 s of contact", _when(pinch, task.pinched_with_dodge),
                  "The car reached the wall without a timed airborne dodge")
            check(f"Launch at ≥{neural_specials.KUXIR_LAUNCH} km/h horizontally",
                  _when(pinch, task.launch_speed is not None and task.launch_speed >= neural_specials.KUXIR_LAUNCH),
                  "The pinch did not generate enough horizontal speed")
            check(f"Keep ≥{neural_specials.KUXIR_FINISH} km/h horizontally at the goal",
                  _when(task.finish_speed is not None, success), "The shot lost too much speed before scoring")
        check("Send the pinch upfield at ≥1,700 uu/s",
              _when(pinch, after.me.direction * after.velocity[1] >= 1700),
              "No qualifying pinch with enough speed toward goal")
        check("Score directly from the pinch without touching again",
              _when(task.first is not None, task.finish_speed is not None),
              "The shot did not score cleanly before a touch, reversal, corner or timeout")
    else:
        check("Send the pinch upfield at ≥1,200 uu/s", _when(pinch, after.velocity[1] * after.me.direction >= 1200),
              "Too little forward speed on the pinch")


def _special(check, skill, task, before, after, success, sim):
    if skill == "chain_reset":
        check("Settle upside down within 210 uu of the ball with spin <3.9 rad/s",
              task.flight.settled or task.count > 0, "No stable inverted approach before the first wheel contact")
        check("Earn the first airborne reset within 0.14 s of contact",
              _when(task.flight.settled or task.count, task.count > 0),
              "No controlled wheel reset confirmed at the first touch")
        check("Use the reset to dodge in flight at height ≥160 uu",
              _when(task.count, task.dodge is not None), "The first reset was not spent on an airborne dodge")
        check("Earn a second controlled reset without landing", _when(task.dodge is not None, task.count >= 2),
              "No new wheel reset after the dodge")
        return
    if task.approach is not None:
        check("Before contact, correct heading by ≥0.065 rad and finish <0.16 rad off line",
              task.approach.aligned, "Aim remained off line or no active turn exceeded 0.04 rad in one step")
    if skill in neural_specials._GROUND:
        _setup(check, skill, task, before, after, success)
    elif skill in neural_specials._MUSTY:
        source = "wall within 56 uu of its face" if skill == "musty_wall" else "ceiling above 2,000 uu"
        check(f"Leave the {source} before touching the ball", task.left_surface,
              "No clean departure from the starting surface")
        check("Jump off or pitch down in free flight", _when(task.left_surface, task.departed),
              "No takeoff jump or controlled nose drop >0.03 rad to pitch below −0.08 rad")
        check("Backflip with nose pointing down and pitch input >0.5 at height ≥185 uu",
              _when(task.departed, task.dodge is not None), "No qualifying nose-down backflip before contact")
        touch = task.dodge is not None and after.touched and after.time - task.dodge <= .54
        check("Touch within 0.54 s of the backflip", _when(task.dodge is not None, touch),
              "No touch inside the backflip window")
        check("Add >380 uu/s to ball speed with >900 uu/s forward and >15 uu/s up",
              _when(touch, after.velocity[1] * after.me.direction > 900 and after.velocity[2] > 15
                    and hypot(*after.velocity) > hypot(*before.velocity) + 380), "The flick missed the launch targets")
    elif skill == "redirect":
        a, b = before.velocity[:2], after.velocity[:2]
        contact = after.touched and not after.me.grounded and after.ball[2] >= 200 and abs(a[0]) >= 650
        check("Meet a cross moving sideways at ≥650 uu/s in the air at ball height ≥200 uu",
              _when(after.touched, contact), "The touch was grounded, too low or too late for the cross")
        check("Change horizontal ball direction by >41.4° (cosine <0.75)",
              _when(contact, a[0]*b[0] + a[1]*b[1] < .75 * hypot(*a) * hypot(*b)),
              "The ball kept too much of its original heading")
        check("Redirect on target at >850 uu/s forward", _when(contact, b[1] * after.me.direction > 850 and _on_target(after)),
              "The shot was slow or its projected goal crossing missed the target")
    else:
        _pinch(check, skill, task, before, after, success, sim)


def observe(check, skill, task, before, after, command, success, *, sim=None):
    """Report observed steps only. The native drill still decides completion."""
    if skill in neural_specials.SKILLS:
        _special(check, skill, task, before, after, success, sim)
        return
    me = after.me
    if skill == "pancake":
        check("Roll toward the wall before touching, with spin <4 rad/s and sideways ball gap <210 uu",
              task.rolled, "The wheels never lined up with the ball before impact")
        check("Support the ball with ≥2 wheels from <150 uu away at car height between 350 and 1,690 uu",
              _when(task.rolled, task.guided), "Too little wheel support or the ball was away from the wall")
        check("Regain the flip airborne within 0.14 s of touching, with sideways ball speed <420 uu/s",
              _when(task.guided, success), "No controlled airborne reset within 220 uu of the ball and below 3.6 rad/s spin")
    elif skill == "shuffle":
        check("Reverse roll input twice on 1–3 wheels using >0.5 strength in both directions", task.guided,
              "Too few loaded reversals above 1,950 uu without jumping or boosting")
        check("Spend >0.65 s on 1–3 wheels with throttle, opposite steering >0.1 and |roll| >2.45 rad",
              task.duration > .65, "Too little time balancing on part of the wheels")
        check("Transfer wheel contact between sides at least twice", task.chain >= 2,
              "The loaded side did not switch twice")
        check("Travel >500 uu upfield during the shuffle",
              me.direction * (me.pos[1] - task.start.me.pos[1]) > 500, "Too little forward travel")
    elif skill == "horse_dash":
        check("Dodge below 105 uu with vertical speed <80 uu/s and |pitch input| >0.5",
              task.chain >= 1, "No qualifying low dodge")
        check("Land on a wheel in <0.22 s", _when(task.chain, task.bounced or task.chain >= 2),
              "No prompt wheel contact after the first dodge")
        check("Alternate pitch for three low dodges with wheel contact between them",
              _when(task.chain, task.chain >= 3), "The alternating chain ended early or a gap exceeded 0.55 s")
        check("Land the third dash in <0.22 s", _when(task.chain >= 3, task.bounced),
              "The third dodge did not end in wheel contact in time")
    elif skill == "ceiling_musty_double":
        check("Leave the ceiling and drop below 1,840 uu", task.departed, "No airborne departure below 1,840 uu")
        check("Backflip from pitch below −0.75 rad with pitch input >0.5", _when(task.departed, task.rolled),
              "No nose-down backflip with enough torque before the first touch")
        check("Within 0.55 s of the flip, hit the ball upfield at >800 uu/s", _when(task.rolled, task.chain > 0),
              "The first hit was late, missing or too slow")
        check("Get a clean backboard rebound at ball height between 740 and 1,760 uu", _when(task.chain, task.bounced),
              "The ball did not reverse cleanly off the flat backboard")
        check("Spend >3 boost nose-up after the hit and put the rebound on target",
              _when(task.bounced, success), "Too little powered pursuit or no on-target second hit")
    elif skill == "hel_jump":
        check("Jump from the ground below 38 uu", task.departed, "No low takeoff")
        check("Backflip while descending below 100 uu", _when(task.departed, task.chain > 0),
              "The dodge missed the descending window")
        check("Land on 1–3 wheels within 0.2 s below 100 uu with pitch >0.08 rad", _when(task.chain, task.rolled),
              "No partial-wheel landing at the required tilt")
        check("Boost upward below 100 uu with pitch >0.5 rad and the flip restored", _when(task.rolled, task.guided),
              "No low boosted lift with a fresh flip")
        check("Climb past 300 uu at >220 uu/s upward on boost without jumping again",
              _when(task.guided, success), "The climb lost the flip, left the central area or missed height or speed")
    elif skill == "turtle":
        check("Burn >5 boost inverted and travel >200 uu closer to the side wall", task.guided,
              "Too little inverted boost or progress toward the wall")
        check("Touch while inverted more than 346 uu from the side wall", task.rolled,
              "No upside-down touch before the ramp")
        check("Within 346 uu of the side wall, ease off nose-down pitch while boosting up at >100 uu/s",
              _when(task.rolled and task.guided, task.departed), "No controlled pitch release on the wall climb")
        check("Touch again above 155 uu while climbing", _when(task.departed, task.chain > 0),
              "No second controlled touch on the climb")
        check("Carry within 255 uu, car above 355 uu and ball above 410 uu, <0.38 s after contact",
              _when(task.chain, success), "The carry lost height, proximity or recent contact")
    elif skill == "sonic_flip":
        check("Forward flip without yaw or boost", task.departed, "No straight forward flip before boost use or 2.8 s")
        check("Land between 0.38 and 1.25 s after the flip", _when(task.departed, task.rolled),
              "No landing in the required window")
        check("Jump again from the ground", _when(task.rolled, task.bounced), "No second takeoff after landing")
        check("Forward dodge below 95 uu at vertical speed <50 uu/s", _when(task.bounced, task.chain > 0),
              "No qualifying low second dodge")
        check("Land supersonic at >2,050 uu/s forward within 0.25 s of the dodge and 2.8 s total",
              _when(task.chain, success), "The unboosted landing missed the speed or time limit")
    elif skill == "two_wheel_drift":
        check("Slide on two same-side wheels for ≥0.39 s at >600 uu/s with slip >180 uu/s and steering >0.1",
              task.guided, "The tilted slide ended too soon or lacked steering against the tilt")
        check("Countersteer above 0.1 to reduce the tilt", _when(task.guided, task.rolled),
              "No steering correction toward level")
        check("Exit on four wheels at >730 uu/s with slip <180 uu/s and |roll| <0.15 rad",
              _when(task.rolled, success), "The exit was slow, sliding or off balance")
    elif skill == "stall":
        check("Jump above 420 uu with opposing yaw and roll (product <−0.9) and |pitch input| <0.1",
              bool(command.jump and me.pos[2] > 420 and command.yaw * command.roll < -.9 and abs(command.pitch) < .1),
              "The controls did not oppose each other strongly enough at height")
        check("Cancel the dodge to torque <0.02", _when(command.jump, task.rolled),
              "No verified flip cancellation")
        check("In <0.4 s, reach vertical speed <85 uu/s, horizontal velocity change <110 uu/s and spin <1.5 rad/s",
              _when(task.rolled, success), "The unboosted stall did not settle in time")
    elif skill == "pogo":
        check("Pitch through >0.1 rad while falling faster than 650 uu/s", task.turn > .1,
              "Too little active rotation during descent")
        check("Bounce below 125 uu with |pitch| >0.7 rad and rise at >180 uu/s without jumping or boosting",
              _when(task.turn > .1, task.bounced), "No clean rebound without wheel contact")
        check("Spend >3 boost after the bounce with pitch >0.2 rad", _when(task.bounced, task.burn > 3),
              "Too little nose-up boost after rebounding")
        check("Rise above 190 uu with |roll| <0.9 rad within 1.8 s", _when(task.bounced, success),
              "The powered recovery missed the height, roll or time target")
    elif skill == "lix_jump":
        check("Jump within 316 uu of the wall between 65 and 560 uu high", task.departed,
              "No wall takeoff in the height window")
        check("Dodge within 236 uu of the wall with yaw input stronger than 0.5", _when(task.departed, task.rolled),
              "No sideways dodge near the wall")
        check("Reconnect a wheel within 106 uu of the wall", _when(task.rolled, task.bounced),
              "No wheel contact on the return")
        check("Recover the flip beside the wall below 1,750 uu", _when(task.bounced, task.guided),
              "The flip did not reset before the height limit")
        check("Keep the flip above 400 uu, more than 216 uu off the wall with sideways speed >200 uu/s",
              _when(task.guided, success), "The exit was too low, too slow or lost the flip")
