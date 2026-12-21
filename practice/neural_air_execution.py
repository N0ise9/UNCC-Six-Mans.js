"""Drive a single verified aerial start without giving the policy the target or controls."""
from collections import Counter
from dataclasses import replace

from neural_air_lessons import _start
from neural_features import History
from neural_play import ScriptedTeam, threat


def play(sim, size, driver, slot, seed, steps, launch, *, height=0, record=None):
    """Let the model steer before the commitment and through the consequences."""
    lead, _, clock, scores = _start(sim, size, slot, seed, height=height)
    start, side = lead - 3, slot % 2
    mates = ScriptedTeam("control" if seed % 2 else "defensive")
    rivals = ScriptedTeam("aggressive" if seed % 3 else "control")
    history, past, previous = History(), [], None
    sent, takeoff = None, None
    outcome = Counter(cases=1, lowBoost=int(steps[launch][0].me.boost < 16))
    for tick in range(lead + 41):
        frames = [sim.neural_frame(i, clock - tick/15) for i in range(2*size)]
        frame = replace(frames[slot], scores=scores)
        controls = [None] * len(frames)
        controls[side::2] = mates(frames[side::2], tick == 0)
        controls[1-side::2] = rivals(frames[1-side::2], tick == 0)
        if tick < start:
            past.append(history.observe(frame, previous))
            previous = controls[slot] = steps[tick][1]
            sim.step_neural(*controls)
            continue
        if tick == start:
            # Only history from before handoff enters NeuralTeam. All later
            # controls, pad states, ball movement and contacts are live.
            driver.history[frame.me.id] = (history, past[-2], past[-1], previous)
        controls[slot], = driver([frame], False)
        if record is not None and sent is None:
            record.append((frame, controls[slot]))
        goal = sim.step_neural(*controls)
        after = sim.frame(slot)
        hits = [i for i, f in enumerate(sim._frames) if f.touched]
        if (takeoff is None and frame.me.grounded and controls[slot].jump and not after.me.grounded
                and (not height or frame.me.pos[2] < 35)):
            takeoff = tick
            outcome["launched"] = 1
            outcome["onTime" if abs(tick-launch) <= 1 else "early" if tick < launch else "late"] = 1
        if (sent is None and takeoff is not None and not frame.me.grounded
                and controls[slot].boost and frame.me.boost > 0):
            outcome["boosted"] = 1
        if (after.me.demolished or after.scores[1-side] or threat(after, -frame.me.direction) > .08
                or sim._cars[slot].get_state().car_contact_cooldown_timer > 0):
            break
        if any(i != slot for i in hits):
            break
        if sent is not None:
            if goal or tick-sent >= 8:
                if goal or (after.ball[1]-origin)*frame.me.direction > 305:
                    outcome["useful"] = 1
                    outcome["lowUseful"] = outcome["lowBoost"]
                break
            continue
        if hits:
            outcome["firstTouches"] = 1
            # A late catch after the ball drops below the target is a first
            # touch, but does not demonstrate the requested high interception.
            if takeoff is None or after.me.grounded or after.me.pos[2] <= 250:
                break
            if height and (not outcome["boosted"] or min(frame.ball[2], after.ball[2]) < height):
                break
            outcome["highTouches"] = 1
            if ((after.velocity[1]-frame.velocity[1])*frame.me.direction <= 300
                    or after.velocity[1]*frame.me.direction <= 600):
                break
            sent, origin = tick, after.ball[1]
        if goal:
            break
    return outcome
