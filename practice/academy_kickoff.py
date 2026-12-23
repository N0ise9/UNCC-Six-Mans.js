"""Academy kickoff proposals. The learner and the other cars choose their own controls."""
from math import hypot

from arena import Controls
from neural_kickoff import kickoff_role, kickoff_target


def kickoff_action(frame, initial, tick, variant=0):
    """Take the legal spawn's line, then drive through the challenge at 15 Hz."""
    if not frame.kickoff:
        return Controls(throttle=1.)
    if kickoff_role(initial):
        return kickoff_target(frame, initial, tick / 15) or Controls()

    x = initial.me.direction * initial.me.pos[0]
    if abs(x) < 100:
        # The longer center lane allows a straight flip. Coast during the
        # inverted portion and boost again as the nose comes back around.
        phase = tick - (12, 11, 13)[variant % 3]
        return Controls(throttle=1., boost=phase < 5 or phase >= 10,
                        jump=phase in (0, 2), pitch=-1. if phase == 2 else 0.)

    # Both side lanes need a diagonal dodge with a fast pitch cancel.
    # The early countersteer sets up the landing on the ball's centerline.
    # Try nearby lines only when a proposal fails verification.
    side = 1 if x > 0 else -1
    diagonal = abs(x) > 1000
    steer = (.345 if diagonal else -.13) + (0., -.005, .005)[variant % 3]
    phase = tick - 7
    pitch = float(diagonal and phase in (0, 1))
    if phase == 2:
        pitch = -1.
    elif 3 <= phase < 12:
        pitch = 1.

    # After the tires return, jump into the ball to meet the opposing car
    # high. Offset starts approach head-on and need a little more height.
    gap = hypot(frame.ball[0] - frame.me.pos[0], frame.ball[1] - frame.me.pos[1])
    challenge = gap < (465 if diagonal else 775)
    return Controls(throttle=1., boost=True, steer=side * steer if tick == 2 else 0.,
                    jump=phase in (0, 2) or challenge, pitch=pitch,
                    yaw=side * (-.6 if diagonal else .7) if phase == 2 else 0.)
