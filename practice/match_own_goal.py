"""Check the final drive or jump, including the fallback after a rejected shot."""
from math import cos, hypot, sin

from arena import Controls
from match_contact import Jump
from match_guard import _path, incoming
from match_touch import _attempts, _field


def protect(f, action, sequence=None):
    """Return a safer first interval if this car would create a scoring threat.

    Only intervene before commitment. Never reject a save because a ball
    already heading in might still go in. An isolated preview tests our
    impulse, not whether a different car will get there and rescue it.
    """
    me, d = f.me, f.me.direction
    if (f.kickoff or me.demolished or not me.grounded or me.pos[2] > 38.
            or abs(me.pitch)+abs(me.roll) > .28 or f.ball[1]*d > 1700.):
        return
    dx, dy = f.ball[0]-me.pos[0], f.ball[1]-me.pos[1]
    ux, uy = me.vel[0]-f.velocity[0], me.vel[1]-f.velocity[1]
    gap = hypot(dx, dy)
    if gap > 1800. or f.ball[2]+min(0., .6*f.velocity[2]) > 640.:
        return
    # Allow for steering, acceleration, and the first dodge impulse.
    t = min(.6, max(0., (dx*ux+dy*uy)/max(1., ux*ux+uy*uy)))
    if (hypot(dx-t*ux, dy-t*uy) > (980. if action.jump else 715.)
            or incoming(f)):
        return
    field = _field()
    field.prepare(f)
    ticks = 72

    def forecast(steps):
        result = field.sequence(steps, reject_goal=False)
        if result is None:
            return 0.  # Drove past it.
        score = (field.arena.blue_score, field.arena.orange_score)
        if score[1-me.team] > field.scores_before[1-me.team]:
            return None
        _, ball, vel, _, _ = result
        if _path(ball, vel, field.spin, d):
            return None
        # Favor clearing upfield or wide over a risky retreat across goal.
        return d*vel[1]+.24*(abs(ball[0]+.5*vel[0])-abs(ball[0]))

    if isinstance(sequence, Jump):
        _, _, steps = next(_attempts([], sequence, ticks))
    else:
        steps = ((ticks, action),)
    if forecast(steps) is not None:
        return

    forward = me.vel[0]*cos(me.yaw)+me.vel[1]*sin(me.yaw)
    ahead = dx*cos(me.yaw)+dy*sin(me.yaw)
    brake = -1. if (forward if abs(forward) > 190. else ahead) > 0. else 1.
    # Steer away from the ball first. When stopping, leave an exit
    # instead of rocking back and forth in the same lane.
    away = -1. if dy*cos(me.yaw)-dx*sin(me.yaw) >= 0. else 1.
    best = None
    for command in (Controls(1., away), Controls(1., -away),
                    Controls(0., away, handbrake=True), Controls(0., -away, handbrake=True),
                    Controls(brake, away), Controls(brake, -away), Controls(brake)):
        quality = forecast(((ticks, command),))
        if quality is not None and (best is None or quality > best[0]):
            best = quality, command
    # When every path still scores, shed as much closing speed as possible.
    return best[1] if best is not None else Controls(brake)
