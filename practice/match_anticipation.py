"""Short counterfactuals for a visibly committed player's next touch."""
from dataclasses import dataclass
from functools import lru_cache
from math import cos, hypot, sin

from arena import Controls, Frame
from match_guard import _path, _predictor, intercept
from neural_intercept import intercepts


@dataclass(frozen=True, slots=True)
class Play:
    striker: int
    team: int
    touch: float
    # All times are seconds from this observation, including the run-up.
    shot: tuple = ()
    receiver: int | None = None
    arrival: float = 0.
    point: tuple = ()


def next_play(f):
    """Re-evaluate on each observation. Never consult the other driver's inputs."""
    if f.kickoff or f.me.demolished or not f.others:
        return None
    hits = tuple(intercepts(f).values())
    if len(hits) < 2:
        return None
    return _read(hits, f.ball, f.velocity, f.spin)


@lru_cache(maxsize=64)
def _read(hits, ball, velocity, spin):
    # One hypothetical touch per field, shared across the two teams.
    first = min(hits, key=lambda h: h.time)
    car = first.car
    if (first.time > .82 or first.point[2] > 185. or not car.grounded or car.pos[2] > 45.
            or abs(car.pitch)+abs(car.roll) > .22
            or any(h.car.id != car.id and h.time < first.time+.13 for h in hits)):
        return None
    dx, dy = first.point[0]-car.pos[0], first.point[1]-car.pos[1]
    gap = max(1., hypot(dx, dy))
    vx, vy = car.vel[:2]
    closing = (vx*dx+vy*dy)/gap
    yaw = car.yaw+car.angular[2]*min(.16, first.time)
    if (closing < max(480., .88*hypot(vx, vy))
            or dx*cos(yaw)+dy*sin(yaw) < .92*gap):
        return None

    # Roll the observed car and ball forward in isolation. A reachability
    # estimate alone cannot say whether the car will hit, miss, or graze it.
    from match_touch import _field
    field = _field()
    field.prepare(Frame(0., car, (), ball, velocity, spin=spin))
    ticks = round(120*first.time)+14
    run = Controls(1., boost=car.boost > 0 and gap > closing*first.time+160.)
    trial = field.sequence(((ticks, run),), reject_goal=True)
    if not trial:
        return None
    tick, pos, vel, _, _ = trial
    touch = tick/120.
    if hypot(*vel[:2]) < 750. or any(h.car.id != car.id and h.time < touch+.10 for h in hits):
        return None
    state = field.arena.ball.get_state()
    elapsed = ticks/120.
    path = _path(pos, vel, state.ang_vel.as_tuple(), -car.direction)
    if path and elapsed+path[-1][0] <= 3.:
        return Play(car.id, car.team, touch,
                    tuple((elapsed+t, p, v) for t, p, v in path))

    # Check a potential receiver and every crossing defender at the same
    # time as the moving ball. A blocked pass is not an open cutback.
    if not any(h.car.team == car.team and h.car.id != car.id for h in hits):
        return None
    _, predictor = _predictor()
    rows = predictor.get_ball_prediction(state, 1000, 16, 8)
    for i, row in enumerate(rows):
        x, y, z = row.pos.as_tuple()
        t = elapsed+i/15.
        if abs(y) > 5080.:
            break
        if z > 600.:
            continue
        receiver = None
        for hit in hits:
            other = hit.car
            if other.id == car.id:
                continue
            ox, oy, oz = other.pos
            ux, uy, uz = other.vel
            # A grounded car can jump into a lifted pass. An airborne
            # car needs a compatible flight path at the actual meeting time.
            if other.grounded and oz < 45.:
                if z > 150.+min(420., 425.*t):
                    continue
            elif abs(oz+t*(uz-325.*t)-z) > 155.+min(220., 490.*t*t):
                continue
            distance = hypot(ox+t*ux-x, oy+t*uy-y)
            if other.team != car.team:
                if distance < 190.+160.*t:
                    return None
            elif distance < 225.+125.*t and hypot(x-pos[0], y-pos[1]) > 700.:
                receiver = other.id
        if receiver is not None:
            return Play(car.id, car.team, touch, receiver=receiver, arrival=t, point=(x, y, z))


def screen(f, play):
    """Close down an uncontested shooting line without diving before contact."""
    if (play and play.team != f.me.team and play.shot and f.me.grounded
            and f.me.pos[2] < 45. and not f.touched):
        hit = intercept(f.me, play.shot)[2]
        return (max(-3600., min(3600., hit.point[0])),
                f.me.direction*max(-4750., min(4100., hit.point[1]*f.me.direction)), 17.)


def shade(f, lane, last, leader, receiving):
    """Team-relative cover or outlet. Leave the assigned challenger free."""
    play = next_play(f)
    if not play:
        return lane
    d = f.me.direction
    if play.shot:
        if play.team == f.me.team or not last:
            return lane
        # Protect the actual shooting angle. Stay a little deeper than the
        # first defender, with time to react if the shooter changes course.
        t, p, _ = play.shot[-1]
        depth = min(1.1, max(.25, .38*t))
        _, (x, y, _), _ = min(play.shot, key=lambda row: abs(row[0]-(t-depth)))
        return max(-900., min(900., d*x)), min(-3200., d*y-250.)
    x, y, _ = play.point
    x, y = d*x, d*y
    if play.team != f.me.team and y < -1050.:
        # The second defender cuts off the pass. The last still covers
        # the angle from the predicted receiver back to our goal.
        if last:
            return max(-720., min(720., .36*x)), min(-3950., y-750.)
        return x, y-360.
    if (receiving and play.striker == leader and play.receiver == f.me.id
            and (not last or y < d*f.ball[1]-450. and y > -1250.)):
        return x, y-155.
    return lane
