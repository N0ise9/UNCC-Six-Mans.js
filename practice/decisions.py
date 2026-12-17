"""Match a live ground play to the same role, situation and bins as a replay."""
from math import dist, floor, hypot, inf

from arena import Car, Frame, Vec, distance


def _on_pitch(p: Vec) -> bool:
    return abs(p[0]) <= 4296 and abs(p[1]) <= 5320 and -30 <= p[2] <= 2150


def _lane(car: Car, ball: Vec) -> float:
    sign = car.direction
    return abs(car.pos[0] - ball[0] * (sign * car.pos[1] + 5120) / max(200, sign * ball[1] + 5120))


def _role(me, team, rivals, ball):
    # Mirror walkthroughRoles.positionRole, including the lone goal-side defender.
    if not team:
        return "solo"
    side = [me, *team]
    d = me.direction
    defender = None
    if -4300 <= d * ball[1] <= -450 and any(
            c.pos[2] <= 340 and dist(c.pos, ball) <= 650 for c in rivals):
        for car in side:
            if (car.pos[2] <= 340 and d * car.pos[1] >= -5120 and d * (ball[1] - car.pos[1]) >= 300
                    and 850 <= distance(car.pos, ball) <= 2400 and _lane(car, ball) <= 950
                    and not any(c is not car and (d * (c.pos[1] - car.pos[1]) <= 200
                                or d * (ball[1] - c.pos[1]) >= 550 and _lane(c, ball) <= 780) for c in side)):
                defender = car
                break
    if defender is me:
        return "last"

    def clear_leader(key, margin):
        one, two, *_ = sorted(side, key=key)
        return one if key(two) > key(one) + margin else None

    first = clear_leader(lambda c: dist(c.pos, ball), 500)
    if len(side) == 2:
        if first is me:
            return "first"
        return "last" if first and not defender else None
    last = defender or clear_leader(lambda c: distance(c.pos, (0, -5120 * d, 0)), 650)
    if first is last:
        return None
    if first is me:
        return "first"
    if last is me:
        return "last"
    return "support" if first and last else None


def _situation(me, team, rivals, ball, gap, gain, prior):
    # See walkthroughLearningSamples.situation. Only movement up to now counts.
    def toward(car):
        x, y, _ = prior[car.id].pos
        dx, dy = ball[0] - x, ball[1] - y
        return ((car.pos[0] - x) * dx + (car.pos[1] - y) * dy) / max(1, hypot(dx, dy))

    mine = gap[me.id]
    if mine > 4200:
        return None
    mate = min((gap[c.id] for c in team), default=inf)
    enemy = min(gap[c.id] for c in rivals)
    depth = me.direction * (ball[1] - me.pos[1])
    closing = any(gap[c.id] < 1650 and toward(c) > 350 and gain[c.id] > 300 for c in rivals)
    if mine < 530 and mate > mine + 300 and not closing and enemy > max(900, mine + 550):
        return "onBall"
    if mine < 2850 and enemy < 1750 and any(
            c.pos[2] <= 340 and prior[c.id].pos[2] <= 340 and gap[c.id] < 1750
            and (c.pos[1] - prior[c.id].pos[1]) * me.direction > 350
            and toward(c) > 300 and gain[c.id] > 250 for c in team):
        return "teammatePush"
    if mate < 580 and mate + 400 < mine and not closing and enemy > max(900, mate + 500) and depth > 250:
        return "support"
    if enemy < 825 and enemy + 300 < min(mate, mine) and mine < 3150 and depth > 220:
        return "pressure"
    return None


def _tenths(value):
    # walkthroughOutcomes.decisionState uses Math.round, including negative ties.
    return floor(10 * max(-3, min(3, value)) + 0.5)


def context(before: Frame, frame: Frame) -> str | None:
    """Return the replay key without team size for a continuous half-second window."""
    me, ball = frame.me, frame.ball
    seconds = frame.time - before.time
    if (not 0.45 <= seconds <= 0.75 or frame.kickoff or before.kickoff or before.scores != frame.scores
            or me.id != before.me.id or me.team not in (0, 1) or not 0 <= me.boost <= 100
            or not _on_pitch(ball) or not _on_pitch(before.ball) or me.pos[2] > 340 or ball[2] > 340):
        return None
    travel = dist(ball, before.ball)
    if travel > 350 + seconds * 6200 or (hypot(*ball[:2]) < 150 and ball[2] < 130 and travel < 50):
        return None
    team = [c for c in frame.others if c.team == me.team]
    rivals = [c for c in frame.others if c.team == 1 - me.team]
    if not 1 <= len(rivals) == len(team) + 1 <= 3 or len(frame.others) != 2 * len(rivals) - 1:
        return None
    cars = (me, *frame.others)
    prior = {c.id: c for c in (before.me, *before.others)}
    if (len(before.others) != len(frame.others) or len(prior) != len(cars)
            or set(prior) != {c.id for c in cars}):
        return None
    for car in cars:
        old = prior[car.id]
        if (car.demolished or old.demolished or old.team != car.team
                or not _on_pitch(car.pos) or not _on_pitch(old.pos)
                or dist(old.pos, car.pos) > 270 + seconds * 2650):
            return None
    if travel <= 20 and all(dist(c.pos, prior[c.id].pos) <= 20 for c in cars):
        return None
    gap = {c.id: dist(c.pos, ball) for c in cars}
    gain = {c.id: dist(prior[c.id].pos, before.ball) - gap[c.id] for c in cars}
    situation = _situation(me, team, rivals, ball, gap, gain, prior)
    if not situation:
        return None
    role = _role(me, team, rivals, ball)
    if not role:
        return None
    cover = any(c.pos[2] <= 340 and me.direction * (ball[1] - c.pos[1]) >= 550
                and _lane(c, ball) <= 1100 for c in team)
    rival = min(reversed(rivals), key=lambda c: gap[c.id])
    y = _tenths(me.direction * ball[1] / 2000)
    rate = _tenths(gain[rival.id] / seconds / 1500)
    bins = (cover, (y > 8) - (y < -8), _tenths(abs(ball[0]) / 2000) >= 10,
            _tenths(gap[rival.id] / 1100) <= 12, (rate >= 3) - (rate <= -3), _tenths(me.boost / 45) <= 3)
    return "/".join((role, situation, *(str(int(v)) for v in bins)))
