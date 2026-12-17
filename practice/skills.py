"""Learn short ground travel from measured displacement, independent of team size."""
from math import atan2, cos, hypot, sin

from arena import Car, Frame, distance


def bearing(car, point):
    angle = atan2(point[1] - car.pos[1], point[0] - car.pos[0]) - car.yaw
    return atan2(sin(angle), cos(angle))


def reach(speed, heading, boost, seconds):
    """Baseline ground reach used by both the controller and its calibration."""
    run = max(0.0, seconds - heading * (0.25 + speed / 7500))
    initial = max(0.0, speed * cos(heading))
    burning = min(run, boost / 33.3)
    pace = initial + min(max(0.0, 1400 - initial), 660 * run)
    pace += 990 * burning * (1 - burning / (2 * run)) if run else 0.0
    return run * min(2300, pace)


def flat(car: Car):
    return (car.grounded and not car.demolished and 0 < car.pos[2] < 60
            and abs(car.pitch) < 0.2 and abs(car.roll) < 0.2)


def touch_key(frame: Frame, action: str):
    # A touch setup depends on the car's approach, not its rotation number.
    car = frame.me
    if (action not in ("strike", "challenge", "control") or frame.kickoff or not flat(car)
            or frame.ball[2] > 300 or distance(car.pos, frame.ball) < 450):
        return None
    speed = hypot(*car.vel[:2])
    angle = abs(bearing(car, frame.ball))
    if angle > 1.25:
        return None
    power = "soft" if action == "control" else "boost" if car.boost >= 12 else "drive"
    return f"touch/{power}/{int(speed > 750) + int(speed > 1450)}/{int(angle > 0.35)}"


def read_key(frame: Frame, car: Car):
    if frame.kickoff or not flat(car) or frame.ball[2] > 350:
        return None
    dx, dy = frame.ball[0] - car.pos[0], frame.ball[1] - car.pos[1]
    gap = hypot(dx, dy)
    if not 500 <= gap <= 4200:
        return None
    closing = (dx * car.vel[0] + dy * car.vel[1]) / gap
    return f"read/{int(closing > -250) + int(closing > 450)}/{int(gap < 1600)}/{int(abs(bearing(car, frame.ball)) < 0.7)}"


def observe(rows, start: Frame, end: Frame, action: str, check: bool):
    """Score the forecast at the next decision using only actual, uninterrupted play."""
    dt = end.time - start.time
    if (not 0.35 <= dt <= 0.46 or start.kickoff or end.kickoff or start.scores != end.scores
            or start.me.id != end.me.id or start.me.team != end.me.team or end.ball[2] > 400):
        return
    point = tuple(x + v * dt for x, v in zip(start.ball, start.velocity))
    # A new hit or bounce changed the target. Do not attribute it to a car.
    if distance(point, end.ball) > 150 or abs(point[0]) > 3850 or abs(point[1]) > 4950:
        return

    def add(key, residual):
        if abs(residual) > 350:
            return
        row = rows.setdefault(key, [0] * 6)
        offset = 3 if check else 0
        delta = round(residual)
        row[offset] += 1
        row[offset + 1] += delta
        row[offset + 2] += delta * delta

    me = start.me
    key = touch_key(start, action)
    gap = distance(me.pos, point)
    if key and flat(end.me) and gap > 500 and not end.touched:
        expected = reach(hypot(*me.vel[:2]), abs(bearing(me, point)), me.boost if action != "control" else 0, dt)
        add(key, gap - distance(end.me.pos, point) - expected)
    actual = {c.id: c for c in end.others}
    for car in start.others:
        key = read_key(start, car)
        other = actual.get(car.id)
        if not key or not other or other.team != car.team or not flat(other):
            continue
        # Use the decision-time velocity, including any replay correction.
        projected = tuple(x + v * dt for x, v in zip(car.pos, car.vel))
        add(key, distance(projected, point) - distance(other.pos, point))


def fit(rows):
    """Transfer only repeatable improvements over the uncorrected physical estimate."""
    result = {}
    for key, (n, total, square, tests, observed, base) in rows.items():
        if n < 48 or tests < 16:
            continue
        # Require a resolvable bias. Shrink it and cap the adjustment at 80 units.
        if total * total < 4 * max(0, square - total * total / n):
            continue
        delta = max(-80, min(80, round(0.6 * total / n)))
        error = base - 2 * delta * observed + tests * delta * delta
        if abs(delta) >= 5 and error < base * 0.95:
            result[key] = delta
    return result


def validate(rows, tuning):
    def known(key):
        return key.startswith(("touch/", "read/")) and len(key) <= 32

    if not isinstance(rows, dict) or not isinstance(tuning, dict) or tuning.keys() - {"1", "2", "3"}:
        raise ValueError("Invalid shared skills")
    for key, row in rows.items():
        if (not known(key) or not isinstance(row, list) or len(row) != 6
                or any(type(v) is not int for v in row)):
            raise ValueError("Invalid skill observations")
        for n, total, square in (row[:3], row[3:]):
            if not 0 <= n < 2**53 or not 0 <= square <= n * 350**2 or total**2 > n * square:
                raise ValueError("Inconsistent skill observations")
    for values in tuning.values():
        if not isinstance(values, dict) or any(not known(k) or type(v) is not int or abs(v) > 80
                                               for k, v in values.items()):
            raise ValueError("Invalid skill calibration")
