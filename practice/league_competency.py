"""Small fixed RocketSim diagnostics for a frozen autonomous league driver.

Each row counts successes and attempts, independent of training and promotion.
All trials last at most four seconds. The orange opponent stays parked. These
are measures of basic execution without pressure, not match success rates.

left/right   Touch a stationary ball from a mirrored approach.
recovery     Touch the ball after already overshooting it at speed.
positioning  Cover a moving shot's lane on the goal side just before arrival.
defense      Make contact, prevent the goal, and leave no imminent own goal.
"""
from math import cos, pi, radians, sin
from typing import NamedTuple

from arena import Controls
from match_exchange import values
from match_forecast import forecast
from match_free_play import Adapter
from match_rollout import MOTOR_HZ
from simulation import Simulation, rs


class Case(NamedTuple):
    kind: str
    x: float
    y: float
    yaw: float
    speed: float
    ball_x: float
    ball_y: float
    ball_vy: float = 0.


def _cases():
    # Keep the original 60 paired approaches as a longitudinal baseline.
    # Mirror the entire setup, including the offset, heading and velocity.
    setups = [(0, -1800, 0, speed, gap)
              for speed in (0, 1000, 1500) for gap in (1600, 2400)]
    setups += [(700, -1700, 12, 350, 2000), (-1000, -1400, -20, 850, 1800),
               (1000, -2400, -20, 1500, 1900), (-700, -1000, 15, 1350, 2200)]
    for x, y, heading, speed, gap in setups:
        for angle in (15, 30, 45, 60, 75, 90):
            for s, kind in ((-1, "left"), (1, "right")):
                yaw = pi/2 + s*radians(heading)
                bearing = yaw + s*radians(angle)
                yield Case(kind, s*x, y, yaw, speed,
                           s*x + gap*cos(bearing), y + gap*sin(bearing))

    # The ball is already behind the car and never rolls back into its path.
    for speed in (650, 1100, 1550):
        for offset, behind, vy in ((450, 300, 0), (900, 600, -200), (1500, 350, -350)):
            for s in (-1, 1):
                yield Case("recovery", 0, -950, pi/2, speed, s*offset, -950-behind, vy)

    # Each straight ground shot scores with a passive driver. The defender
    # starts clear of the shot and must actively cross into its path.
    for offset, y, heading, speed in ((650, -4100, 0, 0), (1050, -4300, 20, 350),
                                      (1350, -3750, 35, 600), (1700, -4400, 15, 150)):
        for lane, start, vy in ((0, -400, -2100), (380, -950, -2000), (-480, -1200, -2200)):
            for s in (-1, 1):
                yield Case("defense", s*(lane+offset), y, pi/2+s*radians(heading),
                           speed, s*lane, start, vy)


def _start(sim, case):
    sim._begin(False)
    sim._arena.ball.set_state(rs.BallState(
        pos=rs.Vec(case.ball_x, case.ball_y, rs.RLConst.BALL_REST_Z),
        vel=rs.Vec(0, case.ball_vy, 0)))
    for car, x, y, yaw, speed in ((sim._cars[0], case.x, case.y, case.yaw, case.speed),
                                  (sim._cars[1], 0, 3800, -pi/2, 0)):
        car.set_state(rs.CarState(pos=rs.Vec(x, y, 17), boost=33, is_on_ground=True,
                                  wheels_with_contact=(True,)*4,
                                  rot_mat=rs.Angle(yaw=yaw).as_rot_mat(),
                                  vel=rs.Vec(speed*cos(yaw), speed*sin(yaw), 0)))
    sim.brake_slots = (0,)
    sim._observe()


def _covers(frame):
    # Only evaluate the untouched straight shot. Crossing the lane long
    # before the ball is close or chasing from behind is not coverage.
    x, y, z = frame.me.pos
    bx, by, _ = frame.ball
    speed = -frame.velocity[1]
    return (not frame.me.demolished and -5120 < y < by and z <= 145
            and abs(x-bx) <= 145 and .12*speed <= by-y <= .55*speed)


def _safe(frame):
    if any(frame.scores):
        return not frame.scores[1]
    # The unopposed three-second forecast stops on the first goal.
    line = rs.RLConst.SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y + rs.RLConst.BALL_COLLISION_RADIUS_SOCCAR
    return forecast(frame).prediction[-1][1][1] > -line


def _play(sim, weights, case, *, pace=False):
    _start(sim, case)
    adapter = Adapter(weights, None)
    idle = Controls()
    defense = case.kind == "defense"
    touched = covered = False

    def refine(tick, frames):
        nonlocal covered
        # Sample both 30 Hz control observations. The midpoint already
        # includes contacts in the first half of this decision.
        if defense and not touched and not frames[0].touched and _covers(frames[0]):
            covered = True
        return adapter.midpoint(frames[0]), idle

    for elapsed in range(1, 4*MOTOR_HZ+1):
        frame = sim.neural_frame(0)
        if defense and not touched and _covers(frame):
            covered = True
        controls, _ = adapter.step(frame, None, None)
        goal = sim.step_neural(controls, idle, refine=refine, midpoint_only=True)
        adapter.executed(Controls(*values(sim._cars[0].get_controls())))
        result = sim.frame(0)
        touched |= result.touched
        if goal or (not defense and touched):
            break
    if defense:
        # Reject both a glancing own goal and a touch that merely delays it.
        saved = touched and _safe(sim.neural_frame(0))
        return {"positioning": covered, "defense": saved}
    outcome = {case.kind: touched}
    if pace:
        # Count every start, including misses. A fast wrong-way hit can't
        # improve this check. The unopposed ball starts still or moving back.
        recovery = case.kind == "recovery"
        deadline = (2.5 if recovery else 2.)*MOTOR_HZ
        outcome["quickRecovery" if recovery else "quickApproach"] = bool(
            touched and elapsed <= deadline and sim.neural_frame(0).velocity[1] >= 100.)
    return outcome


def evaluate(packet, *, pace=False):
    """Evaluate a competitive_checks.freeze packet with exploration disabled."""
    from competitive_checks import driver
    update = packet["update"]
    if type(update) is not int or update < 0:
        raise ValueError("Invalid competency checkpoint")
    weights = driver(packet)
    report = dict(version=1, update=update)
    for case in _cases():
        # Resetting the pose of a previously driven arena can change a
        # tight turnaround. Each attempt must be independent of the time
        # and controls spent in the preceding attempt.
        sim = Simulation(123, 1, reference=True)
        for key, success in _play(sim, weights, case, pace=pace).items():
            row = report.setdefault(key, dict(hits=0, total=0))
            row["hits"] += int(success)
            row["total"] += 1
    return report
