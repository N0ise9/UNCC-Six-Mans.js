"""Current unopposed ball flight shared across the learner seats on a field."""
from dataclasses import replace
from functools import lru_cache

from match_guard import _predictor

HZ = 30
SECONDS = 3


@lru_cache(maxsize=32)
def _positions(ball, velocity, spin):
    rs, predictor = _predictor()
    state = rs.BallState(pos=rs.Vec(*ball), vel=rs.Vec(*velocity), ang_vel=rs.Vec(*spin))
    # Reset the predictor's internal trajectory, including between concurrent
    # arenas. Sample every fourth physics tick, skipping the current state.
    rows = predictor.get_ball_prediction(state, 1000, 1+SECONDS*HZ, 120//HZ)
    line = rs.RLConst.SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y + rs.RLConst.BALL_COLLISION_RADIUS_SOCCAR
    result = []
    for i, row in enumerate(rows[1:], 1):
        result.append((i/HZ, row.pos.as_tuple()))
        if abs(row.pos.y) >= line:
            break
    return tuple(result)


def forecast(frame):
    """Recompute from measured physics, never from an earlier packet's path."""
    path = _positions(frame.ball, frame.velocity, frame.spin or (0., 0., 0.))
    return frame if frame.prediction is path else replace(frame, prediction=path)
