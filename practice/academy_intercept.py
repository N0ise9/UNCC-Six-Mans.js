"""Aim a ground intercept at a moving defender using the observed crossing speed."""
from math import asin, atan2, cos, dist, hypot, sin

import numpy as np

from arena import Controls


def intercept_features(x):
    """Bearing corrected for the nearest opponent's lateral travel, and our yaw rate."""
    dx, dy = x[:, 76], x[:, 77]  # Nearest rival, relative to our car.
    fx, fy = x[:, 25], x[:, 26]
    bearing = np.arctan2(fx*dy - fy*dx, fx*dx + fy*dy)
    # Both velocities use the same scale. Match the opponent's speed across
    # the line of sight so the remaining relative velocity closes the gap.
    speed = np.maximum(1.e-6, np.hypot(x[:, 22], x[:, 23]))
    crossing = (dx*x[:, 80] - dy*x[:, 79]) / np.maximum(1.e-6, np.hypot(dx, dy))
    lead = np.arcsin(np.clip(crossing / speed, -1., 1.))
    return np.column_stack((bearing + lead, x[:, 33]*6.))


def demonstrate(initial, variant):
    """Keep tracking the assigned car as it accelerates. Ease out of the turn early."""
    me = initial.me
    target = min((c for c in initial.others if c.team != me.team), key=lambda c: dist(me.pos, c.pos))
    gain, damping = ((11., .36), (8., .28), (14., .47))[variant % 3]

    def intercept(frame):
        car = frame.me
        rival = next(c for c in frame.others if c.id == target.id)
        dx, dy = rival.pos[0] - car.pos[0], rival.pos[1] - car.pos[1]
        fx, fy = cos(car.yaw), sin(car.yaw)
        bearing = atan2(fx*dy - fy*dx, fx*dx + fy*dy)
        crossing = (dx*rival.vel[1] - dy*rival.vel[0]) / max(1., hypot(dx, dy))
        lead = asin(max(-1., min(1., crossing / max(1., hypot(*car.vel[:2])))))
        steer = gain*(bearing + lead) - damping*car.angular[2]
        return Controls(throttle=1., steer=max(-1., min(1., steer)), boost=True)

    return [intercept] * 33
