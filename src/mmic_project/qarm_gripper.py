"""Approximate single-input gripper mapping from course_project at 306560f.

Angles are radians. Coefficients are uncalibrated for the community joint frames.
"""

import math

FINGER_JOINTS = ("Joint1A", "Joint2A", "Joint1B", "Joint2B")
FINGER_CLOSE_RAD = (-0.45, -0.35, 0.45, -0.35)


def gripper_targets(grip: float) -> tuple[float, float, float, float]:
    """Map a finite signed scalar to four coordinated position targets.

    The allowable scalar range comes from gripper_scalar_limits, not [0, 1].
    """
    if not math.isfinite(grip):
        raise ValueError("grip must be finite")
    return tuple(grip * angle for angle in FINGER_CLOSE_RAD)


def gripper_scalar_limits(joint_limits):
    """Intersect every finger's allowed scalar interval for q_i = scalar*c_i."""
    low, high = -math.inf, math.inf
    for name, coefficient in zip(FINGER_JOINTS, FINGER_CLOSE_RAD):
        qmin, qmax = joint_limits[name]
        if not (math.isfinite(qmin) and math.isfinite(qmax) and qmin <= qmax):
            raise ValueError(f"Invalid joint limits for {name}")
        ends = (qmin / coefficient, qmax / coefficient)
        low, high = max(low, min(ends)), min(high, max(ends))
    if low >= high:
        raise ValueError("Finger limits have no shared scalar interval")
    return low, high
