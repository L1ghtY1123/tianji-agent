"""Scene-independent cuRoboV2-Fast position IK at the calibrated gripper reference."""


import numpy as np



def validate_query(payload):
    arm = payload.get('arm')
    points = np.asarray(payload.get('positions_world_m'), dtype=float)
    if (arm not in ('A', 'B') or points.ndim != 2 or points.shape[1] != 3
            or not 1 <= len(points) <= 2 or not np.isfinite(points).all()):
        raise ValueError('reachability_requires_arm_and_one_or_two_finite_world_positions')
    return arm, points


