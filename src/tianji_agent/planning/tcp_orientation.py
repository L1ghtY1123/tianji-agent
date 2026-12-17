"""Arm-specific fingertip orientation limits for grasp and release in Link_Base."""
import numpy as np

from ..robot.frames import rigid_matrix
from .settings import PlanningSettings


ARM_INWARD_Y = {'A': -1, 'B': 1}
ANGLE_TOLERANCE_DEG = 1.e-5


def tcp_pose_limits(settings):
    return {'abs_roll_about_z_deg': settings.grasp_tcp_roll_limit_deg,
            'z_from_forward_down_sector_deg': settings.grasp_tcp_z_sector_limit_deg,
            'z_outward_deg': settings.grasp_tcp_z_outward_limit_deg}


def forward_down_deviation(forward, down):
    nearest = np.where((forward >= 0) & (down >= 0), np.hypot(forward, down), np.maximum(forward, down))
    return np.degrees(np.arccos(np.clip(nearest, -1., 1.)))


def tcp_angle_arrays(poses, inward_y):
    """Signed front-TCP angles for a single matrix or a batch of grasp/release pairs."""
    forward, down = poses[..., 0, 2], -poses[..., 2, 2]
    # Project the inward direction into each fingertip XY plane. Undefined roll fails screening.
    x, y = inward_y * poses[..., 1, 0], inward_y * poses[..., 1, 1]
    roll = np.where(np.hypot(x, y) > 1e-12, np.degrees(np.arctan2(abs(y), x)), np.nan)
    outward = -inward_y * poses[..., 1, 2]
    return {
        'abs_roll_about_z_deg': roll,
        'z_from_forward_down_sector_deg': forward_down_deviation(forward, down),
        'z_outward_deg': np.degrees(np.arcsin(np.clip(outward, -1., 1.))),
    }


def tcp_axis_angles(pose, inward_y):
    return {key: float(value) if np.isfinite(value) else None
            for key, value in tcp_angle_arrays(pose, inward_y).items()}


def tcp_axis_check(pose, arm, limits):
    return _axis_result(tcp_axis_angles(rigid_matrix(pose), ARM_INWARD_Y[arm]), limits)


def _axis_result(angles, limits):
    exceeded = [axis for axis, value in angles.items()
                if value is None or value > limits[axis] + ANGLE_TOLERANCE_DEG]
    return {'tcp_axis_angles_deg': angles, 'exceeded': exceeded}


def grasp_direction(pose):
    """Lower is better. Penalize sideways and backward tilt in addition to tilt from down."""
    z = rigid_matrix(pose)[:3, 2]
    forward, down = z[0], -z[2]
    tilt = float(np.degrees(np.arccos(np.clip(down, -1., 1.))))
    sector = float(forward_down_deviation(forward, down))
    return {'tilt_from_down_deg': tilt, 'off_sector_deg': sector, 'direction_cost_deg': tilt + sector}


def screen_tcp_poses(candidates, arm, planning_settings, *, operation):
    """Apply the executing arm's signed axis limits to immutable finger-front poses in Link_Base."""
    if arm not in ('A', 'B'):
        raise ValueError(f'{operation}_pose_filter_requires_selected_arm')
    settings = PlanningSettings.model_validate(planning_settings)
    inward_y = ARM_INWARD_Y[arm]
    limits = tcp_pose_limits(settings)
    accepted, rejected = [], []
    poses = [candidate['T_world_tcp'] for candidate in candidates]
    angles = tcp_angle_arrays(rigid_matrix(poses, batch=True), inward_y) if poses else {}
    for i, candidate in enumerate(candidates):
        check = _axis_result({k: float(v[i]) if np.isfinite(v[i]) else None for k, v in angles.items()}, limits)
        if check['exceeded']:
            rejected.append({'index': candidate['index'], 'reason': f'{operation}_tcp_axis_limit', **check})
        else:
            accepted.append({**candidate, 'tcp_axis_angles_deg': check['tcp_axis_angles_deg']})
    return accepted, {'arm': arm, 'reference_frame': 'Link_Base', 'inward_y_sign': inward_y,
                      'limits_deg': limits, 'input_count': len(candidates), 'accepted_count': len(accepted),
                      'rejected_count': len(rejected), 'rejected_candidates': rejected}
