"""Check the selected release target against the attached grasp and measured endpoint."""


import numpy as np

from . import DEMO_POLICY, OBJECT_POLICY
from ...robot.frames import rigid_matrix
from ...robot.errors import joint_endpoint_evidence
from .surfaces import held_object_height
from ..settings import PlanningSettings
from ..tcp_orientation import tcp_axis_check, tcp_pose_limits


RELEASE_MARGIN_M = 0.0
JOINT_RELEASE_SOURCE = 'planned_release_joints_and_base_feedback'


def release_tcp_z(surface_z_m, object_height_m, release_margin_m):
    surface, height, margin = float(surface_z_m), float(object_height_m), float(release_margin_m)
    tcp_z = surface + height + margin
    if not np.isfinite([surface, height, margin, tcp_z]).all() or height <= 0 or margin < 0:
        raise ValueError('invalid_release_height_measurement_or_margin')
    return tcp_z


def sphere_array(value):
    spheres = np.asarray(value, dtype=float)
    if (spheres.ndim != 2 or spheres.shape[1] != 4 or not len(spheres)
            or not np.isfinite(spheres).all() or np.any(spheres[:, 3] <= 0)):
        raise ValueError("release_requires_finite_positive_spheres")
    return spheres


def release_endpoint_evidence(plan, holding, feedback):
    """Bind the release pose and check encoder feedback against the final place sample."""
    goal = plan['goal']
    reference = goal['release_reference']
    arrival = joint_endpoint_evidence(feedback.get('joints_rad'), plan['phases']['place']['positions_rad'][-1])
    actual, expected = rigid_matrix(feedback['tcp']), rigid_matrix(goal['T_world_tcp'])
    target = np.asarray(reference['position_world_m'], float)
    from .object_goals import verified_pose
    policy = reference.get('height_source')
    if policy not in (DEMO_POLICY, OBJECT_POLICY):
        raise ValueError('release_object_policy_required')
    grasp = rigid_matrix(holding['grasp_support_reference']['T_world_tcp_at_grasp'])
    commanded = verified_pose(reference, grasp)
    if (reference['orientation_policy'] != policy or reference['object_id'] != holding['instance_id']
            or not np.allclose(commanded, expected, atol=1e-8, rtol=0)
            or not np.allclose(commanded[:3,3], target, atol=1e-8, rtol=0)):
        raise ValueError('object_release_reference_changed')
    measured = actual[:3, 3]
    endpoint = {'source': JOINT_RELEASE_SOURCE, 'release_mode': reference['release_mode'], 'joint_arrival': arrival,
                'at_release_goal': arrival['reached'], 'tool_reference_point_m': [0., 0., 0.],
                'actual_reference_world_m': measured.tolist(), 'target_reference_world_m': target.tolist(),
                'target_object_reference_world_m': reference['object_reference_world_m'],
                'orientation_policy': policy, 'height_policy': policy, 'actual_tcp_world': actual.tolist(),
                'tcp_z_world': actual[:3, 2].tolist(), 'target_tcp_z_world': expected[:3, 2].tolist(),
                'candidate_input_sha256': reference['input_sha256'], 'placement_index': reference['candidate_index'],
                'target_tcp_world': expected.tolist()}
    if policy == OBJECT_POLICY:
        endpoint['target_object_world'] = reference['T_world_object']
    limits = tcp_pose_limits(PlanningSettings.model_validate(plan['planning_settings']))
    endpoint['tcp_axis_check'] = {**tcp_axis_check(actual, plan['arm'], limits), 'limits_deg': limits,
                                  'arm': plan['arm'], 'source': 'joint_feedback_fk'}
    surface = float(reference['release_surface_z_m'])
    height = held_object_height(holding)
    if reference['object_height_measurement'] != height:
        raise ValueError('object_release_reference_changed')
    return {**endpoint, 'minimum_support_clearance_m': reference.get('minimum_support_clearance_m', reference['release_margin_m']),
            'release_surface_z_m': surface, 'target_tcp_relative_z_m': reference['tcp_relative_z_m'],
            'object_height_m': height['height_m'], 'release_margin_m': reference['release_margin_m'],
            'actual_tcp_relative_z_m': float(measured[2] - surface), 'region_center_world_m': reference['region_center_world_m'],
            'required_clearance_m': reference['required_clearance_m'], 'object_support_clearance_m': reference['support_clearance_m'],
            'gripper_support_clearance_m':reference['gripper_support_clearance_m']}
