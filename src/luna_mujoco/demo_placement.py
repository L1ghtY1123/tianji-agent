"""Fixed front TCP release poses relative to a measured table or container rim."""

from copy import deepcopy

import numpy as np

from .container_release import release_mode
from .geometry import rigid_matrix
from .placement import held_object_height


TCP_HEIGHT_SOURCE = 'measured_surface_plus_object_height_plus_configured_margin'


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


def release_rotation(mode, grasp_tcp, container_pitch_deg, *, arm):
    """Select the tool orientation in Link_Base for the bound release mode."""
    if mode == 'surface_setdown':
        return 'preserve_grasp', rigid_matrix(grasp_tcp)[:3, :3]
    if mode == 'container_release':
        if type(container_pitch_deg) not in (int, float) or not 0 <= container_pitch_deg <= 90:
            raise ValueError('container_release_pitch_out_of_range')
        angle = np.deg2rad(container_pitch_deg)
        c, s = np.cos(angle), np.sin(angle)
        if arm not in ('A', 'B'):
            raise ValueError('container_release_arm_required')
        # Columns are the physical tool axes expressed in Link_Base.
        tool_x = [0., -1. if arm == 'A' else 1., 0.]
        tool_z = [c, 0., -s]
        return 'configured_container_pitch', np.column_stack((tool_x, np.cross(tool_z, tool_x), tool_z))
    raise ValueError('placement_release_mode_required')


def fixed_release_goal(destination, holding, placement_request, attachment_spheres, gripper_spheres,
                       *, clearance_m, observation_id, release_margin_m, container_pitch_deg):
    request = placement_request
    mode = release_mode(request)
    if (mode == 'container_release') != (destination['kind'] == 'bin'):
        raise ValueError('placement_release_mode_support_mismatch')
    if request['object_id'] != holding['instance_id']:
        raise ValueError('placement_object_not_bound')
    support = destination['placement_reference']
    if support.get('observation_id', observation_id) != observation_id:
        raise ValueError('destination_support_reference_stale')
    center = np.asarray(support['position_world_m'], float)[:2]
    bound_xy = np.asarray(request['layout']['center_world_xy_m'], float)
    if (center.shape != (2,) or bound_xy.shape != (2,) or not np.isfinite(center).all()
            or not np.allclose(center, bound_xy, atol=1e-9, rtol=0)):
        raise ValueError('configured_release_point_changed')
    floor = float(support['floor_z_m'])
    surface = float(request['release_surface_z_m']) if mode == 'container_release' else floor
    height = held_object_height(holding)
    tcp_z = release_tcp_z(surface, height['height_m'], release_margin_m)
    if not np.isfinite(floor) or surface < floor:
        raise ValueError('invalid_measured_release_surface')
    grasp = rigid_matrix(holding['grasp_support_reference']['T_world_tcp_at_grasp'])
    policy, rotation = release_rotation(mode, grasp, container_pitch_deg, arm=holding['arm'])
    pose = grasp.copy()
    pose[:3, :3] = rotation
    pose[:3, 3] = [*center, tcp_z]
    position = pose[:3, 3].tolist()
    reference = {'position_constraint': 'configured_front_tcp_xyz',
        'tool_reference_point_m': [0., 0., 0.], 'target_reference_world_xy_m': center.tolist(),
        'position_world_m': position, 'region_center_world_m': position,
        'floor_z_m': floor, 'release_surface_z_m': surface, 'tcp_relative_z_m': tcp_z - surface,
        'object_height_measurement': height, 'release_margin_m': float(release_margin_m),
        'tcp_world_z_m': tcp_z, 'height_source': TCP_HEIGHT_SOURCE,
        'required_clearance_m': float(clearance_m), 'height_search_performed': False,
        'release_mode': mode, 'object_id': holding['instance_id'],
        'region_id': request.get('region_id'), 'layout_revision': request.get('layout_revision'),
        'T_world_tcp_at_grasp': grasp.tolist(),
        'attachment_spheres_tool_m': sphere_array(attachment_spheres).tolist(),
        'gripper_spheres_tool_m': sphere_array(gripper_spheres).tolist(),
        'orientation_policy': policy,
        'assumptions': ['object_rigid_relative_to_grasp_tcp']}
    if mode == 'container_release':
        reference.update(container_release_pitch_deg=container_pitch_deg, rim_z_m=surface, rim_provenance=deepcopy(request['rim_provenance']),
                         scene_token=request['scene_token'])
    return {'T_world_tcp': pose.tolist(), 'destination_id': destination['id'], 'candidate_index': 0,
        'frame': 'world', 'source': TCP_HEIGHT_SOURCE,
        'object_reference_world_m': position, 'release_reference': reference}


def release_endpoint_evidence(goal, holding, actual_tcp):
    """Check opening-time front TCP feedback against the bound release position and orientation."""
    reference = goal['release_reference']
    actual, expected = rigid_matrix(actual_tcp), rigid_matrix(goal['T_world_tcp'])
    target = np.asarray(reference['position_world_m'], float)
    surface = float(reference['release_surface_z_m'])
    height = held_object_height(holding)
    tcp_z = release_tcp_z(surface, height['height_m'], reference['release_margin_m'])
    if (reference['height_source'] != TCP_HEIGHT_SOURCE or target.shape != (3,)
            or reference['object_height_measurement'] != height
            or not np.isclose(reference['tcp_relative_z_m'], tcp_z - surface, atol=1e-9, rtol=0)
            or not np.isclose(target[2], tcp_z, atol=1e-9, rtol=0)
            or not np.isclose(reference['tcp_world_z_m'], tcp_z, atol=1e-9, rtol=0)
            or not np.allclose(target, expected[:3, 3], atol=1e-9, rtol=0)):
        raise ValueError('release_reference_position_changed')
    grasp = rigid_matrix(holding['grasp_support_reference']['T_world_tcp_at_grasp'])
    pitch = reference.get('container_release_pitch_deg')
    policy, rotation = release_rotation(reference['release_mode'], grasp, pitch, arm=holding['arm'])
    if (reference.get('orientation_policy') != policy
            or reference['object_id'] != holding['instance_id']
            or not np.allclose(grasp, reference['T_world_tcp_at_grasp'], atol=1e-9, rtol=0)
            or not np.allclose(expected[:3, :3], rotation, atol=1e-9, rtol=0)
            or not np.allclose(reference['tool_reference_point_m'], [0., 0., 0.], atol=1e-9, rtol=0)):
        raise ValueError('release_tool_reference_changed')
    measured = actual[:3, 3]
    distance = float(np.linalg.norm(measured - target))
    angle = float(np.arccos(np.clip((np.trace(actual[:3, :3].T @ expected[:3, :3]) - 1) / 2, -1, 1)))
    return {'source': 'configured_front_tcp_and_actual_tcp', 'release_mode': reference['release_mode'],
        'tool_reference_point_m': [0., 0., 0.], 'at_release_goal': bool(distance <= .005 and angle <= .05),
        'actual_reference_world_m': measured.tolist(), 'actual_object_reference_world_xy_m': measured[:2].tolist(),
        'position_error_m': distance, 'rotation_error_rad': angle, 'orientation_policy': policy,
        'tcp_z_world': actual[:3, 2].tolist(), 'target_tcp_z_world': expected[:3, 2].tolist(),
        **({'container_release_pitch_deg': pitch} if reference['release_mode'] == 'container_release' else {}),
        'reference_xy_error_m': float(np.linalg.norm(measured[:2] - target[:2])),
        'release_surface_z_m': surface, 'target_tcp_relative_z_m': reference['tcp_relative_z_m'],
        'object_height_m': height['height_m'], 'release_margin_m': reference['release_margin_m'],
        'actual_tcp_relative_z_m': float(measured[2] - surface), 'region_center_world_m': target.tolist(),
        'target_reference_world_m': target.tolist(), 'actual_tcp_world': actual.tolist(),
        'height_policy': TCP_HEIGHT_SOURCE, 'required_clearance_m': reference['required_clearance_m']}
