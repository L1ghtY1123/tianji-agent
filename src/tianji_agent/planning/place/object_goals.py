"""Compose absolute object poses with the grasp, using the same transform before and after lift."""

import numpy as np

from ...perception.geometry.measured_regions import region_contains_xy
from ..carrying import held_geometry_points, selected_grasp_pose
from .release_pose import RELEASE_MARGIN_M, release_tcp_z, sphere_array
from .containers import container_release_reference, release_mode
from .surfaces import held_object_height, measured_object_height, visible_reference_tool_m
from .zone import placement_constraint_mask
from . import DEMO_POLICY, OBJECT_POLICY
from ...perception.geometry.object_obb import current_object_obb
from ...perception.geometry.support_geometry import registered_cad_bounds
from ...perception.geometry.observation_geometry import observed_object
from ...robot.frames import rigid_matrix
from ...task_graph.evidence_versions import digest
from ...workcell.named_positions import TABLE_POSITION


DEMO_OBJECT_HEIGHT_M = 0.110


def support_plane(observation, destination, zone):
    ref = destination['placement_reference']
    if 'plane' in ref:
        normal, offset = ref['plane']['normal_world'], ref['plane']['offset_m']
    elif ref['support_entity_id'] in observation.get('demo_tables', {}).get('tables', {}):
        table = observation['demo_tables']['tables'][ref['support_entity_id']]
        normal, offset = table['normal'], table['plane_offset_m']
    else:
        # Registered horizontal top surfaces expose a measured top height.
        if ref.get('source') != 'measured_object_surface':
            raise ValueError('placement_support_plane_unobserved')
        normal, offset = ref['normal'], ref['plane_offset_m']
    normal = np.asarray(normal, float)
    length = np.linalg.norm(normal)
    if normal.shape != (3,) or not np.isfinite([*normal, offset]).all() or length <= 0 or normal[2] <= 0:
        raise ValueError('placement_support_plane_invalid')
    return normal / length, float(offset)/length


def transform_spheres(pose, spheres):
    return spheres[:, :3] @ pose[:3, :3].T + pose[:3, 3]


def object_pose(observation, obj):
    cad = obj.get('cad')
    if cad is None:
        return rigid_matrix(current_object_obb(observation, obj)['T_world_obb'])
    if not registered_cad_bounds(cad, obj['id'], observation):
        raise ValueError('current_cad_bounds_missing')
    return rigid_matrix(cad['T_world_object'])


def demo_tcp_position(reference):
    return [*reference['target_reference_world_xy_m'],
            release_tcp_z(reference['release_surface_z_m'], DEMO_OBJECT_HEIGHT_M, RELEASE_MARGIN_M)]


def demo_release_candidate(observation, target, destination, zone):
    station = zone.get('station_a_region') or {}
    if (destination['id'] != TABLE_POSITION or station.get('configured_marker_id') != TABLE_POSITION
            or station['table_id'] != zone['support_entity_id'] or release_mode(zone['intent']) != 'surface_setdown'):
        raise ValueError('registered_placement_point_unresolved')
    normal, offset = support_plane(observation, destination, zone)
    xy = station['center_world_xy_m']
    candidate = {'candidate_index': 0, 'target_reference_world_xy_m': list(xy),
                 'demo_object_height_m': DEMO_OBJECT_HEIGHT_M,
                 'release_surface_z_m': float(-(offset + normal[:2] @ xy) / normal[2]),
                 'support_plane_world': [*normal.tolist(), offset], 'release_margin_m': RELEASE_MARGIN_M,
                 'object_height_measurement': measured_object_height(observation, target)}
    candidate['position_world_m'] = demo_tcp_position(candidate)
    return candidate


def demo_release_rotation(rotation):
    """Rotate the whole tool by the shortest arc from its +Z to its projection in base XZ."""
    axis = rotation[:, 2] / np.linalg.norm(rotation[:, 2])
    projected = axis.copy()
    projected[1] = 0.
    length = np.linalg.norm(projected)
    if length < 1.e-9:
        raise ValueError('release_z_projection_undefined')
    projected /= length
    x, y, z = np.cross(axis, projected)
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    turn = np.eye(3) + skew + skew @ skew / (1. + axis @ projected)
    # Re-orthogonalize the measured frame without a residual lateral component.
    y_axis = np.cross(projected, turn @ rotation[:, 0])
    y_axis /= np.linalg.norm(y_axis)
    return np.column_stack((np.cross(y_axis, projected), y_axis, projected))


def verified_pose(reference, grasp):
    """Resolve a release in Link_Base. Only the demonstration specifies TCP coordinates."""
    grasp = rigid_matrix(grasp)
    if not np.allclose(reference['T_world_tcp_at_grasp'], grasp, atol=1.e-9, rtol=0):
        raise ValueError('object_release_reference_changed')
    policy = reference['orientation_policy']
    if policy == DEMO_POLICY:
        pose = grasp.copy()
        pose[:3, :3] = demo_release_rotation(grasp[:3, :3])
        pose[:3, 3] = demo_tcp_position(reference)
        return pose
    if policy != OBJECT_POLICY:
        raise ValueError('invalid_release_policy')
    pick = rigid_matrix(reference['T_world_object_at_pick'])
    release = rigid_matrix(reference['T_world_object'])
    return rigid_matrix(release @ np.linalg.inv(pick) @ grasp)


def release_references(observation, target, destination, zone, scene):
    binding = zone['semantic_evidence']['binding']
    if (binding['target_id'] != target or binding['destination_id'] != destination['id']
            or zone['destination_id'] != destination['id'] or zone['scene_token'] != scene['scene_token']
            or any(zone[k] != observation[k] for k in ('observation_id', 'generation'))):
        raise ValueError('release_binding_changed')
    policy = zone['policy']
    common = {'orientation_policy': policy, 'height_source': policy, 'position_source': policy,
              'object_id': target, 'scene_token': scene['scene_token'], 'release_mode': release_mode(zone['intent'])}
    if policy == DEMO_POLICY:
        candidate = demo_release_candidate(observation, target, destination, zone)
        if zone['release_candidates'] != [candidate]:
            raise ValueError('object_release_reference_changed')
        yield {**common, **candidate}
        return
    if policy != OBJECT_POLICY:
        raise ValueError('invalid_release_policy')
    current = object_pose(observation, observed_object(observation, target))
    if not np.array_equal(current, zone['T_world_object_at_pick']):
        raise ValueError('placement_object_frame_changed')
    normal, offset = support_plane(observation, destination, zone)
    common.update(T_world_object_at_pick=current.tolist(), request_hash=zone['semantic_evidence']['request_hash'],
                  support_plane_world=[*normal.tolist(), offset], object_height_measurement=measured_object_height(observation, target))
    for candidate in zone['release_candidates']:
        xy = rigid_matrix(candidate['T_world_object'])[:2, 3].tolist()
        surface_z = float(-(offset + normal[:2] @ xy) / normal[2])
        yield {**common, **candidate, 'target_reference_world_xy_m': xy,
               'release_surface_z_m': surface_z, 'release_margin_m': None}


def release_geometry(observation, destination, holding, request, zone, scene, gripper, clearance):
    """Measure the hand, load and bin once for this bound set of release poses."""
    from .bin_clearance import BinDepthClearance

    if not np.isfinite(clearance) or clearance < 0:
        raise ValueError('release_binding_changed')
    hand = sphere_array(gripper)
    held = sphere_array(holding['attachment_evidence']['attachment_spheres_tool_m'])
    rim = depth = None
    if release_mode(request) == 'container_release':
        rim = container_release_reference(destination, scene, observation)
        spheres = np.vstack([hand, held])
        reach = float(np.max(np.linalg.norm(spheres[:, :3], axis=1) + spheres[:, 3])) + clearance
        depth = BinDepthClearance(observation, zone, rim['rim_z_m'], reach)
    return hand, held, rim, depth


def release_goal(observation, destination, holding, request, zone, geometry, clearance, reference):
    """Reject unsafe candidates without changing their height or orientation."""
    target = holding['instance_id']
    if (request['destination_id'] != destination['id'] or request['object_id'] != target
            or holding['measurement_provenance']['reference_observation_id'] != observation['observation_id']):
        raise ValueError('release_binding_changed')
    grasp = selected_grasp_pose(holding, attached=True)
    mode = release_mode(request)
    if mode != reference['release_mode'] or held_object_height(holding) != reference['object_height_measurement']:
        raise ValueError('release_binding_changed')
    normal, offset = support_plane(observation, destination, zone)
    xy, surface_z = reference['target_reference_world_xy_m'], reference['release_surface_z_m']
    hand, held, rim, depth = geometry
    ref = {**reference, 'region_id': request['region_id'], 'layout_revision': request['layout_revision'],
           'T_world_tcp_at_grasp': grasp.tolist()}
    if rim is not None:
        ref.update(rim_z_m=rim['rim_z_m'], rim_provenance=rim['rim_provenance'])
    pose = verified_pose(ref, grasp)
    centers, fingers = transform_spheres(pose, held), transform_spheres(pose, hand)
    object_gap = float((centers @ normal + offset - held[:, 3]).min())
    hand_gap = float((fingers @ normal + offset - hand[:, 3]).min())
    if min(object_gap, hand_gap) < clearance - 1.e-8:
        raise ValueError('release_support_clearance')
    obj = pose[:3, :3] @ visible_reference_tool_m(holding) + pose[:3, 3]
    if rim is not None:
        # The rim supplies a height, not a solid plane across the open container.
        if depth.shift_to_clear(np.vstack([fingers, centers]), np.r_[hand[:, 3], held[:, 3]], clearance) > 1.e-8:
            raise ValueError('release_bin_depth_collision')

    if rim is not None:
        footprint = np.array([obj[:2]])
    else:
        footprint = np.vstack([centers[:, :2] + held[:, 3:4] * [x, y]
                               for x in (-1., 1.) for y in (-1., 1.)])
    if not placement_constraint_mask([xy], footprint - xy, zone).item():
        raise ValueError('release_outside_bound_region')
    reference = destination['placement_reference']
    if reference.get('named_position'):
        # Use the carried geometry in its release pose, including any off-center grasp.
        support = reference.get('support_measurement') or {}
        if (support.get('support_entity_id') != zone['support_entity_id']
                or support.get('observation_id') != zone['observation_id']
                or support.get('generation') != zone['generation']):
            raise ValueError('placement_support_geometry_stale:' + destination['id'])
        points = held_geometry_points(holding)
        projected = points @ pose[:2, :3].T + pose[:2, 3]
        if not len(projected) or not region_contains_xy(projected, support.get('region_polygon_world_xy_m')).all():
            raise ValueError('release_outside_measured_support')
    if reference.get('placement_conditions'):
        from .relations import _vertices, allowed_placements
        delta = pose @ np.linalg.inv(grasp)
        settled = _vertices(observation, target) @ delta[:3, :3].T + delta[:3, 3]
        settled[:, 2] -= np.min(settled @ normal + offset) / normal[2]
        if not allowed_placements(observation, settled, np.zeros((1, 3)), reference).item():
            raise ValueError('release_violates_relation')
    ref.update(position_world_m=pose[:3, 3].tolist(), object_reference_world_m=obj.tolist(),
               tcp_relative_z_m=float(pose[2, 3]-surface_z), region_center_world_m=[*xy, zone['floor_z_m']],
               support_clearance_m=object_gap, gripper_support_clearance_m=hand_gap,
               minimum_support_clearance_m=clearance, required_clearance_m=clearance,
               tool_reference_point_m=[0., 0., 0.])
    ref['input_sha256'] = digest(ref)
    return {'T_world_tcp': pose.tolist(), 'destination_id': destination['id'], 'candidate_index': ref['candidate_index'],
            'frame': 'world', 'source': ref['orientation_policy'], 'object_reference_world_m': obj.tolist(), 'release_reference': ref}
