"""Compose absolute object poses with the grasp, using the same transform before and after lift."""

import numpy as np

from ...perception.geometry.measured_regions import region_contains_xy
from ..carrying import held_geometry_points, selected_grasp_pose
from .release_pose import RELEASE_MARGIN_M, release_tcp_z, sphere_array
from .containers import container_release_reference, release_mode
from .surfaces import PlacementError, held_object_height, measured_object_height, visible_reference_tool_m
from .explicit_pose import registered_point_xy
from .zone import placement_constraint_mask
from . import TASK1_POLICY, HEIGHT_OFFSETS_M, OBJECT_POLICY
from ...perception.geometry.object_obb import current_object_obb
from ...perception.geometry.support_geometry import registered_cad_bounds
from ...perception.geometry.observation_geometry import observed_object
from ...robot.frames import rigid_matrix
from ...task_graph.evidence_versions import digest


TASK1_MIN_HEIGHT_M = .105


def support_plane(observation, destination, zone):
    ref = destination['placement_reference']
    if ref.get('source') in {'measured_table_region', 'configured_xy_measured_support'}:
        from ...perception.geometry.support_geometry import current_table_surface
        table = current_table_surface(observation, ref['support_entity_id'])
        if not table:
            raise ValueError('placement_support_geometry_missing:' + ref['support_entity_id'])
        normal, offset = table['normal'], table['plane_offset_m']
    elif 'plane' in ref:
        normal, offset = ref['plane']['normal_world'], ref['plane']['offset_m']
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
    return np.asarray(cad['T_world_object'])


def bin_release_poses(observation, target, destination, zone, sites, clearance):
    """Intersect head-image hints with the measured opening. Only propose poses, never approve a path."""
    if not sites or len(sites) != 4 or len({tuple(xy) for xy in sites}) != 4:
        return []
    head = observation['views']['3']
    height, width = head['depth_m'].shape
    k = head['intrinsics']
    camera = np.asarray(head['T_world_camera'])
    rays = (np.asarray(sites) * [width, height] / 1000 - [k['cx'], k['cy']]) / [k['fx'], k['fy']]
    directions = np.column_stack((rays, np.ones(len(rays)))) @ camera[:3, :3].T
    ref = destination['placement_reference']
    normal, offset = support_plane(observation, destination, zone)
    distances = directions @ normal
    if not np.all(distances < 0):
        return []
    depth = (ref['region_measurement']['opening_height_m'] - offset - normal @ camera[:3, 3]) / distances
    centers = camera[:2, 3] + directions[:, :2] * depth[:, None]
    if not (np.all(depth > 0) and np.isfinite(centers).all()
            and region_contains_xy(centers, zone['polygon_world_xy_m']).all()):
        return []
    from .relations import _vertices

    pick = object_pose(observation, observed_object(observation, target))
    vertices = _vertices(observation, target)
    center_offset = (vertices.max(axis=0) + vertices.min(axis=0))[:2] / 2 - pick[:2, 3]
    poses = []
    for index, xy in enumerate(centers):
        pose = pick.copy()
        pose[:2, 3] = xy - center_offset
        pose[2, 3] += ref['rim_z_m'] + clearance - vertices[:, 2].min()
        poses.append({'candidate_index': index, 'T_world_object': pose.tolist()})
    return poses


def task1_tcp_position(reference):
    return [*reference['target_reference_world_xy_m'],
            release_tcp_z(reference['release_surface_z_m'], TASK1_MIN_HEIGHT_M, reference['height_offset_m'])]


def task1_release_candidates(observation, target, destination, zone):
    if release_mode(zone['intent']) != 'surface_setdown':
        raise ValueError('registered_placement_point_unresolved')
    xy = registered_point_xy(destination, zone)
    normal, offset = support_plane(observation, destination, zone)
    common = {'target_reference_world_xy_m': list(xy),
              'release_surface_z_m': float(-(offset + normal[:2] @ xy) / normal[2]),
              'support_plane_world': [*normal.tolist(), offset], 'release_margin_m': RELEASE_MARGIN_M,
              'object_height_measurement': measured_object_height(observation, target)}
    candidates = []
    for i, height in enumerate(HEIGHT_OFFSETS_M):
        candidate = {**common, 'candidate_index': i, 'height_offset_m': height}
        candidate['position_world_m'] = task1_tcp_position(candidate)
        candidates.append(candidate)
    return candidates


def verified_pose(reference, grasp):
    """Resolve a release in Link_Base. Only task1 specifies TCP coordinates."""
    grasp = rigid_matrix(grasp)
    if not np.allclose(reference['T_world_tcp_at_grasp'], grasp, atol=1.e-9, rtol=0):
        raise ValueError('object_release_reference_changed')
    policy = reference['orientation_policy']
    if policy == TASK1_POLICY:
        pose = grasp.copy()
        pose[:3, 3] = task1_tcp_position(reference)
        return pose
    if policy != OBJECT_POLICY:
        raise ValueError('invalid_release_policy')
    pick = rigid_matrix(reference['T_world_object_at_pick'])
    release = rigid_matrix(reference['T_world_object'])
    return rigid_matrix(release @ np.linalg.inv(pick) @ grasp)


def release_references(observation, target, destination, zone, scene):
    binding = zone['semantic_evidence']['binding']
    if (binding['target_id'] != target or binding['destination_id'] != destination['id']
            or zone['destination_id'] != destination['id'] or scene.get('target_id') != target
            or any(not zone[k] == observation[k] == scene[k] for k in ('observation_id', 'generation'))):
        raise ValueError('release_binding_changed')
    policy = zone['policy']
    common = {'orientation_policy': policy, 'height_source': policy, 'position_source': policy,
              'object_id': target, 'scene_token': scene['scene_token'], 'release_mode': release_mode(zone['intent'])}
    if policy == TASK1_POLICY:
        candidates = task1_release_candidates(observation, target, destination, zone)
        if zone['release_candidates'] != candidates:
            raise ValueError('object_release_reference_changed')
        for candidate in candidates:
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
    return hand, held, rim, depth, held_geometry_points(holding)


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
    hand, held, rim, depth, points = geometry
    ref = {**reference, 'region_id': request['region_id'], 'layout_revision': request['layout_revision'],
           'T_world_tcp_at_grasp': grasp.tolist()}
    if rim is not None:
        ref.update(rim_z_m=rim['rim_z_m'], rim_provenance=rim['rim_provenance'])
    pose = verified_pose(ref, grasp)
    centers, fingers = transform_spheres(pose, held), transform_spheres(pose, hand)
    gaps = centers @ normal + offset - held[:, 3]
    sphere_gap = float(gaps.min())
    hand_gap = float((fingers @ normal + offset - hand[:, 3]).min())
    # Report both representations. Only ordinary placement also gates on the measured model.
    model_gap = float((points @ (pose[:3, :3].T @ normal)).min() + pose[:3, 3] @ normal + offset)
    object_gap = min(sphere_gap, model_gap) if zone['policy'] == OBJECT_POLICY else sphere_gap
    if min(object_gap, hand_gap) < clearance - 1.e-8:
        raise PlacementError('release_support_clearance', {
            'attachment_gap_m': sphere_gap, 'model_gap_m': model_gap, 'gripper_gap_m': hand_gap,
            'required_m': clearance, 'sphere_count': len(held), 'closest_sphere_index': int(gaps.argmin())})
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
