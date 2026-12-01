"""Require a common arm workspace for the measured source and fixed release TCP."""
from copy import deepcopy

import numpy as np

from .demo_placement import TCP_HEIGHT_SOURCE, release_tcp_z
from .placement import measured_object_height, observed_object


def fixed_release_position(destination, settings, *, object_height_m, scene=None, observation=None, release_mode=None):
    """Use the same configured front TCP point as plan_place before selecting an arm."""
    reference = destination['placement_reference']
    position = np.asarray(reference['position_world_m'], dtype=float).copy()
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError('fixed_release_position_unmeasured')
    is_bin = destination['kind'] == 'bin'
    if release_mode is not None and release_mode != ('container_release' if is_bin else 'surface_setdown'):
        raise ValueError('placement_release_mode_support_mismatch')
    surface = float(reference['floor_z_m'])
    offset = settings['place_bottom_clearance_m']
    if is_bin:
        from .container_release import configure_release_region, container_release_reference

        if scene is None or observation is None:
            raise ValueError('common_arm_requires_current_container_geometry')
        destination = deepcopy(destination)
        configure_release_region(destination, settings)
        position[:2] = destination['placement_reference']['position_world_m'][:2]
        rim = container_release_reference(destination, scene, observation, settings)
        surface = rim['rim_z_m']
        offset = rim['release_margin_m']
    position[2] = release_tcp_z(surface, object_height_m, offset)
    return position.tolist()


def evaluate_transfer_workspace(lookup, snapshot, target_id, destination_id, *, settings,
                                requested_arm=None, scene=None, release_mode=None):
    target = observed_object(snapshot, target_id)
    points = np.asarray(target['points_world_m'], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('source_workspace_requires_current_geometry')
    destination = observed_object(snapshot, destination_id)
    height = measured_object_height(snapshot, target_id)
    goal = fixed_release_position(destination, settings, object_height_m=height['height_m'], scene=scene,
                                  observation=snapshot, release_mode=release_mode)
    positions = [points.mean(axis=0).tolist(), goal]
    result = {}
    for arm in ((requested_arm,) if requested_arm else ('A', 'B')):
        if arm not in {'A', 'B'}:
            raise ValueError('invalid_requested_arm')
        rows = lookup(arm, positions)
        if (not isinstance(rows, list) or len(rows) != 2 or any(
                not isinstance(row, dict) or type(row.get('reachable')) is not bool
                or row.get('position_world_m') != position for row, position in zip(rows, positions))):
            raise ValueError('invalid_workspace_lookup_response')
        result[arm] = {'arm': arm, 'target_id': target_id, 'destination_id': destination_id,
            'source': rows[0], 'destination': rows[1], 'estimated_release_tcp_world_m': goal,
            'reachable': rows[0]['reachable'] and rows[1]['reachable'],
            'feasibility_scope': 'same_arm_source_and_estimated_release_tcp_workspace',
            'release_height_source': TCP_HEIGHT_SOURCE, 'object_height_measurement': height,
            'actual_grasp_tcp_requires_release_goal_recheck': True,
            'collision_checked': False, 'complete_path_status': 'not_planned'}
    return result
