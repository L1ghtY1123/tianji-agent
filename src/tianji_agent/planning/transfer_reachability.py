"""Screen pickup and destination against the same arm's offline position workspace."""

import numpy as np

from ..perception.geometry.observation_geometry import observed_object
from .place import TASK1_POLICY
from .place.object_goals import support_plane
from .place.zone import SURFACE_SAMPLE_SPACING_M, placement_constraint_mask


def _destination_points(snapshot, destination, zone):
    if zone['policy'] == TASK1_POLICY:
        return np.asarray([row['position_world_m'] for row in zone['release_candidates']], dtype=float)

    # The object poses are still pending. Use only the bound support, never a guessed grasp.
    reference = destination['placement_reference']
    xy = zone['explicit_placement_pose'].get('center_world_xy_m')
    if xy is not None or reference.get('fixed_xy') or reference.get('precise_xy'):
        positions = np.array([xy if xy is not None else reference['position_world_m'][:2]], dtype=float)
    else:
        polygon = np.asarray(zone['polygon_world_xy_m'], dtype=float)
        axes = [np.linspace(lo, hi, int(np.ceil((hi - lo) / SURFACE_SAMPLE_SPACING_M)) + 1)
                for lo, hi in zip(polygon.min(0), polygon.max(0))]
        grid = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
        positions = np.vstack((reference['position_world_m'][:2], polygon, grid))
    positions = positions[placement_constraint_mask(positions, [[0., 0.]], zone)]
    normal, offset = support_plane(snapshot, destination, zone)
    heights = -(positions @ normal[:2] + offset) / normal[2]
    return np.column_stack((positions, heights))


def evaluate_transfer_workspace(workspace, snapshot, target_id, destination_id, zone, *, requested_arm=None):
    target = observed_object(snapshot, target_id)
    points = np.asarray(target['points_world_m'], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('source_workspace_requires_current_geometry')
    destination = observed_object(snapshot, destination_id)
    source = points.mean(axis=0).tolist()
    region = destination['placement_reference']['position_world_m']
    samples = _destination_points(snapshot, destination, zone)
    result = {}
    for arm in ((requested_arm,) if requested_arm else ('A', 'B')):
        if arm not in {'A', 'B'}:
            raise ValueError('invalid_requested_arm')
        pickup = workspace.query(arm, [source])[0]
        hit = workspace.first_reachable(arm, samples)
        result[arm] = {'arm': arm, 'target_id': target_id, 'destination_id': destination_id,
            'source': pickup, 'destination': {'position_world_m': list(region), 'reachable': hit is not None,
                'sample_count': len(samples), 'reachable_position_world_m': hit},
            'reachable': pickup['reachable'] and hit is not None, 'feasibility_scope': 'source_and_destination_region',
            'collision_checked': False, 'complete_path_status': 'not_planned'}
    return result
