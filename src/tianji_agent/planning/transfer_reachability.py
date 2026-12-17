"""Screen the grasp workspace and survey the destination before the actual grip is known."""

import numpy as np

from ..perception.geometry.observation_geometry import observed_object


def evaluate_transfer_workspace(lookup, snapshot, target_id, destination_id, *, requested_arm=None):
    target = observed_object(snapshot, target_id)
    points = np.asarray(target['points_world_m'], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('source_workspace_requires_current_geometry')
    destination = observed_object(snapshot, destination_id)
    source = points.mean(axis=0).tolist()
    region = destination['placement_reference']['position_world_m']
    result = {}
    for arm in ((requested_arm,) if requested_arm else ('A', 'B')):
        if arm not in {'A', 'B'}:
            raise ValueError('invalid_requested_arm')
        rows = lookup(arm, [source])
        if (not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict)
                or type(rows[0].get('reachable')) is not bool or rows[0].get('position_world_m') != source):
            raise ValueError('invalid_workspace_lookup_response')
        result[arm] = {'arm': arm, 'target_id': target_id, 'destination_id': destination_id,
            'source': rows[0], 'destination': {'position_world_m': list(region)},
            'reachable': rows[0]['reachable'], 'feasibility_scope': 'source_only',
            'collision_checked': False, 'complete_path_status': 'not_planned'}
    return result
