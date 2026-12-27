"""Bind explicit placement constraints to the measured support and the selected grasp."""
from copy import deepcopy

import numpy as np
from scipy.spatial import ConvexHull

from ...workcell.named_positions import TABLE_POSITION
from ...workcell.pose_language import quoted_base_xy


def registered_point_xy(destination, zone):
    ref = destination['placement_reference']
    if (destination['id'] != TABLE_POSITION or zone['destination_id'] != TABLE_POSITION
            or destination['kind'] != 'marker' or not ref.get('fixed_xy')
            or ref.get('source') != 'configured_xy_measured_support'
            or ref['support_entity_id'] != zone['support_entity_id']):
        raise ValueError('registered_placement_point_unresolved')
    return ref['position_world_m'][:2]


def bind_pose_request(task, destination_ref, visit, zone, destination):
    request = next((entry for entry in task.get('placement_pose_requests', ())
                    if entry['destination_ref'] == destination_ref and entry['visit'] == visit), None)
    if request is None:
        return {}
    evidence = deepcopy(request)
    point = evidence.get('point_kind')
    if point == 'registered_point':
        if destination_ref != destination['id']:
            raise ValueError('registered_placement_point_unresolved')
        xy = registered_point_xy(destination, zone)
    elif point == 'support_center':
        # Registered box floors and observed top surfaces both supply a measured convex support boundary.
        polygon = np.asarray(zone['polygon_world_xy_m'], dtype=float)
        vertices = polygon[ConvexHull(polygon).vertices]
        following = np.roll(vertices, -1, axis=0)
        cross = vertices[:, 0] * following[:, 1] - vertices[:, 1] * following[:, 0]
        xy = ((vertices + following) * cross[:, None]).sum(axis=0) / (3. * cross.sum())
    elif point == 'base_xy':
        xy = quoted_base_xy(request['point_quote'])
    else:
        return evidence
    xy = np.asarray(xy, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError('placement_point_geometry_invalid')
    evidence['center_world_xy_m'] = xy.tolist()
    return evidence
