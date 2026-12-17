"""Bind explicit placement constraints to the measured support and the selected grasp."""
from copy import deepcopy

import numpy as np
from scipy.spatial import ConvexHull

from ...workcell.pose_language import quoted_base_xy


def bind_pose_request(task, destination_ref, visit, zone):
    request = next((entry for entry in task.get('placement_pose_requests', ())
                    if entry['destination_ref'] == destination_ref and entry['visit'] == visit), None)
    if request is None:
        return {}
    evidence = deepcopy(request)
    point = evidence.get('point_kind')
    if point == 'registered_point':
        station = zone.get('station_a_region') or {}
        if (station.get('configured_marker_id') != destination_ref or station.get('table_id') != zone['support_entity_id']
                or station.get('source') != 'configured_xy_measured_support'):
            raise ValueError('registered_placement_point_unresolved')
        xy = station['center_world_xy_m']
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
