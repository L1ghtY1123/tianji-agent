"""A gravity-aligned oriented box fitted to calibrated, identity-bound measured surfaces."""
from itertools import product

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from ...robot.frames import rigid_matrix


def fit_object_obb(points, instance_id, camera_id, observation, uncertainty_m):
    points = np.asarray(points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 30 or not np.isfinite(points).all()
            or not np.isfinite(uncertainty_m) or uncertainty_m <= 0):
        raise ValueError('obb_requires_measured_surface')
    if camera_id not in ('1', '2', '3'):
        raise ValueError('obb_requires_measured_surface')
    xy = points[:, :2]
    try:
        hull = xy[ConvexHull(xy).vertices]
    except QhullError as error:
        raise ValueError('obb_footprint_unobservable') from error
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.unique(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), np.pi / 2))
    best_area = np.inf
    for angle in angles:
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        projected = hull @ rotation
        span = np.ptp(projected, axis=0)
        area = span.prod()
        if area < best_area:
            best_area = area
            axes = rotation
            center_xy = ((projected.min(0) + projected.max(0)) / 2) @ axes.T
            extent_xy = span
    low, high = np.min(points[:, 2]), np.max(points[:, 2])
    if high <= low or np.any(extent_xy <= 0):
        raise ValueError('obb_footprint_unobservable')
    pose = np.eye(4)
    pose[:2, :2] = axes
    pose[:2, 3] = center_xy
    pose[2, 3] = (low + high) / 2
    return {'source': 'single_view_depth_obb', 'instance_id': instance_id,
            'camera_id': camera_id, 'camera_ids': [camera_id],
            'observation_id': observation['observation_id'], 'generation': observation['generation'],
            'frame': 'world', 'T_world_obb': pose.tolist(), 'surface_point_count': len(points),
            'dimensions_m': np.r_[extent_xy, high - low].tolist(),
            'coverage': 'measured_visible_extent', 'measurement_uncertainty_m': uncertainty_m}


def bind_object_obb(target):
    """Use the same measured surface as GraspGen."""
    if target.get('cad') is not None or target['kind'] in {'table', 'marker'}:
        return
    camera = target['measurement_camera_selection']['selected_camera_id']
    box = fit_object_obb(target['points_world_m'], target['id'], camera,
                         target['observation_provenance'], target['uncertainty_m'])
    target['obb'] = box
    target['position'] = [row[3] for row in box['T_world_obb'][:3]]
    target['position_source'] = box['source'] + '_center'


def current_object_obb(observation, target):
    box = target.get('obb') or {}
    selection = target.get('measurement_camera_selection') or {}
    if (box.get('coverage') != 'measured_visible_extent' or target.get('cad') is not None
            or box.get('camera_ids') != [selection.get('selected_camera_id')]
            or box.get('camera_ids') != target.get('coverage', {}).get('camera_ids')
            or box.get('surface_point_count') != len(target.get('points_world_m', ()))
            or not valid_obb_cameras(box.get('source'), box)
            or box.get('frame') != 'world' or box.get('instance_id') != target['id']
            or not observation.get('observation_id')
            or any(box.get(field) != observation[field] for field in ('observation_id', 'generation'))):
        raise ValueError('object_requires_current_measured_obb')
    rigid_matrix(box['T_world_obb'])
    size = np.asarray(box['dimensions_m'], float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError('invalid_obb_dimensions')
    return box


def valid_obb_cameras(source, record):
    primary = record.get('camera_id')
    return (source == 'single_view_depth_obb' and primary in ('1', '2', '3')
            and record.get('camera_ids', [primary]) == [primary])


def box_corners(pose, size):
    transform = rigid_matrix(pose)
    dimensions = np.asarray(size, dtype=float)
    if dimensions.shape != (3,) or not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
        raise ValueError("object_extent_requires_three_positive_dimensions")
    local = np.asarray(list(product((-.5, .5), repeat=3))) * dimensions
    return local @ transform[:3, :3].T + transform[:3, 3]


def require_published_obb(scene, box):
    """Verify the collision layer associated with this measured box before reuse."""
    bounds = scene.get('collision_layer_bounds') or {}
    identifier = box['instance_id']
    layer = (bounds.get('layers') or {}).get('semantic_instance::' + identifier) or {}
    corners = box_corners(box['T_world_obb'], box['dimensions_m'])
    if (not scene.get('scene_token') or bounds.get('scene_token') != scene['scene_token']
            or any(scene.get(k) != box[k] or bounds.get(k) != box[k] or layer.get(k) != box[k]
                   for k in ('observation_id', 'generation'))
            or layer.get('instance_id') != identifier or layer.get('enabled') is not True
            or layer.get('kind') != 'cuboid' or layer.get('source') != 'published_cuboid_bounds'
            or layer.get('geometry_source') != box['source'] or layer.get('camera_ids') != box['camera_ids']):
        raise ValueError('object_obb_layer_unavailable:' + identifier)
    for key, edge in (('minimum_world_m', corners.min(0)), ('maximum_world_m', corners.max(0))):
        published = np.asarray(layer.get(key), dtype=float)
        if published.shape != (3,) or not np.allclose(published, edge, rtol=0, atol=1e-6):
            raise ValueError('object_obb_layer_unavailable:' + identifier)
