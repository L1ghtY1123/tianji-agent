"""A gravity-aligned oriented box fitted to calibrated, identity-bound measured surfaces."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .collision_objects import valid_obb_cameras
from .geometry import rigid_matrix


def fit_object_obb(points, instance_id, camera_ids, observation, uncertainty_m):
    points = np.asarray(points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 30 or not np.isfinite(points).all()
            or not np.isfinite(uncertainty_m) or uncertainty_m <= 0):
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
    pose = np.eye(4)
    pose[:2, :2] = axes
    pose[:2, 3] = center_xy
    pose[2, 3] = (low + high) / 2
    source = 'multiview_depth_obb' if len(camera_ids) > 1 else 'single_view_depth_obb'
    return {'source': source, 'instance_id': instance_id, 'camera_id': camera_ids[0], 'camera_ids': camera_ids,
            'observation_id': observation['observation_id'], 'generation': observation['generation'],
            'frame': 'world', 'T_world_obb': pose.tolist(), 'surface_point_count': len(points),
            'dimensions_m': np.r_[extent_xy, high - low].tolist(),
            'coverage': 'measured_visible_extent', 'measurement_uncertainty_m': uncertainty_m}


def measured_box(box):
    if box.get('coverage') == 'measured_visible_extent':
        return box
    # Earlier observations included per-face padding and sometimes an inferred bottom.
    margin = box['surface_margin_m']
    dims = np.asarray(box['dimensions_m'], float) - 2 * margin
    pose = np.array(box['T_world_obb'], dtype=float)
    result = dict(box)
    completion = result.pop('support_completion', None)
    if completion:
        low, high = completion['visible_bottom_z_m'], completion['visible_top_z_m']
        dims[2] = high - low
        pose[2, 3] = (high + low) / 2
    result.pop('surface_margin_m')
    return {**result, 'dimensions_m': dims.tolist(), 'T_world_obb': pose.tolist(),
            'coverage': 'measured_visible_extent', 'measurement_uncertainty_m': margin}


def current_object_obb(observation, target):
    box = target.get('obb') or {}
    if (not valid_obb_cameras(box.get('source'), box)
            or box.get('frame') != 'world' or box.get('instance_id') != target['id']
            or not observation.get('observation_id')
            or any(box.get(field) != observation[field] for field in ('observation_id', 'generation'))):
        raise ValueError('object_requires_current_measured_obb')
    box = measured_box(box)
    rigid_matrix(box['T_world_obb'])
    size = np.asarray(box['dimensions_m'], float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError('invalid_obb_dimensions')
    return box
