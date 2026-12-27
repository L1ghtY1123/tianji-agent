"""Select and clean one registered depth view per observed instance."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..errors import PerceptionError
from ..instances.association_depth import MINIMUM_DEPTH_FRACTION, MINIMUM_DEPTH_POINTS
from .cameras import clipped_mask_views
from .surfaces import table_surface_mask


SAMPLE_SPACING_M = .001
COMPONENT_CELL_M = .010


def first_voxel_indices(points, resolution):
    cells = np.ascontiguousarray(np.floor(points / resolution), dtype=np.int64)
    keys = cells.view(np.dtype((np.void, 3 * cells.itemsize))).reshape(-1)
    return np.sort(np.unique(keys, return_index=True)[1])


def _surface_components(points):
    """Label touching occupied cells in one measured surface."""
    cells = np.ascontiguousarray(np.floor(points / COMPONENT_CELL_M), dtype=np.int64)
    keys = cells.view(np.dtype((np.void, 3 * cells.itemsize))).reshape(-1)
    _, representatives, inverse = np.unique(keys, return_index=True, return_inverse=True)
    occupied = cells[representatives]
    edges = cKDTree(occupied).query_pairs(1, p=np.inf, output_type='ndarray')
    size = len(occupied)
    graph = coo_matrix((np.ones(len(edges), bool), (edges[:, 0], edges[:, 1])), shape=(size, size))
    _, components = connected_components(graph, directed=False)
    return components[inverse]


def measured_mask_surface(group, table, observation, *, for_cad, depth_counts, required_camera_id):
    identifier = group[0].get('entity_id')
    if not isinstance(identifier, str) or not identifier or any(row.get('entity_id') != identifier for row in group):
        raise ValueError('visual_identity_entity_required')
    by_camera = {}
    for row in group:
        camera = row['camera_id']
        if (camera not in {'1', '2', '3'} or camera in by_camera
                or any(row.get(k, observation[k]) != observation[k] for k in ('observation_id', 'generation'))):
            raise ValueError('object_surface_requires_unique_current_masks')
        by_camera[camera] = row
    camera = required_camera_id
    if camera not in {'3', '2'}:
        raise ValueError('invalid_measurement_camera')
    left_only = camera == '2'
    row = by_camera.get(camera)
    minimum = 33 if for_cad else MINIMUM_DEPTH_POINTS
    valid = depth_counts.get(camera, 0)
    area = np.count_nonzero(row['silhouette_mask']) if row is not None else 0
    if row is None or valid < minimum or not area or valid < MINIMUM_DEPTH_FRACTION * area:
        if left_only:
            raise PerceptionError('grasp_view_has_insufficient_mask_points', details={
                'target_id': identifier, 'status': 'unknown', 'observation_id': observation['observation_id'],
                'required_camera_id': camera, 'valid_depth_pixels_by_camera': depth_counts,
                'message': 'Task 1 取件需要左腕相机 2 的本帧粉件掩码和可用深度点云。'})
        raise ValueError('instance_visible_depth_insufficient')

    assumptions = ['visible_surface_only']
    raw = np.asarray(row['points'], dtype=np.float32)
    keep = np.isfinite(raw).all(axis=1)
    if not table and not for_cad and row['kind'] == 'object':
        # An OBB cannot include an unchecked support plane.
        raise ValueError('instance_visible_depth_insufficient_above_support')
    if table and row['kind'] != 'bin':
        on_table = table_surface_mask(raw, table, max(.002, table.get('uncertainty_m', .003)))
        if on_table.any():
            assumptions.append('table_plane_pixels_removed')
        keep &= ~on_table
    indices = np.flatnonzero(keep)
    indices = indices[first_voxel_indices(raw[indices], SAMPLE_SPACING_M)]
    usable = len(indices)
    if usable < MINIMUM_DEPTH_POINTS:
        raise ValueError('instance_visible_depth_insufficient_above_support')
    if not for_cad:
        labels = _surface_components(raw[indices])
        distribution = np.bincount(labels)
        best = int(distribution.argmax())
        count = int(distribution[best])
        if count < MINIMUM_DEPTH_POINTS or 2 * count <= usable:
            raise ValueError('associated_mask_depth_components_disagree')
        indices = indices[labels == best]

    agreement = {'status': 'selected_for_registration' if for_cad else 'consistent',
                 'connected_points': len(indices), 'usable_points': usable}
    selection = {'policy': 'task1_left_wrist_only' if left_only else 'head_only',
                 'selected_camera_id': camera, 'contributing_camera_ids': [camera],
                 'eligible_camera_ids': [camera], 'clipped_camera_ids': sorted(clipped_mask_views(group)),
                 'associated_camera_ids': list(by_camera),
                 'filtered_mask_points_by_camera': {key: len(item['points']) for key, item in by_camera.items()},
                 'contributed_points_by_camera': {key: len(indices) if key == camera else 0 for key in by_camera},
                 'usable_points_in_attempted_views': {camera: usable}, 'surface_agreement_by_camera': {camera: agreement},
                 'deduplication_m': SAMPLE_SPACING_M}
    if not for_cad and row['kind'] == 'object':
        selection['grasp_depth_fraction'] = len(raw) / row['sam3_area_px']
        if selection['grasp_depth_fraction'] < MINIMUM_DEPTH_FRACTION:
            assumptions.append('insufficient_pickup_depth')
    return raw[indices], np.asarray(row['pixels_rc'])[indices], selection, assumptions


def grasp_surface_ready(target):
    return (target.get('cad') is not None or target['kind'] != 'object'
            or target['measurement_camera_selection']['grasp_depth_fraction'] >= MINIMUM_DEPTH_FRACTION)


def require_grasp_surface(target):
    if not grasp_surface_ready(target):
        selection = target['measurement_camera_selection']
        raise PerceptionError('grasp_view_has_insufficient_mask_points', details={'target_id': target['id'], 'status': 'unknown',
            'observation_id': selection['observation_id'], 'camera_selection': selection})


def best_view_mask_points(observation, target):
    """Validate the selected observation surface without reranking cameras."""
    require_grasp_surface(target)
    camera = target['measurement_camera_selection']['selected_camera_id']
    source = target.get('point_sources') or {}
    if (source.get('source') != 'associated_mask_rgbd' or source.get('frame') != 'world'
            or source.get('instance_id') != target['id'] or not observation.get('observation_id')
            or any(source.get(k) != observation.get(k) for k in ('observation_id', 'generation'))):
        raise ValueError('grasp_requires_current_bound_mask_depth')
    points = np.asarray(target['points_world_m'])
    cameras, pixels = np.asarray(source['camera_ids']), np.asarray(source['pixels_rc'])
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < MINIMUM_DEPTH_POINTS
            or not np.isfinite(points).all() or cameras.shape != (len(points),)
            or pixels.shape != (len(points), 2) or pixels.dtype.kind not in 'iu'):
        raise ValueError('invalid_mask_surface_points')
    if camera not in ('2', '3') or not np.all(cameras == camera):
        raise ValueError('grasp_requires_current_bound_mask_depth')
    view = observation['views'][camera]
    mask = view['instance_masks'].get(target['id'])
    rows, cols = pixels.T
    if (view['frame_id'] != observation['observation_id'] or view['robot_generation'] != observation['generation']
            or mask is None or rows.min() < 0 or cols.min() < 0
            or rows.max() >= mask.shape[0] or cols.max() >= mask.shape[1] or not mask[rows, cols].all()):
        raise ValueError('grasp_points_outside_current_instance_mask')
    depth = view['depth_m'][rows, cols]
    if not (view['valid_depth'][rows, cols] & np.isfinite(depth) & (depth > 0)).all():
        raise ValueError('grasp_view_depth_invalid')
    return camera, points
