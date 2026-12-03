"""Clean and combine current, identity-bound mask depth in the calibrated world frame."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .association_depth import MINIMUM_DEPTH_POINTS
from .cameras import reference_camera


SAMPLE_SPACING_M = .001
COMPONENT_CELL_M = .010


def first_voxel_indices(points, resolution):
    cells = np.ascontiguousarray(np.floor(points / resolution), dtype=np.int64)
    keys = cells.view(np.dtype((np.void, 3 * cells.itemsize))).reshape(-1)
    return np.sort(np.unique(keys, return_index=True)[1])


def ranked_mask_views(camera_ids, valid_pixels):
    """Rank eligible views by valid source pixels; ties use head, left wrist, right wrist."""
    return sorted(camera_ids, key=lambda camera: (-valid_pixels[camera], ('3', '2', '1').index(camera)))


def _surface_components(points):
    """Label touching occupied cells once across all registered views."""
    cells = np.ascontiguousarray(np.floor(points / COMPONENT_CELL_M), dtype=np.int64)
    keys = cells.view(np.dtype((np.void, 3 * cells.itemsize))).reshape(-1)
    _, representatives, inverse = np.unique(keys, return_index=True, return_inverse=True)
    occupied = cells[representatives]
    edges = cKDTree(occupied).query_pairs(1, p=np.inf, output_type='ndarray')
    size = len(occupied)
    graph = coo_matrix((np.ones(len(edges), bool), (edges[:, 0], edges[:, 1])), shape=(size, size))
    _, components = connected_components(graph, directed=False)
    return components[inverse]


def measured_mask_surface(group, table, observation, *, fuse_views, depth_counts):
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
    counts = {camera: len(row['points']) for camera, row in by_camera.items()}
    usable, agreements = {}, {}
    parts, pixels, origins = [], [], []
    assumptions = ['visible_surface_only']
    if fuse_views:
        # Evaluate each registered view before choosing which samples share a world voxel.
        order = [c for c in ('3', '2', '1') if counts.get(c, 0)]
    else:
        order = []
        remaining = counts.copy()
        while (camera := reference_camera(remaining, MINIMUM_DEPTH_POINTS)) is not None:
            order.append(camera)
            del remaining[camera]
    for camera in order:
        row = by_camera[camera]
        raw = np.asarray(row['points'], dtype=np.float32)
        keep = np.isfinite(raw).all(axis=1)
        if row['kind'] != 'bin':
            from .demo_geometry import table_height_at
            on_table = (np.abs(raw[:, 2] - table_height_at(table, raw[:, :2])) * table.get('normal', [0, 0, 1])[2]
                        <= max(.002, table.get('uncertainty_m', .003)))
            if on_table.any() and 'table_plane_pixels_removed' not in assumptions:
                assumptions.append('table_plane_pixels_removed')
            keep &= ~on_table
        indices = np.flatnonzero(keep)
        indices = indices[first_voxel_indices(raw[indices], SAMPLE_SPACING_M)]
        usable[camera] = len(indices)
        if not len(indices) or (len(indices) < MINIMUM_DEPTH_POINTS and not row.get('sparse_depth')):
            agreements[camera] = {'status': 'insufficient_coherent_depth'}
            continue
        current = raw[indices]
        parts.append(current)
        origins.append(np.full(len(current), camera))
        rc = np.asarray(row['pixels_rc']) if 'pixels_rc' in row else np.full((len(raw), 2), -1)
        pixels.append(rc[indices])
        if not fuse_views:
            break
    if not parts:
        raise ValueError('instance_visible_depth_insufficient_above_support' if usable else 'instance_visible_depth_insufficient')
    points, cameras, coordinates = np.concatenate(parts), np.concatenate(origins), np.concatenate(pixels)
    if fuse_views:
        # Identity was established before this step. Different views can see different
        # connected surfaces of one object. Remove isolated returns within each view.
        keep = np.zeros(len(points), dtype=bool)
        for camera in np.unique(cameras):
            indices = np.flatnonzero(cameras == camera)
            if by_camera[camera].get('sparse_depth'):
                keep[indices] = True
                count = len(indices)
                status = 'cross_view_depth_verified'
            else:
                labels = _surface_components(points[indices])
                distribution = np.bincount(labels)
                best = int(distribution.argmax())
                count = int(distribution[best])
                if count >= MINIMUM_DEPTH_POINTS and 2 * count > len(indices):
                    keep[indices[labels == best]] = True
                    status = 'consistent'
                else:
                    status = 'disconnected_depth'
            agreements[camera] = {'status': status, 'connected_points': count, 'usable_points': usable[camera]}
        if not keep.any():
            raise ValueError('associated_mask_depth_components_disagree')
        points, cameras, coordinates = points[keep], cameras[keep], coordinates[keep]
    else:
        agreements[str(cameras[0])] = {'status': 'selected_for_registration'}
    camera_ids = list(dict.fromkeys(cameras.tolist()))
    if fuse_views:
        camera_ids = ranked_mask_views(camera_ids, depth_counts)
    if len(camera_ids) > 1:
        # The grasp view owns shared voxels, so all its cleaned mask points survive fusion.
        ordered = np.concatenate([np.flatnonzero(cameras == camera) for camera in camera_ids])
        unique = ordered[first_voxel_indices(points[ordered], SAMPLE_SPACING_M)]
        points, cameras, coordinates = points[unique], cameras[unique], coordinates[unique]
        camera_ids = [camera for camera in camera_ids if np.any(cameras == camera)]
    selection = {'policy': 'connected_multiview_mask_depth' if fuse_views else 'single_view_registered_depth',
                 'selected_camera_id': camera_ids[0], 'contributing_camera_ids': camera_ids,
                 'associated_camera_ids': list(by_camera), 'filtered_mask_points_by_camera': counts,
                 'contributed_points_by_camera': {camera: int((cameras == camera).sum()) for camera in by_camera},
                 'usable_points_in_attempted_views': usable, 'surface_agreement_by_camera': agreements,
                 'deduplication_m': SAMPLE_SPACING_M}
    return points, cameras, coordinates, selection, assumptions


def current_mask_points(observation, target, *, camera_id=None):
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
    if camera_id is not None:
        chosen = cameras == camera_id
        if np.count_nonzero(chosen) < MINIMUM_DEPTH_POINTS:
            raise ValueError('grasp_view_has_insufficient_mask_points')
        points, cameras, pixels = points[chosen], cameras[chosen], pixels[chosen]
    for camera in np.unique(cameras):
        view = observation['views'][camera]
        mask = view['instance_masks'].get(target['id'])
        rows, cols = pixels[cameras == camera].T
        if (view['frame_id'] != observation['observation_id'] or view['robot_generation'] != observation['generation']
                or mask is None or rows.min() < 0 or cols.min() < 0
                or rows.max() >= mask.shape[0] or cols.max() >= mask.shape[1] or not mask[rows, cols].all()):
            raise ValueError('grasp_points_outside_current_instance_mask')
        if camera_id is not None:
            depth = view['depth_m'][rows, cols]
            if not (view['valid_depth'][rows, cols] & np.isfinite(depth) & (depth > 0)).all():
                raise ValueError('grasp_view_depth_invalid')
    return points
