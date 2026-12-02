"""Measured spatial evidence for visual identity; never assigns permanent IDs."""
import numpy as np
from scipy.ndimage import label as connected_components

MINIMUM_DEPTH_POINTS = 30
MINIMUM_DEPTH_FRACTION = .5
FRAME = 'world (Link_Base): metres, +X robot-forward, +Y robot-left, +Z up'


def head_wrist_pair(left, right):
    return (left == '3' and right in ('1', '2')) or (right == '3' and left in ('1', '2'))


def candidate_depth_evidence(capture, candidate):
    """Summarize calibrated, measured per-mask world points in the full view."""
    points = np.asarray(candidate.get('points', []), dtype=float)
    mask = np.asarray(candidate.get('silhouette_mask', []), dtype=bool)
    mask_pixels = int(np.count_nonzero(mask))
    evidence = {'source': 'same_capture_mask_depth_and_calibration', 'frame': FRAME,
        'observation_id': capture.get('observation_id'), 'generation': capture.get('generation'),
        'capture_time_s': capture.get('time'), 'camera_id': candidate['camera_id'],
        'calibration_id': capture.get('views', {}).get(candidate['camera_id'], {}).get('calibration_id'),
        'scope': 'visible_surface_only', 'mask_pixel_count': mask_pixels, 'status': 'unavailable'}
    if mask.ndim == 2 and mask_pixels:
        components, count = connected_components(mask)
        rows, columns = np.nonzero(mask)
        box_pixels = (int(rows.max()) - int(rows.min()) + 1) * (int(columns.max()) - int(columns.min()) + 1)
        evidence.update(mask_component_count=count,
            largest_mask_component_pixels=int(np.bincount(components.ravel())[1:].max()),
            mask_bbox_fill_fraction=mask_pixels / box_pixels)
    if points.ndim != 2 or points.shape[1] != 3:
        return evidence
    points = points[np.isfinite(points).all(axis=1)]
    fraction = min(1., len(points) / mask_pixels) if mask_pixels else 0.
    evidence.update(valid_point_count=len(points), valid_depth_fraction=fraction)
    if not len(points):
        return evidence
    bounds = np.quantile(points, [.02, .98], axis=0)
    evidence.update(status='measured' if len(points) >= MINIMUM_DEPTH_POINTS and fraction >= MINIMUM_DEPTH_FRACTION else 'insufficient',
        visible_surface_center_world_m=np.median(points, axis=0).tolist(),
        visible_bounds_world_m=bounds.tolist(), bounds_quantiles=[.02, .98],
        full_visible_bounds_world_m=[points.min(axis=0).tolist(), points.max(axis=0).tolist()])
    return evidence
