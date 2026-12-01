"""Measured spatial evidence for visual identity; never assigns permanent IDs."""
import numpy as np
from scipy.ndimage import label as connected_components

MINIMUM_DEPTH_POINTS = 30
MINIMUM_DEPTH_FRACTION = .5
FRAME = 'world (Link_Base): metres, +X robot-forward, +Y robot-left, +Z up'


def visible_height_range_mm(obj, observation):
    provenance = obj.get('observation_provenance', {})
    if any(provenance.get(k) != observation.get(k) for k in ('observation_id', 'generation')):
        return None
    xyz = np.asarray(obj.get('points_world_m', []), dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        return None
    z = xyz[:, 2]
    z = z[np.isfinite(z)]
    if len(z) < MINIMUM_DEPTH_POINTS:
        return None
    return np.round(np.quantile(z, [.01, .99]) * 1000, 1).tolist()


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


def spatial_relation(left, right):
    """Only reject gross same-time separation; surface agreement is not identity proof."""
    if (left.get('status') != 'measured' or right.get('status') != 'measured'
            or left.get('observation_id') != right.get('observation_id')
            or left.get('generation') != right.get('generation')):
        return {'status': 'insufficient', 'reason': 'reliable_same_capture_depth_required'}
    return _visible_bounds_relation(left, right)


def _visible_bounds_relation(left, right):
    a, b = np.asarray(left['visible_bounds_world_m']), np.asarray(right['visible_bounds_world_m'])
    gap = np.maximum(np.maximum(a[0] - b[1], b[0] - a[1]), 0.)
    separation = float(np.linalg.norm(gap))
    # Opposite faces may not overlap. A visible diagonal and a 15 cm floor
    # deliberately reserve room for unobserved object extent; 2 cm covers depth/calibration error.
    allowance = max(.15, float(np.linalg.norm(a[1] - a[0])), float(np.linalg.norm(b[1] - b[0]))) + .02
    return {'status': 'separated' if separation > allowance else 'not_separated',
        'visible_bounds_gap_m': separation, 'separation_allowance_m': allowance,
        'rule': 'visible_bounds_gap_gt_max_0.15m_or_visible_diagonal_plus_0.02m',
        'identity_proven': False}
