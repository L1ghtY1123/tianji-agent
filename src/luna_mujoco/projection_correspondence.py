"""Compare two masks on depth-supported samples shared by the calibrated RGBD views."""
import numpy as np

from .association_depth import MINIMUM_DEPTH_POINTS, head_wrist_pair
from .association_geometry import CROSS_VIEW_TOLERANCE_M, project_samples
from .cameras import deproject_view


LIMITED_COVERAGE = frozenset({"no_common_surface", "insufficient_common_surface"})


def _project_once(source, target):
    """Pair source and receiver pixels independently of either candidate mask."""
    depth = source['depth_m']
    valid = np.asarray(source['valid_depth'], dtype=bool) & np.isfinite(depth) & (depth > 0)
    if 'robot_mask' in source:
        valid &= ~np.asarray(source['robot_mask'], dtype=bool)
    source_pixels = np.flatnonzero(valid)
    points = deproject_view(source, valid)
    indices, y, x, z = project_samples(points, target)
    receiver = y * target['depth_m'].shape[1] + x

    # One measured source surface per receiver pixel. Foreground outside the
    # source candidate also participates in occlusion.
    order = np.lexsort((z, receiver))
    receiver, first = np.unique(receiver[order], return_index=True)
    front = order[first]
    source_pixels = source_pixels[indices[front]]
    z = z[front]
    depth = target['depth_m'].ravel()[receiver]
    valid = np.asarray(target['valid_depth'], dtype=bool).ravel()[receiver] & np.isfinite(depth) & (depth > 0)
    if 'robot_mask' in target:
        valid &= ~np.asarray(target['robot_mask'], dtype=bool).ravel()[receiver]
    visible = valid & (z <= depth + CROSS_VIEW_TOLERANCE_M)
    common = valid & (np.abs(z - depth) <= CROSS_VIEW_TOLERANCE_M)
    return source_pixels, receiver, visible, common


def directional_evidence(source, target, cache):
    # Reuse the same pixel pairs for all candidates in this frozen camera pair.
    key = source['observation_id'], source['generation'], source['camera_id'], target['camera_id']
    if key not in cache:
        cache[key] = _project_once(source['view'], target['view'])
    src, dst, visible, common = cache[key]
    a = np.asarray(source['mask'], dtype=bool).ravel()[src]
    b = np.asarray(target['mask'], dtype=bool).ravel()[dst]
    source_n = int(np.count_nonzero(a & common))
    target_n = int(np.count_nonzero(b & common))
    hits = int(np.count_nonzero(a & b & common))
    union = source_n + target_n - hits
    return {'source_camera_id': source['camera_id'], 'target_camera_id': target['camera_id'],
            'common_view_pixels': int(np.count_nonzero(common)),
            'projected_pixels': int(a.sum()), 'visible_pixels': int(np.count_nonzero(a & visible)),
            'source_common_pixels': source_n, 'target_common_pixels': target_n,
            'matched_pixels': hits, 'common_union_pixels': union,
            'common_iou': hits / union if source_n and target_n else None,
            'tolerance_m': CROSS_VIEW_TOLERANCE_M}


def direction_decision(evidence, spatial):
    smaller = min(evidence['source_common_pixels'], evidence['target_common_pixels'])
    if smaller == 0:
        return 'no_common_surface'
    if smaller < MINIMUM_DEPTH_POINTS:
        return 'insufficient_common_surface'
    hits = evidence['matched_pixels']
    if spatial['status'] == 'separated':
        # Disjoint projections only corroborate separation when both candidate
        # surfaces were actually observed in the common depth samples.
        return 'distinct' if hits <= .05 * smaller else 'inconclusive'
    if evidence['common_iou'] >= .40 or hits >= .75 * smaller:
        return 'same' if hits >= MINIMUM_DEPTH_POINTS else 'insufficient_common_surface'
    return 'inconclusive'


def pair_correspondence(a, b, spatial, cache):
    if (a['observation_id'], a['generation']) != (b['observation_id'], b['generation']):
        raise ValueError('same_capture_pair_required')
    if not head_wrist_pair(a['camera_id'], b['camera_id']):
        raise ValueError('head_wrist_pair_required')
    source, target = (a, b) if a['camera_id'] == '3' else (b, a)
    directions = []
    for src, dst in ((source, target), (target, source)):
        evidence = directional_evidence(src, dst, cache)
        comparison = direction_decision(evidence, spatial)
        evidence['comparison'] = comparison
        directions.append(evidence)
        if comparison in ('same', 'distinct'):
            break
    return comparison == 'same', comparison == 'distinct', directions
