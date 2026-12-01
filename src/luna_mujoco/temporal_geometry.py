"""Prepare measured visual evidence and search regions; these functions never assign an ID."""
import numpy as np

from .cameras import deproject_view
from .delivery_tracking import last_delivery

DIRECT_COVERAGE = .80


def dated_measurement(entity, dated):
    measurement = entity.get('last_position_measurement') or {}
    if measurement.get('observation_id') == dated['observation_id'] and measurement.get('visible_extent_world_m'):
        return np.asarray(measurement['position_world_m']), np.asarray(measurement['visible_extent_world_m'])
    # Old database rows predate compact extent storage. Decode one bound mask once per ID.
    view = dated.get('views', {}).get(dated.get('camera_id'), {})
    if 'mask' not in view or 'depth_m' not in view:
        return None
    points = deproject_view(view, view['mask'])
    if len(points) < 30:
        return None
    bounds = np.quantile(points, [.02, .98], axis=0)
    return bounds.mean(axis=0), bounds[1] - bounds[0]



def unchanged_mask_rgbd(row, dated, *, stationary=False):
    current = row.get('view')
    previous = dated.get('views', {}).get(row['camera_id'], {})
    if current is None or not all(k in previous for k in ('mask', 'rgb', 'valid_depth', 'depth_m', 'intrinsics', 'T_world_camera')):
        return False
    mask = row['silhouette_mask']
    old_mask = np.asarray(previous['mask'], dtype=bool)
    if (old_mask.shape != mask.shape or current['intrinsics'] != previous['intrinsics']
            or not np.allclose(current['T_world_camera'], previous['T_world_camera'], rtol=0, atol=1e-6)):
        return False
    # Compare corresponding pixels only at an unchanged calibrated camera pose.
    # Missing depth, silhouette changes and occlusion count against the agreement.
    required = DIRECT_COVERAGE * max(np.count_nonzero(old_mask), np.count_nonzero(mask))
    shared = old_mask & mask & previous['valid_depth'] & current['valid_depth']
    if stationary:
        size = max(np.count_nonzero(old_mask), np.count_nonzero(mask))
        if (np.count_nonzero(old_mask & mask) < .80 * size or np.count_nonzero(shared) < .50 * size
                or np.count_nonzero(shared) < 30):
            return False
        required = DIRECT_COVERAGE * np.count_nonzero(shared)
    if np.count_nonzero(shared) < max(30, required):
        return False
    old_depth, new_depth = previous['depth_m'][shared], current['depth_m'][shared]
    depth_ok = (old_depth > 0) & (new_depth > 0) & (np.abs(old_depth - new_depth) <= .005)
    rgb_delta = current['rgb'][shared].astype(np.int16) - previous['rgb'][shared]
    return np.count_nonzero(depth_ok & (np.abs(rgb_delta).max(axis=1) <= 8)) >= required


def vacated_mask_rgbd(view, old):
    """A moved surface exposes deeper, visually different pixels at its dated footprint."""
    if (old.get('mask') is None or old.get('depth_m') is None or old.get('valid_depth') is None
            or old.get('rgb') is None or old['mask'].shape != view['depth_m'].shape
            or old.get('intrinsics') != view['intrinsics'] or old.get('T_world_camera') is None
            or not np.allclose(old['T_world_camera'], view['T_world_camera'], atol=1e-6, rtol=0)):
        return False
    valid = old['mask'] & old['valid_depth'] & view['valid_depth'] & ~np.asarray(view.get('robot_mask', False), bool)
    n = np.count_nonzero(valid)
    if n < max(30, .50 * np.count_nonzero(old['mask'])):
        return False
    deeper = view['depth_m'][valid] - old['depth_m'][valid] > .025
    delta = view['rgb'][valid].astype(np.int16) - old['rgb'][valid]
    return np.count_nonzero(deeper & (np.abs(delta).max(axis=1) > 16)) >= .80 * n


def release_changes_in_view(previous, current, current_mask):
    """Did measured pixels change at both locations in the same calibrated view?"""
    old_mask = previous.get('mask')
    if (old_mask is None or old_mask.shape != current_mask.shape
            or previous.get('intrinsics') != current.get('intrinsics')
            or not all(key in view for key in ('T_world_camera', 'rgb', 'valid_depth', 'depth_m')
                       for view in (previous, current))
            or not np.allclose(previous['T_world_camera'], current['T_world_camera'], rtol=0, atol=1e-6)):
        return None
    valid = previous['valid_depth'] & current['valid_depth']
    for view in (previous, current):
        valid &= np.isfinite(view['depth_m']) & (view['depth_m'] > 0)
        if 'robot_mask' in view:
            valid &= ~np.asarray(view['robot_mask'], dtype=bool)
    result = {}
    for key, region in [('old_location', old_mask & ~current_mask), ('new_location', current_mask & ~old_mask)]:
        y, x = np.nonzero(region & valid)
        if len(x) < 30:
            return None
        diff = current['rgb'][y, x].astype(np.int16) - previous['rgb'][y, x]
        color = np.abs(diff).max(axis=1) > 8
        depth = np.abs(current['depth_m'][y, x] - previous['depth_m'][y, x]) > .005
        result[key] = {'pixels': len(x), 'mask_pixels': int(np.count_nonzero(region)),
                       'changed_fraction': round(float((color | depth).mean()), 3)}
    return result


def release_search_window(capture, identifier, entity, dated, span):
    """A measured release bounds the search for new pixels after a transfer."""
    motion = entity.get('last_motion_receipt') or {}
    when = motion.get('feedback_time_s')
    if (motion.get('generation') != capture['generation'] or dated.get('generation') != capture['generation']
            or when is None or dated.get('time') is None or not dated['time'] <= when < capture['time']
            or motion.get('kind') not in {'release_opened', 'release_commanded'}
            or motion.get('entity_id') != identifier):
        return None
    delivery = last_delivery(entity)
    carried = motion.get('evidence', {}).get('carried_geometry_at_open') or {}
    if (not delivery or delivery[0].get('release_motion_time_s') != when
            or motion.get('arm') != delivery[0].get('arm')
            or carried.get('destination_id') != delivery[0].get('destination_id')
            or carried.get('source_observation_id') != dated.get('observation_id')):
        return None
    opening = np.asarray(carried.get('object_reference_world_m'), dtype=float)
    if opening.shape != (3,) or not np.isfinite(opening).all() or not np.isfinite(span) or span <= 0:
        return None
    floor = (delivery[1].get('placement_region') or {}).get('floor_z_m')
    lower = float(floor) - .015 if floor is not None else opening[2] - 2 * span - .03
    return opening[:2], span + .015, lower, opening[2] + span


def in_release_window(points, window):
    xy, radius, lower, upper = window
    return ((np.linalg.norm(points[..., :2] - xy, axis=-1) <= radius)
            & (points[..., 2] >= lower) & (points[..., 2] <= upper))

