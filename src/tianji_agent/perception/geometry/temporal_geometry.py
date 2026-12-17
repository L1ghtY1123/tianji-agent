"""Check fresh RGBD against a stationary table measurement."""
import numpy as np

DIRECT_COVERAGE = .80


def unchanged_mask_rgbd(row, dated):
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
    if np.count_nonzero(shared) < max(30, required):
        return False
    old_depth, new_depth = previous['depth_m'][shared], current['depth_m'][shared]
    depth_ok = (old_depth > 0) & (new_depth > 0) & (np.abs(old_depth - new_depth) <= .005)
    rgb_delta = current['rgb'][shared].astype(np.int16) - previous['rgb'][shared]
    return np.count_nonzero(depth_ok & (np.abs(rgb_delta).max(axis=1) <= 8)) >= required
