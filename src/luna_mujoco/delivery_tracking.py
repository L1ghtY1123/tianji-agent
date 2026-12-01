"""Keep a completed transfer and its permanent identity across later observations."""
import numpy as np
from PIL import Image, ImageDraw

from .association_depth import MINIMUM_DEPTH_FRACTION, MINIMUM_DEPTH_POINTS

from .robot_contracts import verified_timestamp_group


def last_delivery(entity):
    transfers = entity.get('transfers') or ()
    if not transfers:
        return None
    transfer = transfers[-1]
    feedback = transfer.get('release_feedback_id')
    if not feedback:
        return None
    for receipt, field in ((entity.get('container_entry') or {}, 'release_feedback_id'),
                           (entity.get('visual_release') or {}, 'action_id')):
        if receipt.get(field) == feedback:
            return transfer, receipt
    return None


def release_depth_evidence(camera, view, receipt, observation, scene_quote):
    """Assess depth where the delivered object could be seen, including the actual release XY."""
    region = receipt.get('placement_region') or {}
    endpoint = receipt.get('release_endpoint') or {}
    center = endpoint.get('actual_object_reference_world_xy_m', region.get('center_world_xy_m'))
    polygon = region.get('polygon_world_xy_m')
    evidence = {'camera_id': camera, 'status': 'unavailable', 'reason': 'release_region_not_measured'}
    if center is None or not polygon or region.get('floor_z_m') is None or not view:
        return evidence
    xy = np.asarray([center, *polygon], dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 4:
        return evidence
    world = np.column_stack((xy, np.full(len(xy), region['floor_z_m'])))
    transform = np.asarray(view['T_world_camera'])
    local = (world - transform[:3, 3]) @ transform[:3, :3]
    if not np.isfinite(local).all() or np.any(local[:, 2] <= 0):
        return evidence
    intr = view['intrinsics']
    uv = local[:, :2] / local[:, 2:3] * [intr['fx'], intr['fy']] + [intr['cx'], intr['cy']]
    depth = view['depth_m']
    height, width = depth.shape
    if np.any(uv[0] < 0) or np.any(uv[0] >= [width, height]):
        return evidence
    pixels = np.rint(uv).astype(int)
    image = Image.new('1', (width, height))
    ImageDraw.Draw(image).polygon([tuple(p) for p in pixels[1:]], fill=1)
    area = np.asarray(image, dtype=bool)
    valid = view['valid_depth'] & np.isfinite(depth) & (depth > 0)
    if 'robot_mask' in view:
        valid &= ~view['robot_mask']
    # Check a neighbourhood large enough for the existing per-mask minimum sample count.
    half = int(np.ceil(np.sqrt(MINIMUM_DEPTH_POINTS) / 2))
    x, y = pixels[0]
    patch = valid[max(0, y-half):y+half+1, max(0, x-half):x+half+1]
    # Count off-screen parts as unmeasured without discarding a well-observed release near the image edge.
    u, v = uv[1:].T
    full_area = .5 * abs(u @ np.roll(v, 1) - v @ np.roll(u, 1))
    count = int(np.count_nonzero(area & valid))
    fraction = count / max(1., full_area, int(area.sum()))
    evidence.update(valid_region_pixels=count, valid_region_fraction=fraction,
                    center_valid_pixels=int(patch.sum()), center_valid_fraction=float(patch.mean()))
    if (count < MINIMUM_DEPTH_POINTS or fraction < MINIMUM_DEPTH_FRACTION
            or patch.sum() < MINIMUM_DEPTH_POINTS or patch.mean() < MINIMUM_DEPTH_FRACTION):
        return evidence
    for row in observation.candidates:
        if row['camera_id'] != camera or row['depth_evidence'].get('status') == 'measured':
            continue
        labels = {hint.get('scene_quote') for hint in row.get('retrieval_hypotheses', ())}
        if (scene_quote == row.get('scene_quote') or scene_quote in labels) and np.any(row['silhouette_mask'] & area):
            return {**evidence, 'reason': 'candidate_depth_insufficient'}
    return {**evidence, 'status': 'measured', 'reason': 'release_region_depth_available'}


def unconfirmed_deliveries(capture, grounding, stored, visible_ids):
    """A fresh unmatched observation records visibility without undoing delivery."""
    sync = capture.get('synchronization') or {}
    verified = sync.get('same_frame') is True and sync.get('matched') is True
    if (grounding.status != 'success' or not (verified or verified_timestamp_group(sync, capture.get('readiness') or {}))
            or set(grounding.observation.coverage) != {'1', '2', '3'}):
        return {}
    pending = {}
    for identifier in stored.keys() - visible_ids:
        entity = stored[identifier]
        delivery = last_delivery(entity)
        motion = entity.get('last_motion_receipt') or {}
        if (entity['status'] != 'active' or not delivery
                or motion.get('generation') != capture['generation']
                or motion.get('kind') not in {'release_opened', 'release_commanded'}
                or capture['time'] <= motion.get('feedback_time_s', float('inf'))):
            continue
        transfer, receipt = delivery
        if (transfer.get('release_motion_time_s', motion['feedback_time_s']) != motion['feedback_time_s']
                or capture['observation_id'] in {receipt.get('pre_release_measurement_observation_id'), transfer['observation_id']}):
            continue
        quote = (entity.get('segmentation_query') or {}).get('scene_quote')
        # Anonymous coverage governs collision layers only. It cannot retire an identity.
        depth = []
        if transfer.get('release_motion_time_s') == motion['feedback_time_s']:
            depth = [release_depth_evidence(camera, view, receipt, grounding.observation, quote)
                     for camera, view in capture['views'].items()]
        pending[identifier] = {'observation_id': capture['observation_id'], 'capture_time': capture['time'],
            'generation': capture['generation'], 'reason': 'current_position_unconfirmed',
            'measured_release_views': [row['camera_id'] for row in depth if row['status'] == 'measured'],
            'release_feedback_id': transfer['release_feedback_id'], 'destination_id': transfer['destination_id']}
    return pending
