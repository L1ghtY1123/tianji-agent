"""Locate fresh SAM3 prompts near a measured release in calibrated RGBD."""
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import find_objects, label

from .association_depth import MINIMUM_DEPTH_POINTS, head_wrist_pair
from .association_geometry import DEPTH_TOLERANCE_M
from .cameras import deproject_view
from .delivery_tracking import last_delivery
from .demo_transfer_verification import valid_container_entry


def release_search_volume(capture, identifier, entity, dated):
    delivery = last_delivery(entity)
    motion = entity.get('last_motion_receipt') or {}
    if not delivery or motion.get('kind') not in {'release_opened', 'release_commanded'}:
        return None
    transfer, receipt = delivery
    carried = motion.get('evidence', {}).get('carried_geometry_at_open') or {}
    feedback_time = motion.get('feedback_time_s')
    destination = transfer.get('destination_id')
    if (motion.get('entity_id') != identifier or motion.get('generation') != capture['generation']
            or dated.get('generation') != capture['generation'] or feedback_time is None
            or not dated.get('time', float('inf')) < feedback_time < capture['time']
            or motion.get('arm') != transfer.get('arm') or not destination
            or carried.get('destination_id') != destination or receipt.get('destination_id') != destination
            or carried.get('source_observation_id') != dated['observation_id']
            or receipt.get('pre_release_measurement_observation_id') != dated['observation_id']):
        return None
    opening = np.asarray(carried.get('object_reference_world_m'), dtype=float)
    if opening.shape != (3,) or not np.isfinite(opening).all():
        return None
    motion_stamp = transfer.get('release_motion_time_s')
    if motion_stamp is None:
        # Earlier bound container receipts kept the measured opening in the endpoint itself.
        endpoint = receipt.get('release_endpoint') or {}
        measured = np.asarray(endpoint.get('actual_reference_world_m'), dtype=float)
        closed_at = receipt.get('release_feedback_time')
        if (not receipt.get('container_geometry') or endpoint.get('at_release_goal') is not True
                or closed_at is None or not feedback_time <= closed_at < capture['time']
                or measured.shape != (3,) or not np.allclose(measured, opening, rtol=0, atol=1e-6)):
            return None
    elif motion_stamp != feedback_time:
        return None
    if receipt.get('container_geometry'):
        if not valid_container_entry(receipt, identifier, destination, transfer['release_feedback_id']):
            return None
        lower = np.asarray(receipt['container_geometry'].get('minimum_world_m'), dtype=float)
        if lower.shape != (3,):
            return None
        floor = lower[2]
    else:
        assessment = receipt.get('assessment') or {}
        if (assessment.get('source') != 'bound_release_execution' or not assessment.get('execution_evidence_id')
                or assessment.get('generation') != capture['generation']
                or assessment.get('observation_id') != transfer['observation_id']
                or assessment.get('judgments', {}).get('target_released') != 'yes'):
            return None
        floor = (receipt.get('placement_region') or {}).get('floor_z_m')
    if floor is None or not np.isfinite(floor):
        return None
    clouds = [deproject_view(old, old['mask']) for old in dated.get('views', {}).values()
              if all(k in old for k in ('mask', 'depth_m', 'valid_depth', 'intrinsics', 'T_world_camera'))]
    if not clouds or sum(map(len, clouds)) < MINIMUM_DEPTH_POINTS:
        return None
    extent = np.ptp(np.quantile(np.vstack(clouds), [.02, .98], axis=0), axis=0)
    span = float(np.linalg.norm(extent))
    if not np.isfinite(span) or span <= 0:
        return None
    return opening, float(floor), span


def foreground_at_old_view(points, old):
    """Which current surface samples occupy previously measured free space?"""
    transform = np.asarray(old['T_world_camera'])
    local = (points - transform[:3, 3]) @ transform[:3, :3]
    front = np.flatnonzero(local[:, 2] > 0)
    result = np.zeros(len(points), dtype=bool)
    k = old['intrinsics']
    uv = np.rint(local[front, :2] / local[front, 2:3] * [k['fx'], k['fy']] + [k['cx'], k['cy']]).astype(int)
    height, width = old['depth_m'].shape
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    x, y = uv[inside].T
    indices = front[inside]
    depth = old['depth_m'][y, x]
    result[indices] = old['valid_depth'][y, x] & np.isfinite(depth) & (depth > local[indices, 2] + DEPTH_TOLERANCE_M)
    return result


def release_region_boxes(capture, identifier, entity, dated, quote):
    volume = release_search_volume(capture, identifier, entity, dated)
    if volume is None:
        return []
    opening, floor, span = volume
    hints = []
    for camera, view in capture['views'].items():
        depth = view['depth_m']
        valid = view['valid_depth'] & np.isfinite(depth) & (depth > 0)
        valid &= ~np.asarray(view.get('robot_mask', False), dtype=bool)
        points = deproject_view(view, valid)
        y, x = np.nonzero(valid)
        nearby = ((np.linalg.norm(points[:, :2] - opening[:2], axis=1) <= span + DEPTH_TOLERANCE_M)
                  & (points[:, 2] >= floor - DEPTH_TOLERANCE_M) & (points[:, 2] <= opening[2] + span))
        if np.count_nonzero(nearby) < MINIMUM_DEPTH_POINTS:
            continue
        points, y, x = points[nearby], y[nearby], x[nearby]
        foreground = np.zeros(len(points), dtype=bool)
        for old_camera, old in dated.get('views', {}).items():
            if ((old_camera == camera or head_wrist_pair(camera, old_camera))
                    and all(k in old for k in ('depth_m', 'valid_depth', 'T_world_camera', 'intrinsics'))):
                foreground |= foreground_at_old_view(points, old)
        pixels = np.zeros_like(valid)
        pixels[y[foreground], x[foreground]] = True
        components, count = label(pixels)
        if not count:
            continue
        sizes = np.bincount(components[pixels], minlength=count + 1)
        height, width = depth.shape
        for component, window in enumerate(find_objects(components), 1):
            if window is None or sizes[component] < MINIMUM_DEPTH_POINTS:
                continue
            measured = points[components[y, x] == component]
            size = np.linalg.norm(np.ptp(np.quantile(measured, [.02, .98], axis=0), axis=0))
            if min(size, span) < .5 * max(size, span):
                continue
            rows, cols = window
            hints.append(SimpleNamespace(scene_quote=quote, camera_id=camera, asset_id=None,
                bbox=[cols.start / width, rows.start / height, cols.stop / width, rows.stop / height],
                proposal_id=f'release-{identifier}-{camera}-{component}', origin='measured_release_depth_change'))
    return hints
