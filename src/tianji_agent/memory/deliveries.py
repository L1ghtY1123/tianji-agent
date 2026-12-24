"""Keep a completed transfer and its permanent identity across later observations."""
import numpy as np
from PIL import Image, ImageDraw

from ..perception.geometry.projection import DEPTH_TOLERANCE_M, project_samples
from ..robot.contracts import verified_timestamp_group


def last_delivery(entity):
    transfers = entity.get('transfers') or ()
    if not transfers:
        return None
    transfer = transfers[-1]
    feedback = transfer.get('release_feedback_id')
    if not feedback:
        return None
    for receipt, field in ((entity.get('container_entry') or {}, 'release_feedback_id'),
                           (entity.get('surface_release') or {}, 'release_feedback_id'),
                           (entity.get('visual_release') or {}, 'action_id')):
        if receipt.get(field) == feedback:
            return transfer, receipt
    return None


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
        pending[identifier] = {'observation_id': capture['observation_id'], 'capture_time': capture['time'],
            'generation': capture['generation'], 'reason': 'current_position_unconfirmed',
            'release_feedback_id': transfer['release_feedback_id'], 'destination_id': transfer['destination_id']}
    return pending


def can_review_delivery(capture, receipt):
    opening = receipt.get('opening_feedback') or {}
    sync = capture.get('synchronization') or {}
    review = receipt.get('placement_observation') or {}
    return (receipt.get('source') == 'bound_surface_release' and receipt.get('destination_id') == 'table-position-A'
            and receipt.get('acceptance_case') in (None, 'station_a')
            and opening.get('session_id') and opening['session_id'] == capture.get('session_id')
            and receipt.get('generation') == capture.get('generation') and capture.get('active_commands') == []
            and review.get('observation_id') != capture['observation_id']
            and capture['time'] > review.get('frame_time', float('inf'))
            and receipt.get('observation_id') not in (capture['observation_id'], capture.get('release_sample_id'))
            and capture['time'] > receipt['release_feedback_time'] and set(capture.get('views', {})) == {'1', '2', '3'}
            and (sync.get('matched') is True and sync.get('same_frame') is True
                 or verified_timestamp_group(sync, capture.get('readiness') or {})))


def _station_footprints(capture, receipt, table):
    region = receipt['placement_region']
    xy = np.asarray(region.get('polygon_world_xy_m'), dtype=float)
    normal = np.asarray(table.get('normal'), dtype=float)
    offset = table.get('plane_offset_m')
    if (xy.shape != (4, 2) or normal.shape != (3,) or not np.isfinite(xy).all()
            or not np.isfinite(normal).all() or normal[2] <= 0 or offset is None or not np.isfinite(offset)):
        return
    z = (-offset - xy @ normal[:2]) / normal[2]
    if abs(float(z.mean()) - region['floor_z_m']) > DEPTH_TOLERANCE_M:
        return
    corners = np.column_stack((xy, z))
    for camera in ('3', '2', '1'):
        view = capture.get('views', {}).get(camera)
        if view is None:
            continue
        ids, rows, cols, _ = project_samples(corners, view)
        if len(ids) != 4 or len(set(zip(rows, cols))) != 4:
            continue
        yield camera, rows, cols, corners


def station_polygons(capture, receipt, table):
    polygons = {}
    for camera, rows, cols, _ in _station_footprints(capture, receipt, table):
        height, width = capture['views'][camera]['depth_m'].shape
        polygons[camera] = np.rint(np.column_stack((cols / width, rows / height)) * 1000).astype(int).tolist()
    return polygons


def delivery_station_reviews(capture, deliveries, entities, table):
    """Tell the existing three-image assignment where each still-active delivery was released."""
    reviews = {}
    for identifier, receipt in deliveries.items():
        if not can_review_delivery(capture, receipt):
            continue
        polygons = station_polygons(capture, receipt, table)
        item = entities[identifier]
        reviews[identifier] = {'receipt_id': receipt['receipt_id'], 'kind': item['kind'], 'color': item['color'],
                               'description': item.get('description', ''), 'station_polygons_xy_1000': polygons}
    return reviews


def clear_delivery_station(capture, receipt, table):
    """Measure free space for the collision map in the head camera exposure."""
    if not can_review_delivery(capture, receipt):
        return None
    normal = np.asarray(table.get('normal'), dtype=float)
    offset = table.get('plane_offset_m')
    for camera, rows, cols, corners in _station_footprints(capture, receipt, table):
        if camera != '3':
            continue
        view = capture['views'][camera]
        depth = view['depth_m']
        footprint = Image.new('L', (depth.shape[1], depth.shape[0]))
        ImageDraw.Draw(footprint).polygon(list(zip(cols.tolist(), rows.tolist())), fill=1)
        yy, xx = np.nonzero(np.asarray(footprint))
        observed = depth[yy, xx]
        if not (view['valid_depth'][yy, xx].all() and np.isfinite(observed).all() and (observed > 0).all()):
            continue
        intr = view['intrinsics']
        rays = np.column_stack(((xx - intr['cx']) / intr['fx'], (yy - intr['cy']) / intr['fy'], np.ones(len(yy))))
        transform = np.asarray(view['T_world_camera'])
        # Signed support-plane distance for each measured pixel inside the projected station.
        residual = transform[:3, 3] @ normal + offset + observed * (rays @ (transform[:3, :3].T @ normal))
        maximum = float(np.max(np.abs(residual)) / np.linalg.norm(normal))
        if maximum <= DEPTH_TOLERANCE_M:
            return {'observation_id': capture['observation_id'], 'generation': capture['generation'],
                    'capture_time': capture['time'], 'session_id': capture['session_id'], 'camera_id': camera,
                    'receipt_id': receipt['receipt_id'], 'release_feedback_id': receipt['release_feedback_id'],
                    'destination_id': receipt['destination_id'], 'layout_revision': receipt['layout_revision'],
                    'reason': 'delivery_region_observed_clear', 'pixel_count': len(yy), 'corners_world_m': corners.tolist(),
                    'max_plane_error_m': maximum, 'depth_tolerance_m': DEPTH_TOLERANCE_M}
    return None


def observed_clear_stations(entities, observation):
    """Bind free-space evidence to the same exposure used for the next map publication."""
    stations = {}
    for identifier, entity in entities.items():
        retirement = entity.get('retirement') or {}
        visual = entity.get('last_visibility_evidence') or {}
        proof = visual.get('map_clearance') or visual  # Earlier head-depth records stored clearance inline.
        if (entity.get('status') == 'removed' and retirement.get('source') == 'openai_responses'
                and retirement.get('observation_id') == observation['observation_id'] == proof.get('observation_id')
                and retirement.get('request_hash') == visual.get('request_hash') and proof.get('camera_id') == '3'
                and proof.get('corners_world_m')
                and proof.get('generation') == observation['generation'] and proof.get('destination_id') == 'table-position-A'):
            stations[identifier] = {key: proof[key] for key in (
                'observation_id', 'generation', 'receipt_id', 'camera_id', 'corners_world_m')}
            stations[identifier]['request_hash'] = visual['request_hash']
    return stations
