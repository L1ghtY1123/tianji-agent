"""Keep a completed transfer and its permanent identity across later observations."""
import numpy as np

from ..perception.geometry.projection import DEPTH_TOLERANCE_M, project_samples
from ..robot.contracts import verified_timestamp_group


def delivery_support(receipt):
    if receipt['source'] == 'bound_container_release':
        return receipt['destination_id']
    return receipt['visual_evidence'].get('support_entity_id')


def completed_deliveries(entities):
    """Exclude terminal deliveries from pickup selection, irrespective of their collision geometry."""
    from ..robot.transfer_receipts import valid_delivery_receipt

    deliveries = {}
    for identifier, entity in entities.items():
        transfers = entity.get('transfers') or []
        if not transfers or transfers[-1].get('terminal_delivery') is not True:
            continue
        transfer = transfers[-1]
        field = 'container_entry' if transfer['source'] == 'bound_container_release' else 'surface_release'
        receipt = entity.get(field) or {}
        if (receipt.get('receipt_id') == transfer.get('receipt_id')
                and valid_delivery_receipt(receipt, identifier, transfer['destination_id'], transfer['release_feedback_id'])):
            deliveries[identifier] = receipt
    return deliveries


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
        yield camera, rows, cols


def station_polygons(capture, receipt, table):
    polygons = {}
    for camera, rows, cols in _station_footprints(capture, receipt, table):
        height, width = capture['views'][camera]['depth_m'].shape
        polygons[camera] = np.rint(np.column_stack((cols / width, rows / height)) * 1000).astype(int).tolist()
    return polygons
