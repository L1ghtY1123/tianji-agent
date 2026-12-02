"""Keep a completed transfer and its permanent identity across later observations."""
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
