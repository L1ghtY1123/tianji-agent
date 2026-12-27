"""Keep a completed transfer and its permanent identity across later observations."""
from ..robot.contracts import verified_timestamp_group
from .contracts import DeliveryObservation, ObjectRetirement


def delivery_support(receipt):
    if receipt['source'] == 'bound_container_release':
        return receipt['destination_id']
    return receipt['visual_evidence'].get('support_entity_id')


def confirmed_deliveries(entities):
    """Return verified physical deliveries whose release has not been superseded by motion."""
    from ..robot.transfer_receipts import valid_delivery_receipt

    deliveries = {}
    for identifier, entity in entities.items():
        transfers = entity.get('transfers') or []
        motion = entity.get('last_motion_receipt') or {}
        if (not transfers or motion.get('kind') not in {'release_opened', 'release_commanded'}
                or transfers[-1].get('release_motion_time_s') != motion.get('feedback_time_s')):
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


def unconfirmed_deliveries(capture, full_survey, stored, visible_ids):
    """A fresh unmatched observation records visibility without undoing delivery."""
    sync = capture.get('synchronization') or {}
    verified = sync.get('same_frame') is True and sync.get('matched') is True
    if not full_survey or not (verified or verified_timestamp_group(sync, capture.get('readiness') or {})):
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


def delivery_events(capture, review: DeliveryObservation, objects):
    """Bind sightings and observed departures to already committed release and review evidence."""
    entities = {key: row for key, row in objects.entities().items() if row['status'] == 'active'}
    matches, removed = {}, set()
    events = []
    cameras = set()
    frame = capture['observation_id']
    for identifier, sighting in review.sightings.items():
        boxes = sighting['boxes']
        if not boxes.keys() <= capture['views'].keys():
            raise ValueError('delivery_identity_requires_current_camera_box')
        matches[identifier] = boxes
        if entities[identifier].get('reference_observation_id') == frame:
            continue
        camera = '3' if '3' in boxes else next(iter(boxes))
        cameras.update(boxes)
        proposal = {'source': review.identity_source, 'observation_id': frame,
            'generation': capture['generation'], 'boxes': boxes, 'group_id': sighting['group_id']}
        changes = dict(reference_camera_id=camera, reference_observation_id=frame,
            bbox=boxes[camera], identity_source=proposal['source'], registration_basis=proposal['source'],
            visibility='visible', observation_id=frame, identity_request_hash=review.request_hash,
            current_identity_proposal=proposal)
        if sighting['position_changed']:
            changes.update(geometry_reference=None, current_region=None, confirmed_observation_id=None,
                           observed_support=None, transport_status='position_unconfirmed')
        events.append((identifier, 'delivery-identity:' + frame, 'delivery_identity_observed', changes,
                       {**proposal, 'entity_id': identifier, 'request_hash': review.request_hash}))
    if review.departures:
        delivered = confirmed_deliveries(entities)
        for departure in review.departures:
            key, camera = departure.entity_id, departure.camera_id
            if key not in delivered:
                # The same verified review can be consumed again by the next graph step.
                prior = objects.record(key).retirement
                if prior and prior.observation_id == frame and prior.request_hash == review.request_hash:
                    continue
                raise ValueError('departure_requires_confirmed_delivery')
            receipt = delivered.get(key)
            if not receipt or key in removed or key in review.visible_cameras or review.unbound:
                raise ValueError('departure_identity_conflict')
            site = delivery_support(receipt)
            placement = receipt['placement_observation']
            if (set(capture['views']) != {'1', '2', '3'} or camera not in capture['views']
                    or receipt['generation'] != capture['generation'] or placement['session_id'] != capture['session_id']
                    or placement['observation_id'] == frame or placement['frame_time'] >= capture['views'][camera]['capture_time']
                    or camera not in review.visible_cameras.get(site, ())):
                raise ValueError('departure_evidence_unconfirmed')
            proof = ObjectRetirement(entity_id=key, reason='removed', source=review.source,
                observation_id=frame, request_hash=review.request_hash, action_id=receipt['release_feedback_id'])
            evidence = {**departure.evidence, **proof.model_dump(), 'capture_time_s': capture['time'],
                        'generation': capture['generation'], 'delivery_site_id': site,
                        'delivery_receipt_id': receipt['receipt_id']}
            events.append((key, 'departure:' + frame, 'confirmed_departure',
                {'status': 'removed', 'retirement': proof.model_dump(), 'visibility': 'unseen',
                 'current_region': None, 'observed_support': None, 'geometry_reference': None,
                 'last_visibility_evidence': evidence}, evidence))
            removed.add(key)
            cameras.update(capture['views'])
    return events, cameras, matches, removed
