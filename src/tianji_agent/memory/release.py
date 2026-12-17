"""Compute persistent object changes from a bound release and its sensor receipts."""
from copy import deepcopy


def release_memory_changes(entity, execution, attempt, result):
    """Persist measured release evidence independently of the task ledger."""
    physical = attempt.get('physical_release', {})
    target = entity['id']
    if (target != execution.get('target_id') or target != attempt.get('target_id')
            or not physical.get('feedback_id') or not execution.get('destination_id')
            or not all(physical.get(key) is True for key in
                       ('success', 'release_commanded', 'released', 'execution_completed'))):
        return {}
    feedback = physical['feedback_id']
    from ..robot_skills.transfer_receipts import valid_delivery_receipt

    field = 'container_entry' if result.get('container_entry') else 'surface_release'
    entry = result.get(field) or {}
    if valid_delivery_receipt(entry, target, execution['destination_id'], feedback):
        destination_ref = execution.get('destination_ref', execution['destination_id'])
        previous_entry = entity.get(field) or {}
        if previous_entry.get('release_feedback_id') == feedback:
            if (previous_entry.get('receipt_id') != entry['receipt_id']
                    or previous_entry.get('binding_id') != entry['binding_id']):
                raise ValueError('conflicting_container_entry_receipt')
            return {}
        surface = field == 'surface_release'
        observed_frame = (entry.get('placement_observation') or {}).get('observation_id')
        return {field: deepcopy(entry), 'current_region': destination_ref if observed_frame or not surface else None,
            'confirmed_observation_id': observed_frame, 'observed_support': None, 'visual_release': None,
            'transport_status': 'confirmed', 'transfers': ({
                'destination_id': execution['destination_id'], 'destination_ref': destination_ref,
                'transfer_index': len(entity.get('transfers', [])), 'arm': execution['arm'],
                'observation_id': entry['observation_id'], 'release_feedback_id': feedback,
                'source': entry['source'], 'receipt_id': entry['receipt_id'],
                'placement_outcome': entry['placement_outcome'],
                'verification_basis': entry['verification_basis'], 'placement_observation_id': observed_frame,
                'terminal_delivery': result.get('terminal_delivery') is True},)}
    previous = entity.get('visual_release') or {}
    same_release = previous.get('action_id') == feedback
    release = deepcopy(previous) if same_release else {
        'action_id': feedback, 'transfer_index': len(entity.get('transfers', [])),
        'destination_id': execution['destination_id'], 'confirmed_observation_id': None,
        'pre_release_measurement_observation_id': (entity.get('last_position_measurement') or {}).get('observation_id')}
    changes = {}
    visual = result.get('visual_evidence', {})
    from ..robot_skills.transfer_receipts import release_execution_evidence_id
    bound_visual = (release_execution_evidence_id(visual) and visual.get('observation_id')
        and visual.get('target_id') == target and visual.get('destination_id') == execution['destination_id']
        and visual.get('release_feedback_id') == feedback)
    if bound_visual:
        if not same_release:
            changes.update(current_region=None, confirmed_observation_id=None, observed_support=None)
        release['assessment'] = {key: deepcopy(visual[key]) for key in (
            'observation_id', 'generation', 'request_hash', 'measurement_hash', 'execution_evidence_id', 'source', 'judgments', 'diagnostic_checks',
            'support_entity_id', 'placement_outcome') if key in visual}
    if result.get('success') is True:
        # verify_release proves opening. Only a later visual review can commit an ordinary delivery.
        if not (bound_visual and visual.get('status') == 'released'
                and result.get('verification_basis') == 'opening_feedback' and result.get('placement_outcome') == 'pending'):
            raise ValueError('delivery_receipt_missing_or_invalid')
        changes['transport_status'] = 'released'
    elif not release.get('confirmed_observation_id') and bound_visual:
        changes['transport_status'] = 'release_unconfirmed'
    if bound_visual and visual.get('region_id'):
        release['region_id'] = visual['region_id']
    changes['visual_release'] = release
    return changes
