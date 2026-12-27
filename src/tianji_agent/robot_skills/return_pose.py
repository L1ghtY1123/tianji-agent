"""Validate the published survey and its action receipts before empty-hand motion."""
from ..robot.transfer_receipts import valid_release_receipt
from ..memory.deliveries import delivery_support


def observation_motion_scene_ready(context, *, collision):
    if not collision.ready:
        return False
    measured = context['observation']
    frame = measured['observation_id']
    request = measured['visual_identity']['evidence']['request_hash']
    proof = measured.get('return_motion') or {}
    action = context.get('processing_action')
    view = context.get('delivery_view') or {}
    if action or view.get('processed_input_id'):
        process = action or view
        target = action['target_id'] if action else view['processed_input_id']
        return bool(proof.get('process_id') == process['process_id'] and proof.get('target_id') == target
                    and proof.get('generation') == measured['generation'] == process['generation']
                    and proof.get('request_hash') == request and proof.get('observation_id') == frame
                    and (action or target not in collision.mapped_entity_ids))
    transfer = context.get('pending_transfer')
    if transfer is None:
        return True
    receipt = context.get('release_receipt') or {}
    latest = context.get('post_place_capture') or {}
    target = transfer.get('target_id')
    return bool(transfer.get('verified') is True and receipt.get('receipt_id')
                and valid_release_receipt(receipt, target, transfer.get('destination_id'), receipt.get('release_feedback_id'))
                and latest.get('release_sample_id') == receipt['observation_id']
                and latest.get('observation_id') == frame and measured['generation'] == receipt['generation']
                and proof.get('receipt_id') == receipt['receipt_id'] and proof.get('target_id') == target
                and proof.get('observation_id') == frame and proof.get('request_hash') == request
                and target in collision.mapped_entity_ids and delivery_support(receipt) in collision.mapped_entity_ids)


def prepare_empty_hand_motion_scene(context, *, collision):
    if collision.refresh_required:
        raise ValueError('observation_motion_requires_current_map')
    if not observation_motion_scene_ready(context, collision=collision):
        raise ValueError('observation_return_evidence_insufficient')
