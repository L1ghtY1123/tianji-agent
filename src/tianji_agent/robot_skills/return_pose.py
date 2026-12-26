"""Validate the published survey and its action receipts before empty-hand motion."""
from ..robot.transfer_receipts import valid_release_receipt
from ..memory.deliveries import delivery_support


def delivery_support_is_mapped(receipt, scene):
    support = delivery_support(receipt)
    if not support:
        return False
    return (scene.get('object_layers', {}).get('entities', {}).get(support, {}).get('status') in {'observed', 'retained'}
            or scene.get('collision_layer_bounds', {}).get('layers', {}).get('semantic_table::' + support, {}).get('enabled') is True)


def observation_motion_scene_ready(context, *, collision):
    scene = collision.scene
    measured = context.get('observation') or {}
    frame = measured.get('observation_id')
    evidence = measured.get('visual_identity', {}).get('evidence', {})
    workspace = scene.get('mapping_diagnostics', {}).get('workspace_mapping', {})
    if (not frame or collision.refresh_required or not scene.get('scene_token')
            or scene.get('exclusion_state') != 'observation'
            or scene.get('observation_id') != frame or collision.observation.get('observation_id') != frame
            or scene.get('generation') != measured.get('generation')
            or not evidence.get('request_hash') or scene.get('request_hash') != evidence['request_hash']
            or scene.get('coverage', {}).get('objects_complete') is not True
            or scene.get('mapping_world') != measured.get('mapping_world')
            or workspace.get('observation_id') != frame or workspace.get('camera_ids') != ['3']
            or workspace.get('integrated') is not True or workspace.get('historical_cells_retained') is not False):
        return False
    proof = measured.get('return_motion') or {}
    action = context.get('processing_action')
    view = context.get('delivery_view') or {}
    if action or view.get('processed_input_id'):
        process = action or view
        target = action['target_id'] if action else view['processed_input_id']
        return bool(proof.get('process_id') == process['process_id'] and proof.get('target_id') == target
                    and proof.get('generation') == scene['generation'] == process['generation']
                    and proof.get('request_hash') == scene['request_hash'] and proof.get('observation_id') == frame
                    and (action or target not in scene['declared_geometry_ids']))
    transfer = context.get('pending_transfer')
    if transfer is None:
        return True
    receipt = context.get('release_receipt') or {}
    latest = context.get('post_place_capture') or {}
    target = transfer.get('target_id')
    obstacle = scene.get('object_layers', {}).get('entities', {}).get(target, {})
    return bool(transfer.get('verified') is True and receipt.get('receipt_id')
                and valid_release_receipt(receipt, target, transfer.get('destination_id'), receipt.get('release_feedback_id'))
                and latest.get('release_sample_id') == receipt['observation_id']
                and latest.get('observation_id') == frame and scene['generation'] == receipt['generation']
                and proof.get('receipt_id') == receipt['receipt_id'] and proof.get('target_id') == target
                and proof.get('observation_id') == frame and proof.get('request_hash') == scene['request_hash']
                and obstacle.get('status') == 'observed' and obstacle.get('last_observation_id') == frame
                and delivery_support_is_mapped(receipt, scene))


def prepare_empty_hand_motion_scene(context, *, collision):
    if collision.refresh_required:
        raise ValueError('observation_motion_requires_current_map')
    if not observation_motion_scene_ready(context, collision=collision):
        raise ValueError('observation_return_evidence_insufficient')
