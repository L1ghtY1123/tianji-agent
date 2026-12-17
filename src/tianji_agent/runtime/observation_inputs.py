"""Versioned inputs used to reuse identical scene analysis."""
from ..memory.references import visual_identity_state


def observation_inputs(context):
    """Inputs to observation/identity interpretation, independent of planning state."""
    capture = context.get('latest_capture', {})
    reference = context.get('identity_reference', {})
    entity_fields = ('id', 'kind', 'color', 'description', 'appearance_keywords', 'initial_parent_id',
        'roles', 'segmentation_query', 'reference_camera_id', 'reference_observation_id', 'bbox',
        'identity_request_hash', 'current_identity_proposal', 'last_position_measurement',
        'asset_id', 'asset_source', 'geometry_policy', 'geometry_policy_instruction',
        'last_motion_receipt', 'current_region', 'visual_release', 'container_entry')
    entities = reference.get('object_memory_snapshot', {}).get('entities', reference.get('entities', {}))
    return {
        'capture_version': {key: capture.get(key) for key in ('generation', 'manifest_revision', 'command_revision')},
        'action_epoch': context.get('capture_epochs', {}).get(capture.get('observation_id')),
        'cameras': {camera: {key: view.get(key) for key in
            ('camera_id', 'calibration_id', 'intrinsics', 'T_world_camera', 'registered_to')}
            for camera, view in capture.get('views', {}).items()},
        'reference_id': reference.get('observation_id'),
        'entities': {identifier: {key: entity[key] for key in entity_fields if key in entity}
                     for identifier, entity in entities.items()},
        'lifecycle': visual_identity_state(reference),
        'unresolved_appearance_proposals': [{key: row['proposal'].get(key) for key in (
            'kind', 'color', 'segmentation_prompt', 'segmentation_aliases')}
            for row in reference.get('unresolved_proposals', []) if row.get('status') == 'unknown'],
        'settings': {key: context.get('planning_settings', {}).get(key) for key in ('observation', 'pointcloud_filter')},
    }


def analysis_key(context, frame, checkpoint, scene_only, object_memory, spatial_memory):
    from ..task_graph.evidence_versions import digest
    from .memory import object_motion_history

    recovery = context.get('recovery_observation') or {}
    product = context.get('pending_unpack_product') or {}

    return digest({'capture_id': frame, 'checkpoint': checkpoint, 'scene_only': scene_only,
        'inputs': observation_inputs(context), 'motion_history': object_motion_history(object_memory),
        'object_geometry_revision': spatial_memory.object_geometry_revision,
        'recovery': {key: recovery.get(key) for key in ('target_id', 'census', 'reason', 'after_time')},
        'product': {key: product.get(key) for key in ('id', 'input_entity_id', 'process_id')},
        'product_reference': (product.get('before_unpack') or {}).get('observation_id')})
