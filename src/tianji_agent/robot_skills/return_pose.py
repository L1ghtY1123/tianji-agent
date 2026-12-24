"""Collision-scene and release checks before empty-hand observation motion."""
from ..scene.occupancy import delivery_support_is_mapped
from .transfer_receipts import valid_release_receipt


def release_allows_observation_motion(context, *, collision):
    transfer = context.get('pending_transfer')
    if transfer is None:
        return True
    if transfer.get('verified') is not True:
        return False
    receipt = context.get('release_receipt') or {}
    if receipt:
        target = transfer.get('target_id')
        scene = collision.scene
        layers = scene.get('object_layers', {})
        bounds = scene.get('collision_layer_bounds', {}).get('layers', {})
        workspace = scene.get('mapping_diagnostics', {}).get('workspace_mapping', {})
        release_frame = context.get('post_place_capture') or {}
        current_release_frame = (release_frame.get('release_sample_id') == receipt['observation_id']
                                 and release_frame.get('generation') == receipt['generation'])
        evidence_frame = release_frame['observation_id'] if current_release_frame else receipt['observation_id']
        destination = transfer.get('destination_id')
        parent = ((release_frame.get('return_parent_scene_token') if current_release_frame else None)
                  or receipt.get('opening_feedback', {}).get('scene_token'))
        return bool(valid_release_receipt(receipt, target, destination, receipt.get('release_feedback_id'))
            and parent and layers.get('previous_scene_token') == parent
            and not collision.refresh_required and scene.get('coverage', {}).get('objects_complete') is True
            and scene.get('observation_id') == collision.observation.get('observation_id') == evidence_frame
            and scene.get('generation') == receipt['generation'] and scene.get('exclusion_state') == 'observation'
            and scene.get('unlisted_depth_policy') == 'head_depth_anonymous_tsdf_esdf'
            and workspace.get('integrated') is True and workspace.get('camera_ids') == ['3']
            and workspace.get('observation_id') == evidence_frame and bounds.get('workspace_environment', {}).get('enabled')
            and delivery_support_is_mapped(receipt, scene)
            and target not in layers.get('entities', {}) and target not in layers.get('required_entity_ids', ())
            and target not in scene.get('declared_geometry_ids', ())
            and 'semantic_instance::' + target not in bounds)
    return True


def observation_motion_scene_ready(context, *, collision):
    """Expose the existing motion-map checks as a planning prerequisite."""
    scene = collision.scene
    if not scene or collision.refresh_required:
        return False
    action = context.get('processing_action')
    view = context.get('delivery_view') or {}
    if action or view.get('processed_input_id'):
        process_id = action['process_id'] if action else view['process_id']
        target = action['target_id'] if action else view['processed_input_id']
        proof = context.get('_process_depth_evidence') or {}
        layers = scene.get('object_layers', {})
        workspace = scene.get('mapping_diagnostics', {}).get('workspace_mapping', {})
        bounds = scene.get('collision_layer_bounds', {}).get('layers', {})
        frame = proof.get('observation_id')
        return bool(frame and proof['process_id'] == process_id and proof['target_id'] == target
                    and layers.get('previous_scene_token') == proof['parent_scene_token']
                    and scene.get('generation') == proof['generation'] == (action or view)['generation']
                    and scene.get('observation_id') == collision.observation.get('observation_id') == frame
                    and scene.get('mapping_strategy', {}).get('requested_scope') == 'local'
                    and scene.get('exclusion_state') == 'observation'
                    and scene.get('coverage', {}).get('objects_complete') is True
                    and scene.get('unlisted_depth_policy') == 'head_depth_anonymous_tsdf_esdf'
                    and workspace.get('integrated') is True and workspace.get('camera_ids') == ['3']
                    and workspace.get('observation_id') == frame
                    and bounds.get('workspace_environment', {}).get('enabled') is True
                    and target not in scene.get('declared_geometry_ids', ()))
    transfer = context.get('pending_transfer')
    if not release_allows_observation_motion(context, collision=collision):
        return False
    if transfer is not None:
        return True
    return (scene.get('exclusion_state') == 'observation'
            and scene.get('observation_id') is not None
            and scene.get('observation_id') == context.get('observation', {}).get('observation_id'))


def prepare_empty_hand_motion_scene(context, *, collision):
    if collision.refresh_required:
        raise ValueError('observation_motion_requires_current_map')
    transfer = context.get('pending_transfer')
    if not observation_motion_scene_ready(context, collision=collision):
        raise ValueError('observation_return_evidence_insufficient')
    if transfer is not None and transfer.get('verified') is True:
        context['use_retained_scene_for_return'] = True
    else:
        context.pop('use_retained_scene_for_return', None)
