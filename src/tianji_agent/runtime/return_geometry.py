"""Depth-only collision inputs for travel against the current scene's measured parent."""
from ..scene.occupancy import delivery_support_is_mapped
from ..robot_skills.transfer_receipts import valid_release_receipt
from ..perception.pipeline import _validate_capture
from .diagnostics import DiagnosticError


def local_depth_observation(controller, context, capture):
    """Keep measured model layers in the map. Supply only sensor depth for the new obstacles."""
    parent = controller.spatial_memory.scene or {}
    world = parent.get('mapping_world') or {}
    _validate_capture(capture, head_depth_only=True)
    if (not controller.spatial_memory.initialized or not parent.get('global_observation_id')
            or not parent.get('scene_token') or 'declared_geometry_ids' not in parent):
        raise DiagnosticError('local_collision_update_requires_complete_global_parent', {})
    if (parent.get('generation') != capture['generation'] or world.get('run_id') != controller.run_id
            or any(not world.get(k) or world[k] != capture.get(k)
                   for k in ('bridge_instance_id', 'session_id', 'geometry_revision'))):
        raise DiagnosticError('recovery_collision_world_changed', {'observation_id': capture['observation_id']})
    head = capture['views']['3']
    return {
        **capture, 'source': 'rgbd', 'objects': [],
        'views': {'3': {**head, 'instance_masks': {}, 'identity_masks': {}}},
        'table': context.get('frozen_table') or (context.get('observation') or {}).get('table'),
        'demo_mapping': True,
        'mapping_world': world, 'collision_parent': {
            'scene_token': parent['scene_token'], 'declared_geometry_ids': parent['declared_geometry_ids']},
    }


def unpack_return_depth(measured, capture, action, release, endpoint):
    """Use the same stationary capture to check old samples at the released item."""
    import numpy as np
    from ..robot.contracts import stationary_mapping_capture

    _validate_capture(capture)
    receipt = action['provenance']
    if (capture['session_id'] != receipt['expected_session_id']
            or capture['generation'] != action['generation']
            or capture['observation_id'] != measured['observation_id']
            or action['table_release_feedback_id'] != release['release_feedback_id']
            or any(v['capture_time'] <= receipt['post_stop_sample_mono_us'] / 1e6 for v in capture['views'].values())):
        raise DiagnosticError('unpack_verification_frame_stale', {})
    wrists = {}
    for camera in ('1', '2'):
        view = capture['views'][camera]
        mask = view.get('robot_mask')
        if mask is None or mask.shape != view['valid_depth'].shape or mask.dtype != bool:
            return measured
        valid = view['valid_depth'] & ~mask
        wrists[camera] = {**view, 'valid_depth': valid, 'depth_m': np.where(valid, view['depth_m'], 0.),
                          'instance_masks': {}, 'identity_masks': {}}
    region = release['placement_region']
    return {**measured, 'views': {**wrists, '3': measured['views']['3']},
            'stationary_capture': stationary_mapping_capture(capture),
            'unpack_work_area': {'input_id': action['target_id'], 'run_id': action['action_id'],
                'release_feedback_id': release['release_feedback_id'], 'observation_id': capture['observation_id'],
                'generation': capture['generation'], 'polygon_xy_m': region['polygon_world_xy_m'],
                'floor_z_m': region['floor_z_m'], 'height_m': endpoint['object_height_m']}}


def prepare_process_depth(controller, context):
    """Bind a verified product frame to a separate, requested terminal motion."""
    capture = context['latest_capture']
    view = context['delivery_view']
    if (not controller._delivery_view_ready(context) or view['source'] != 'post_process'
            or view.get('next_capture_id') != capture['observation_id']
            or capture['session_id'] != view['session_id'] or capture['time'] <= view['feedback_time']
            or controller._scene_capture_rejection(context, capture, head_depth_only=True)):
        raise DiagnosticError('unpack_return_depth_unconfirmed', {'process_id': view['process_id']})
    measured = local_depth_observation(controller, context, capture)
    if release := context.get('unpack_release'):
        measured = unpack_return_depth(measured, capture, **release)
    context.update(observation=measured, observation_purpose='return_motion')
    return {'observation_id': capture['observation_id'], 'process_id': view['process_id'],
            'semantic_analysis': False, 'camera_ids': ['3']}


def prepare_release_depth(controller, context, capture):
    from ..robot_skills.return_pose import release_allows_observation_motion
    from .placement import invalidate_placement

    receipt = context.get('release_receipt') or {}
    proof = context.get('_release_depth_evidence') or {}
    current = context.get('observation') or {}
    frame = capture['observation_id']
    if (proof.get('receipt_id') and proof['receipt_id'] == receipt.get('receipt_id')
            and proof['observation_id'] == current.get('observation_id') == frame
            and proof['generation'] == controller.state['generation'] == capture['generation']
            and proof['object_geometry_revision'] == controller.spatial_memory.object_geometry_revision
            and (current.get('collision_parent') or {}).get('scene_token') == proof['parent_scene_token']
            and valid_release_receipt(receipt, proof['released_target_id'], receipt.get('destination_id'),
                                       receipt.get('release_feedback_id'))):
        binding = controller.spatial_memory.motion_binding
        same_parent = binding.get('scene_token') == proof['parent_scene_token']
        if same_parent or (binding.get('observation_id') == frame and (context.get('pending_transfer') or {}).get('verified')
                           and release_allows_observation_motion(context, collision=controller.spatial_memory.collision_snapshot())):
            result = {**proof, 'reused': True}
            controller.emit('return_geometry_scope', '复用同一释放帧的头部避障证据', result)
            return result

    invalidate_placement(controller, context, zone=True)
    measured = local_depth_observation(controller, context, capture)
    parent = controller.spatial_memory.scene
    lifecycle = controller.spatial_memory.lifecycle()
    target, destination = receipt.get('target_id'), receipt.get('destination_id')
    field = 'box_release_feedback' if receipt.get('source') == 'bound_container_release' else 'surface_release_feedback'
    opening = parent.get('object_states', {}).get(target, {}).get(field) or {}
    first_map = (parent['scene_token'] == receipt.get('opening_feedback', {}).get('scene_token')
                 and parent.get('target_id') == target and target in lifecycle.get('invalidated_entity_ids', ()))
    refreshed_map = (parent['scene_token'] == capture.get('return_parent_scene_token')
                     and parent.get('exclusion_state') == 'observation')
    if (not target or not destination or not (first_map or refreshed_map)
            or not valid_release_receipt(receipt, target, destination, receipt.get('release_feedback_id'))
            or not opening.get('event_id') or opening['event_id'] != receipt['observation_id']
            or receipt.get('observation_id') not in (capture['observation_id'], capture.get('release_sample_id'))
            or receipt.get('generation') != capture['generation'] or not delivery_support_is_mapped(receipt, parent)):
        raise DiagnosticError('return_local_map_binding_unavailable', {'observation_id': capture['observation_id']})
    # Depth replaces the old pickup mesh for avoidance. Only RGB review can commit delivery.
    controller.spatial_memory.require_entities(lifecycle['required_entity_ids'],
        set(lifecycle['retired_entity_ids']) | {target}, set(lifecycle['lost_entity_ids']) - {target})
    context.update(observation=measured, latest_capture=capture, observation_purpose='return_motion')
    result = {'success': True, 'source': 'head_depth_collision_update', 'observation_id': capture['observation_id'],
              'generation': capture['generation'], 'parent_scene_token': parent['scene_token'],
              'receipt_id': receipt['receipt_id'], 'semantic_analysis': False,
              'released_target_id': target, 'camera_ids': ['3'],
              'object_geometry_revision': controller.spatial_memory.object_geometry_revision}
    context['_release_depth_evidence'] = result
    controller.emit('return_geometry_scope', '释放帧头部深度用于回位避障', result)
    return result
