"""Action evidence for an empty-hand scene survey. Only update_scene publishes a return map."""
import hashlib

import numpy as np

from ..perception.pipeline import _validate_capture
from ..robot.contracts import stationary_mapping_capture
from ..robot.transfer_receipts import valid_release_receipt
from ..robot.errors import DiagnosticError


async def observe_motion_scene(controller, context, capture):
    """Measure this triplet through the regular registrar. Do not promote a motion survey to pickup."""
    measured = await controller.observe(context, capture=capture, purpose='return_motion')
    evidence = measured['visual_identity']['evidence']
    proof = {'source': 'responses_scene_measurement', 'observation_id': capture['observation_id'],
             'generation': capture['generation'],
             'request_hash': evidence['request_hash'], 'camera_ids': sorted(capture['views'])}
    measured['return_motion'] = proof
    context['observation_purpose'] = 'return_motion'
    controller.emit('return_geometry_scope', '当前三图更新物体与空手运动避障', proof)
    return proof


async def observe_process_return(controller, context):
    # An already reviewed product may supply the current triplet for an authorized recovery.
    capture = context['latest_capture']
    view = context['delivery_view']
    if (not controller._delivery_view_ready(context) or capture['generation'] != controller.state['generation']
            or controller._scene_capture_rejection(context, capture)):
        raise DiagnosticError('unpack_return_frame_unconfirmed', {'process_id': view['process_id']})
    proof = await observe_motion_scene(controller, context, capture)
    proof.update(process_id=view['process_id'], target_id=view['processed_input_id'])
    return proof


def _check_release(controller, context, capture):
    receipt = context.get('release_receipt') or {}
    frame = capture['observation_id']
    target, destination = receipt.get('target_id'), receipt.get('destination_id')
    transfer = context.get('pending_transfer') or {}
    retreat = context.get('place_retreat_feedback') or {}
    field = 'box_release_feedback' if receipt.get('source') == 'bound_container_release' else 'surface_release_feedback'
    opening = controller.memory.objects.entities().get(target, {}).get(field) or {}
    if (not target or not destination or transfer.get('verified') is not True
            or transfer.get('target_id') != target or transfer.get('destination_id') != destination
            or not valid_release_receipt(receipt, target, destination, receipt.get('release_feedback_id'))
            or not opening.get('event_id') or opening['event_id'] != receipt['observation_id']
            or any(opening.get(k) != receipt['opening_feedback'].get(k) for k in
                   ('target_id', 'destination_id', 'arm', 'session_id', 'generation', 'scene_token', 'release_feedback_time'))
            or receipt['observation_id'] != capture.get('release_sample_id')
            or not (opening['session_id'] == retreat.get('session_id') == capture['session_id'])
            or not (receipt['generation'] == retreat.get('generation') == capture['generation'] == controller.state['generation'])
            or any(view['capture_time'] <= retreat['time'] for view in capture['views'].values())):
        raise DiagnosticError('return_survey_binding_unavailable', {'observation_id': frame})
    return receipt


async def observe_release_return(controller, context, capture):
    receipt = _check_release(controller, context, capture)
    frame, target = capture['observation_id'], receipt['target_id']
    current = context.get('observation') or {}
    proof = current.get('return_motion') or {}
    if (proof.get('receipt_id') == receipt['receipt_id'] and proof['observation_id'] == frame
            and controller.memory.has_measurement(current)):
        return {**proof, 'reused': True}
    proof = await observe_motion_scene(controller, context, capture)
    proof.update(target_id=target, receipt_id=receipt['receipt_id'],
                 object_geometry_revision=controller.memory.geometry.revision)
    return proof


async def capture_return_rgbd(controller, context):
    """Freeze a post-action triplet for collision planning. Never register it as object evidence."""
    previous = context['latest_capture']
    processing = controller.state['facts'].get('unpack_pending')
    if processing:
        action, _, _ = controller._stopped_unpack(context)
        receipt = action['provenance']
        after = receipt['post_stop_sample_mono_us'] / 1e6
        session = receipt['expected_session_id']
        binding = {'process_id': action['process_id'], 'target_id': action['target_id']}
    else:
        retreat = context['place_retreat_feedback']
        after, session = retreat['time'], retreat['session_id']
    capture = await controller.capture_observation(context, after_time=after)
    _validate_capture(capture)
    frame = capture['observation_id']
    views = capture['views']
    world = {k: capture[k] for k in ('session_id', 'bridge_instance_id', 'geometry_revision')}
    if (frame == previous['observation_id'] or session != world['session_id']
            or any(not v or previous.get(k) != v for k, v in world.items())
            or capture['generation'] != controller.state['generation']
            or any(v['capture_time'] <= after for v in views.values())
            or controller._scene_capture_rejection(context, capture)):
        raise DiagnosticError('return_survey_binding_unavailable', {'observation_id': frame})
    if not processing:
        capture['release_sample_id'] = context['release_receipt']['observation_id']
        receipt = _check_release(controller, context, capture)
        binding = {'receipt_id': receipt['receipt_id'], 'target_id': receipt['target_id']}
    stationary = stationary_mapping_capture(capture)
    if stationary and any(min(v['rgb_capture_us'], v['depth_capture_us']) / 1e6 <= after
                          for v in stationary['cameras'].values()):
        raise DiagnosticError('return_survey_binding_unavailable', {'observation_id': frame})
    head = views['3']
    if not np.any(head['valid_depth'] & np.isfinite(head['depth_m']) & (head['depth_m'] > 0)):
        raise DiagnosticError('return_geometry_unconfirmed', {'observation_id': frame})
    controller.record_observation(capture, 'return_motion')
    digest = hashlib.sha256(frame.encode())
    digest.update(head['calibration_id'].encode())
    digest.update(np.ascontiguousarray(head['depth_m']))
    proof = {**binding, 'source': 'synchronized_rgbd', 'observation_id': frame,
             'generation': capture['generation'], 'camera_ids': sorted(views), 'depth_camera_id': '3',
             'capture_hash': digest.hexdigest(), 'after_time': after}
    context['return_rgbd'] = {
        **{k: capture[k] for k in ('observation_id', 'generation', 'time', 'source', 'arms', 'views')},
        'mapping_world': {**world, 'run_id': controller.run_id}, 'stationary_capture': stationary,
        'objects': [], 'demo_mapping': True, 'capture_only': True, 'mapping_request_hash': proof['capture_hash'],
        'return_motion': proof, 'checkpoint': 'return_motion'}
    controller.emit('return_geometry_scope', '回位采集同步三图，仅用头部深度建图', proof)
    return proof
