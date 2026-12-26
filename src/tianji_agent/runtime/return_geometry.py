"""Action evidence for an empty-hand scene survey. Only update_scene publishes a return map."""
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
    capture = context['latest_capture']
    view = context.get('delivery_view') or {}
    if controller.state['facts'].get('unpack_pending'):
        action, _, _ = controller._stopped_unpack(context)
        process_id, target = action['process_id'], action['target_id']
        receipt = action['provenance']
        current = (capture['session_id'] == receipt['expected_session_id']
                   and all(v['capture_time'] > receipt['post_stop_sample_mono_us'] / 1e6
                           for v in capture['views'].values()))
    else:
        process_id, target = view['process_id'], view['processed_input_id']
        current = controller._delivery_view_ready(context)
    if (not current or capture['generation'] != controller.state['generation']
            or controller._scene_capture_rejection(context, capture)):
        raise DiagnosticError('unpack_return_frame_unconfirmed', {'process_id': process_id})
    proof = await observe_motion_scene(controller, context, capture)
    proof.update(process_id=process_id, target_id=target)
    return proof


async def observe_release_return(controller, context, capture):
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
    current = context.get('observation') or {}
    proof = current.get('return_motion') or {}
    if (proof.get('receipt_id') == receipt['receipt_id'] and proof['observation_id'] == frame
            and proof['object_geometry_revision'] == controller.memory.collision.object_geometry_revision
            and controller.memory.has_measurement(current)):
        return {**proof, 'reused': True}
    proof = await observe_motion_scene(controller, context, capture)
    proof.update(target_id=target, receipt_id=receipt['receipt_id'],
                 object_geometry_revision=controller.memory.collision.object_geometry_revision)
    return proof
