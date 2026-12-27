"""Measure a reviewed frame for approach or an authorized recovery triplet."""

from ..robot.errors import DiagnosticError
from .release import require_release_frame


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


async def measure_reviewed_product(controller, context):
    # An already reviewed product may supply the current triplet for an authorized recovery.
    capture = context['latest_capture']
    view = context['delivery_view']
    if (not controller._delivery_view_ready(context) or capture['generation'] != controller.state['generation']
            or controller._scene_capture_rejection(context, capture)):
        raise DiagnosticError('unpack_return_frame_unconfirmed', {'process_id': view['process_id']})
    proof = await observe_motion_scene(controller, context, capture)
    proof.update(process_id=view['process_id'], target_id=view['processed_input_id'])
    return proof


async def measure_reviewed_placement(controller, context, capture):
    receipt = require_release_frame(controller, context, capture)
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
