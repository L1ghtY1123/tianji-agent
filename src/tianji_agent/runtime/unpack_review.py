"""Verify one stopped process, then commit its product and update task responsibility."""
import asyncio
import copy

from ..memory.contracts import ObjectRecord, ProductRegistration
from ..robot.errors import DiagnosticError
from ..workcell.unpack import valid_product_creation, vla_processing_effect
from .grounding import prepare_grounding, review_followup


def unpack_product_proposal(input_id, action, visual, *, owner_id, source: ObjectRecord, input_evidence, generation):
    """Create a lineage proposal from matching motion and visual evidence for this input."""
    raw = action.get('provenance') or {}
    receipt_keys = ('ok', 'completed', 'run_id', 'completion_method', 'duration_s', 'elapsed_s',
                    'policy_stopped', 'stop_epoch', 'accepted_frames',
                    'policy_started_mono_us', 'post_stop_sample_mono_us')
    evidence = {**visual, 'source': 'visually_verified_unpack', 'verification_source': 'openai_responses',
        'processing_skill': action.get('processing_skill'), 'process_id': action.get('process_id'),
        'input_entity_id': input_id, 'owner_id': owner_id, 'action_id': action.get('action_id'),
        'generation': generation, **input_evidence,
        'timed_receipt': {key: raw.get(key) for key in receipt_keys}}
    if (visual.get('generation') != generation or visual.get('input_entity_id') != input_id
            or visual.get('process_id') != action.get('process_id') or visual.get('owner_id') != owner_id
            or source.id != input_id or source.color != 'pink' or action.get('target_id') != input_id
            or action.get('owner_id') != owner_id or action.get('generation') != generation
            or action.get('completed') is not True or action.get('kind') != 'unpack'
            or any(action.get(k) != v for k, v in input_evidence.items())
            or action.get('source') != 'tianji_base_vla'
            or not valid_product_creation(evidence, input_id, action.get('process_id'))):
        raise ValueError('unpack_requires_bound_visual_and_timed_receipts')
    output = vla_processing_effect()['output']
    boxes = visual['boxes']
    camera = max(boxes, key=lambda c: (boxes[c][2] - boxes[c][0]) * (boxes[c][3] - boxes[c][1]))
    frame = visual['observation_id']
    return ProductRegistration(event_key='process:' + action['process_id'], attributes={
        **output, 'world_key': source.world_key, 'process_id': action['process_id'], 'input_entity_id': input_id,
        'processing_skill': 'vla_unpack', 'identity_source': 'responses_scene_assignment', 'creation_evidence': evidence,
        'reference_observation_id': frame, 'reference_camera_id': camera, 'bbox': boxes[camera],
        'current_identity_proposal': {'observation_id': frame, 'boxes': boxes, 'request_hash': visual['request_hash']},
        'observation_id': frame, 'confirmed_observation_id': frame, 'visibility': 'visible',
        'identity_request_hash': visual['request_hash'],
        'roles': ['product', 'collision'], 'processing_history': [*source.processing_history, 'vla_unpack'],
        'asset_source': 'unpack_product',
        'segmentation_query': {'kind': output['kind'], 'color': output['color'],
                               'scene_quote': output['description'], 'prompt': 'black mechanical part'}})


async def verify_unpack(controller, context):
    action, binding, before = controller._stopped_unpack(context)
    target, generation = controller.state['target_id'], controller.state['generation']
    receipt = action['provenance']
    feedback = await asyncio.to_thread(controller.simulation.joint_feedback, generation, refresh=True)
    if (not feedback.get('arms_idle') or feedback.get('active_commands') or feedback.get('readiness_errors')
            or feedback.get('session_id') != receipt['expected_session_id'] or feedback.get('generation') != generation):
        raise DiagnosticError('unpack_stop_feedback_unconfirmed', {'process_id': action['process_id']})
    after_time = max(feedback['time'], receipt['post_stop_sample_mono_us'] / 1e6,
                     context['observation_view']['feedback_time'])
    controller.emit('unpack_visual_start', '采集回到观测位后的同步三图，验收拆包效果', {
        'target_id': target, 'action_id': action['action_id'], 'after_time': after_time})
    capture = await controller.capture_observation(context, after_time=after_time)
    if (capture.get('generation') != generation or capture['observation_id'] == before.get('observation_id')
            or capture['session_id'] != before['session_id'] or capture['time'] <= after_time
            or any(not before.get(key) or capture.get(key) != before[key]
                   for key in ('bridge_instance_id', 'geometry_revision'))
            or set(capture['views']) != {'1', '2', '3'}
            or any(view.get('capture_time', 0) <= after_time for view in capture['views'].values())):
        raise DiagnosticError('unpack_verification_frame_stale', {'observation_id': capture.get('observation_id')})
    controller.record_observation(capture, 'verify_unpack')
    view = {'source': 'policy_stop', 'action_id': action['process_id'], 'generation': generation,
            'session_id': capture['session_id'], 'feedback_time': after_time,
            'epoch': controller.observation_epoch, 'next_capture_id': capture['observation_id']}
    pending = {'input_entity_id': target, 'process_id': action['process_id'], 'generation': generation,
               'before_unpack': before, 'action_view': view}
    pending.update(review_followup(controller, target, processing=action['processing_skill']))
    outstanding = pending['review_context']['outstanding_if_verified']
    if outstanding.get('destination_id'):
        pending['transfer_destination_id'] = outstanding['destination_id']
    locate = pending['next_input']
    visual = await prepare_grounding(controller, context, capture, scene_only=not locate,
                                     next_input=locate, unpack_check=pending)
    visual.update(input_entity_id=target, owner_id=controller.run_id, process_id=action['process_id'])
    controller.emit('unpack_visual_result', 'Responses 拆包视觉验收与产物定位', visual)
    if visual['verdict'] == 'FAIL':
        raise DiagnosticError('unpack_visual_not_completed', visual)
    if visual['verdict'] != 'PASS' or not visual['product_group'] or not visual['boxes']:
        raise DiagnosticError('unpack_visual_unconfirmed', {**visual, 'status': 'unknown'})

    controller.check_generation()
    registration = unpack_product_proposal(target, action, visual, owner_id=controller.run_id,
        source=controller.memory.objects.record(target),
        input_evidence=binding, generation=generation)
    product = controller.memory.register_product(capture, registration)
    controller.task_progress.register_product(product)
    # Bind the group's existing boxes to the new permanent ID for same-frame pickup geometry.
    answer = context['_responses_assignment']['answer']
    for group in answer['groups']:
        if group['group'] == visual['product_group']:
            group['history'] = product['id']
    controller.emit('product_created', '拆包已视觉确认，黑色 CAD 产物已登记', {
        **copy.deepcopy(product['creation_evidence']), 'product_entity': copy.deepcopy(product)})
    controller.reset_transfer(context)
    context['pending_unpack_product'] = {'id': product['id'], 'input_entity_id': target,
        'process_id': action['process_id'], 'generation': generation, 'associated_frame': capture['observation_id'],
        'request_hash': visual['request_hash'], 'transfer_destination_id': pending.get('transfer_destination_id')}
    if not outstanding:
        context['delivery_view'] = {**view, 'processed_input_id': target, 'process_id': action['process_id'],
            'review_observation_id': capture['observation_id'], 'request_hash': visual['request_hash']}
        if pending['questions']:
            context['placement_conditions_result'] = answer['task_conditions']
    controller.state['target_id'] = product['id']
    controller.state['facts'].update(grasp_view_ready=False, observation_map_ready=False,
                               observed=False, scene_available=False, needs_place=bool(outstanding.get('destination_id')))
    return {'success': True, 'product_id': product['id'], 'output_entity_id': product['id'],
            'input_entity_id': target, 'process_id': action['process_id'],
            'completion_method': 'responses_visual_verification', 'visual_evidence': visual}
