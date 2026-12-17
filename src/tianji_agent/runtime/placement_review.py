"""Coalesce the effects of one release and the evidence needed for the next step."""
from ..memory.contracts import ObjectOperation
from ..orchestration.visual_contracts import visual_needs
from ..robot_skills.transfer_receipts import valid_release_receipt
from ..scene.occupancy import confirm_placement
from ..task_graph.decisions import JudgmentRequest
from .diagnostics import DiagnosticError
from .grounding import _check_capture, prepare_grounding


def placement_subject(controller, context, frame):
    from ..memory.deliveries import station_polygons
    from ..orchestration.scene_grounding import boxed_object_hints

    from copy import deepcopy
    from ..perception.geometry.projection import project_samples

    receipt = context['release_receipt']
    target, destination = receipt['target_id'], receipt['destination_id']
    record = controller.task_progress.records[target]
    retreat = context['place_retreat_feedback']
    if (not valid_release_receipt(receipt, target, destination, record['release_feedback_id'])
            or any(controller.state.get(k) != receipt[k] for k in ('target_id', 'destination_id', 'generation', 'arm'))
            or receipt['binding_id'] != context['release_binding']['binding_id']
            or frame['generation'] != receipt['generation'] or set(frame['views']) != {'1', '2', '3'}
            or frame['session_id'] != receipt['opening_feedback']['session_id']
            or frame['time'] <= max(retreat['time'], receipt['release_feedback_time'])):
        raise DiagnosticError('placement_observation_not_bound', {'observation_id': frame['observation_id']})
    box = receipt['acceptance_case'] == 'container'
    support = receipt['visual_evidence']['support_entity_id']
    subject = {'target_id': target, 'destination_id': destination, 'support_id': support,
               'relation': 'in' if box else 'on', 'goal': deepcopy(record.get('placement_goal')),
               'destination_ref': record.get('destination_ref')}
    for rule in (subject['goal'] or {}).get('conditions', []):
        old = rule.get('historical_reference')
        if old:
            projected = {}
            for camera, view in frame['views'].items():
                indices, rows, cols, _ = project_samples([old['center_world_m']], view)
                if len(indices):
                    h, w = view['depth_m'].shape
                    projected[camera] = [round(1000 * int(cols[0]) / w), round(1000 * int(rows[0]) / h)]
            old['reference_xy_1000'] = projected
    if box:
        subject['bin_interior_xy_1000'] = boxed_object_hints(frame, [receipt])
    elif receipt['acceptance_case'] == 'station_a':
        table = (context.get('observation') or {}).get('table') or context.get('frozen_table') or {}
        subject['station_polygons_xy_1000'] = station_polygons(frame, receipt, table)
    return subject


PLACEMENT = JudgmentRequest(name='placement', instructions=(
    'Check the SAME target and destination in CURRENT views. Dated images identify only. '
    'For in, require the specified bin interior, excluding the rim, behind it or another bin. '
    'For on, require direct support and any requested relative constraint or region '
    '(station A uses the marked area, xy 0..1000). Ignore orientation and metric pose error. '
    'For historical_reference use the former site projected into each current view (reference_xy_1000), '
    'not the current location of the reference. same_position means placed at that site. '
    'One clear view suffices. Counts, empty source, release, projections or resemblance alone cannot prove it. '
    'Answer no only for clear contradiction, unknown for occlusion, ambiguous identity or conflicting views.'))


def record_review(controller, context, frame, answer, needs):
    receipt = context['release_receipt']
    evidence = answer['evidence']
    status = answer['judgments']['placement']['status']
    if (status not in {'yes', 'no', 'unknown'} or not evidence.get('request_hash')
            or evidence['observation_id'] != frame['observation_id']
            or sorted(evidence['camera_ids']) != ['1', '2', '3']
            or context['latest_capture']['observation_id'] != frame['observation_id']):
        raise DiagnosticError('placement_answer_invalid', {'observation_id': frame['observation_id']})
    proof = {k: receipt[k] for k in ('target_id', 'destination_id', 'generation', 'arm', 'binding_id', 'release_feedback_id')}
    proof.update({k: evidence[k] for k in ('source', 'request_hash', 'camera_ids', 'observation_id')},
                 status=status, session_id=frame['session_id'], frame_time=frame['time'], needs=needs)
    if proof['source'] == 'openai_responses_proposal':
        proof['source'] = 'openai_responses'
    progress = controller.task_progress
    record = progress.records[receipt['target_id']]
    support = record.get('observed_support') or {}
    container = receipt['acceptance_case'] == 'container'
    value = {'yes': True, 'no': False, 'unknown': None}[status]
    conditions = (record.get('placement_goal') or {}).get('conditions', ())
    # A failed conjunction cannot tell us which one of its clauses was false.
    proof['relations'] = [{'relation': 'in' if container else 'on',
                           'reference_id': receipt['destination_id'],
                           'value': None if conditions and value is False else value}]
    for rule in conditions:
        if rule['relation'] != 'on':
            proof['relations'].append({'relation': rule['relation'], 'reference_id': rule['reference_ref'],
                'at': rule['at'], 'frame': rule['frame'], 'value': True if value else None,
                'reference_observation_id': rule.get('historical_reference', {}).get('observation_id')})
    if support.get('source_id') and support['source_id'] != receipt['destination_id']:
        # Only direct supports are exclusive. A region on the same table does not imply leaving it.
        exclusive = container and support.get('relation') == 'on' and support.get('status') == 'yes'
        proof['relations'].append({'relation': support['relation'], 'reference_id': support['source_id'],
                                   'value': False if exclusive and value is True else None})
    record['placement_review'] = proof
    progress.ledger_revision += 1
    controller.emit('placement_review', '放置效果核验', proof)
    if status != 'yes':
        record['transport_status'] = 'release_unconfirmed' if status == 'unknown' else 'outside_destination'
        controller.record_object_operation(context, ObjectOperation(
            entity_id=receipt['target_id'], event_key=frame['observation_id'] + ':placement_review',
            kind='placement_review', observation_id=frame['observation_id'],
            transport_status=record['transport_status'], evidence=proof,
            visual_release={'action_id': receipt['release_feedback_id'], 'placement_observation': proof}))
        return {'success': False, 'status': 'unknown' if status == 'unknown' else 'failure',
                'reason': 'placement_unobservable' if status == 'unknown' else 'placement_contradicted',
                'placement_observation': proof}
    confirm_placement(controller, context, proof)
    extra = {k: v for k, v in answer['judgments'].items() if k != 'placement'}
    if extra:
        context['placement_conditions_result'] = {'judgments': extra, 'evidence': evidence}
    return {'success': True, 'status': 'success', 'placement_observation': proof}


async def verify_placement(controller, context):
    spec, progress = controller.task_spec, controller.task_progress
    target = controller.state['target_id']
    record = progress.records[target]
    root = record.get('root_input_id') or target
    accounted = progress.completed_input_ids() | {root}
    survey = spec.scope == 'all'
    locate = (survey or (spec.scope == 'count' and len(accounted) < spec.quantity)
              or (spec.scope == 'ids' and bool(set(spec.target_refs) - accounted)))
    returned = context.get('delivery_view')
    if returned:
        if (not controller._delivery_reference_frame(context) or not controller._observation_view_ready(context)
                or returned['epoch'] != controller.observation_epoch):
            raise DiagnosticError('next_selection_requires_observation_pose', {})
        frame = await controller.capture_observation(context, after_time=returned['feedback_time'])
        returned['next_capture_id'] = frame['observation_id']
        controller.record_observation(frame, 'placement_review')
    else:
        frame = await controller._post_release_frame(context)

    run_id = controller.run_id
    _check_capture(controller, context, frame, run_id)
    subject = placement_subject(controller, context, frame)
    extra, subjects = controller.completion_questions() if survey or not locate else ([], {})
    consumers = ['verify_placement']
    if survey:
        consumers.append('check_remaining_inputs')
    if locate:
        consumers.extend(['select_target', 'observe_scene'])
    if extra:
        consumers.append('verify_task_completion')
    needs = visual_needs(controller.registry, *consumers)
    checks = [PLACEMENT, *extra]
    review = {'subject': subject, 'needs': needs, 'condition_subjects': subjects,
              'questions': [q.model_dump(mode='json') for q in checks]}
    answer = await prepare_grounding(controller, context, frame, next_input=True, placement=review)
    _check_capture(controller, context, frame, run_id)
    outcome = record_review(controller, context, frame, answer, needs)
    if outcome['success'] and not returned:
        controller._bind_retreat_view(context, frame)
    return outcome
