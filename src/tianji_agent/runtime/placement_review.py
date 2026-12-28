"""Coalesce the effects of one release and the evidence needed for the next step."""
import asyncio

from ..memory.contracts import ObjectOperation
from ..robot_skills.transfer_receipts import task1_endpoint
from ..robot.transfer_receipts import confirmed_region, valid_release_receipt
from .release import confirm_placement
from ..task_graph.decisions import JudgmentRequest
from ..robot.errors import DiagnosticError
from .grounding import _check_capture, prepare_grounding, review_followup


def placement_subject(controller, context, frame):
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
    if task1_endpoint(receipt):
        # A binds the motion receipt. The physical table is the only visual destination.
        return {'operation': 'task1', 'target_id': target, 'destination_id': support,
                'support_id': support, 'relation': 'on'}
    subject = {'operation': 'pick_place',
               'target_id': target, 'destination_id': destination, 'support_id': support,
               'relation': 'in' if box else 'on', 'goal': deepcopy(record.get('placement_goal')),
               'destination_ref': record.get('destination_ref')}
    if record.get('input_entity_id'):
        subject['input_entity_id'] = record['input_entity_id']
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
    return subject


def _placement_question(subject):
    if subject['operation'] == 'task1':
        goal = ('Is the SAME just-released pink package resting directly on the white worktable (support_id)? '
                'Anywhere on that tabletop qualifies. Ignore the planned release point. '
                'A package in a bin, on another object or a different pink package does not qualify. ')
    elif subject['relation'] == 'in':
        goal = ('Is the released target inside the specified bin? Exclude the rim, behind it and other bins. '
                'An allowed drop does not prove the final location. ')
    else:
        goal = 'Check direct support on the specified surface and every requested placement relation or region. '
        if (subject['goal'] or {}).get('conditions'):
            goal += ('For historical_reference use the former site projected in reference_xy_1000. '
                     'same_position refers to that site, not the current location of the reference. ')
    if 'input_entity_id' in subject:
        goal += ('Match the specific product target_id derived from input_entity_id. Do not substitute the '
                 'original input, a similar item already present or an increase in the count. ')
    return JudgmentRequest(name='placement', instructions=(
        'Judge only the target_id and destination_id in placement_review.subject on CURRENT views. ' + goal +
        'Dated images identify only. Ignore orientation and metric pose error. One clear view suffices. '
        'An empty source, release, projections or resemblance alone cannot prove placement. '
        'Use FAIL only for clear contradiction, REOBSERVE for occlusion, ambiguous identity or conflicting views.'))


UNPACK_INPUT = JudgmentRequest(name='input_on_table', instructions=(
    'For the upcoming unpack, independently check that the SAME pink package rests directly on the work table. '
    'Use all current RGB views together. One clear wrist view can suffice. No fixed XY or orientation. '
    'Answer PASS only if both this identity and its support are clear. Answer FAIL if this input is clearly '
    'elsewhere or the table is visibly empty. Use REOBSERVE for occlusion, ambiguous identity, conflicting '
    'views or insufficient coverage. A different pink package, a release receipt or an intended location '
    'cannot establish presence.'))


def record_review(controller, context, frame, answer, needs):
    receipt = context['release_receipt']
    evidence = answer['evidence']
    verdicts = {answer['judgments']['placement']['status']}
    if 'unpack_input' in needs:
        verdicts.add(answer['judgments']['input_on_table']['status'])
    if (not verdicts <= {'PASS', 'FAIL', 'REOBSERVE'} or not evidence.get('request_hash')
            or evidence['observation_id'] != frame['observation_id']
            or sorted(evidence['camera_ids']) != ['1', '2', '3']
            or context['latest_capture']['observation_id'] != frame['observation_id']):
        raise DiagnosticError('placement_answer_invalid', {'observation_id': frame['observation_id']})
    if 'FAIL' in verdicts:
        verdict = 'FAIL'
    elif 'REOBSERVE' in verdicts or not answer['boxes']:
        verdict = 'REOBSERVE'
    else:
        verdict = 'PASS'
    status = {'PASS': 'yes', 'FAIL': 'no', 'REOBSERVE': 'unknown'}[verdict]
    proof = {k: receipt[k] for k in ('target_id', 'destination_id', 'generation', 'arm', 'binding_id', 'release_feedback_id')}
    proof.update({k: evidence[k] for k in ('source', 'request_hash', 'camera_ids', 'observation_id')},
                 status=status, verdict=verdict,
                 session_id=frame['session_id'], frame_time=frame['time'], needs=needs,
                 boxes=answer['boxes'], retreat_feedback_time=context['place_retreat_feedback']['time'])
    task1 = task1_endpoint(receipt)
    if task1 or 'unpack_input' in needs:
        proof['observed_input'] = {'source': 'verify_placement', **{key: proof[key] for key in (
            'target_id', 'release_feedback_id', 'generation', 'observation_id', 'request_hash', 'status')}}
    if proof['source'] == 'openai_responses_proposal':
        proof['source'] = 'openai_responses'
    progress = controller.task_progress
    record = progress.records[receipt['target_id']]
    support = record.get('observed_support') or {}
    container = receipt['acceptance_case'] == 'container'
    value = {'yes': True, 'no': False, 'unknown': None}[status]
    site = confirmed_region(receipt, receipt['destination_id'])
    conditions = () if task1 else (record.get('placement_goal') or {}).get('conditions', ())
    # A failed conjunction cannot tell us which one of its clauses was false.
    proof['relations'] = [{'relation': 'in' if container else 'on',
                           'reference_id': site,
                           'value': None if conditions and value is False else value}]
    for rule in conditions:
        if rule['relation'] != 'on':
            proof['relations'].append({'relation': rule['relation'], 'reference_id': rule['reference_ref'],
                'at': rule['at'], 'frame': rule['frame'], 'value': True if value else None,
                'reference_observation_id': rule.get('historical_reference', {}).get('observation_id')})
    if support.get('source_id') and support['source_id'] != site:
        # Only direct supports are exclusive. A region on the same table does not imply leaving it.
        exclusive = container and support.get('relation') == 'on' and support.get('status') == 'yes'
        proof['relations'].append({'relation': support['relation'], 'reference_id': support['source_id'],
                                   'value': False if exclusive and value is True else None})
    record['placement_review'] = proof
    progress.ledger_revision += 1
    controller.emit('placement_review', '放置效果核验', proof)
    if status != 'yes':
        record['transport_status'] = 'release_unconfirmed' if status == 'unknown' else 'outside_destination'
        controller.memory.record_operation(ObjectOperation(
            entity_id=receipt['target_id'], event_key=frame['observation_id'] + ':placement_review',
            kind='placement_review', observation_id=frame['observation_id'],
            transport_status=record['transport_status'], evidence=proof,
            visual_release={'action_id': receipt['release_feedback_id'], 'placement_observation': proof}))
        return {'success': False, 'status': 'unknown' if status == 'unknown' else 'failure',
                'reason': 'placement_unobservable' if status == 'unknown' else 'placement_contradicted',
                'placement_observation': proof}
    confirm_placement(controller, context, proof)
    context['delivery_view']['request_hash'] = proof['request_hash']
    extra = {k: v for k, v in answer['judgments'].items() if k not in {'placement', 'input_on_table'}}
    if extra:
        context['placement_conditions_result'] = {'judgments': extra, 'evidence': evidence,
                                                  'condition_subjects': answer['condition_subjects']}
    return {'success': True, 'status': 'success', 'placement_observation': proof}


async def verify_placement(controller, context):
    sample = context['release_feedback_sample']
    retreat = context['place_retreat_feedback']
    receipt = context['release_receipt']
    if (retreat['generation'] != sample['generation'] or retreat.get('session_id') != sample['session_id']
            or retreat['time'] < sample['time'] or receipt['observation_id'] != sample['observation_id']):
        raise DiagnosticError('post_release_retreat_feedback_changed', {})
    feedback = await asyncio.to_thread(controller.simulation.joint_feedback, receipt['generation'], refresh=True)
    if (not feedback.get('arms_idle') or feedback.get('active_commands') or feedback.get('readiness_errors')
            or feedback.get('session_id') != retreat['session_id'] or feedback.get('generation') != receipt['generation']):
        raise DiagnosticError('placement_observation_not_bound', {'target_id': receipt['target_id']})
    after_time = max(retreat['time'], feedback['time'])
    frame = await controller.capture_observation(context, after_time=after_time)
    if any(view['capture_time'] <= after_time for view in frame['views'].values()):
        raise DiagnosticError('placement_observation_not_bound', {'observation_id': frame['observation_id']})
    controller.record_observation(frame, 'placement_review')
    run_id = controller.run_id
    _check_capture(controller, context, frame, run_id)
    subject = placement_subject(controller, context, frame)
    target = receipt['target_id']
    review = review_followup(controller, target, destination=controller.task_progress.records[target].get('destination_ref'))
    frame['release_sample_id'] = sample['observation_id']
    context['post_place_capture'] = frame
    context['delivery_view'] = review['action_view'] = {
        'source': 'retreat', 'action_id': receipt['release_feedback_id'], 'release_id': sample['observation_id'],
        'session_id': sample['session_id'], 'generation': sample['generation'], 'feedback_time': after_time,
        'epoch': controller.observation_epoch, 'next_capture_id': frame['observation_id']}
    goal = review['review_context']
    review['subject'] = subject
    checks = [_placement_question(subject)]
    if (subject['operation'] != 'task1' and 'vla_unpack' in goal['outstanding_if_verified'].get('processing', ())
            and goal['input_goal'].get('work_area_ref') == receipt['destination_id']):
        checks.append(UNPACK_INPUT)
    review['questions'][:0] = [q.model_dump(mode='json') for q in checks]
    locate = review['next_input']
    answer = await prepare_grounding(controller, context, frame, scene_only=not locate, next_input=locate,
                                     placement=review)
    _check_capture(controller, context, frame, run_id)
    return record_review(controller, context, frame, answer, answer['needs'])
