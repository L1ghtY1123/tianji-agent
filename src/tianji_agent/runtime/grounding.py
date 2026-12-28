"""Execute frozen-frame grounding and publish accepted bindings at the runtime boundary."""
import json
import time
from copy import deepcopy

from ..memory.deliveries import confirmed_deliveries, delivery_support
from ..perception.instances.bindings import association_digest
from ..perception.instances.registration import delivery_observation, identity_provenance, registration_frame
from ..perception.instances.head_relations import current_spatial_order
from ..perception.instances.identity import group_bound_surfaces
from ..robot.contracts import RobotFeedbackUnavailable
from ..robot_skills.observation import capture_reuse_rejection, stationary_capture_reference
from ..orchestration.role_constraints import check_initial_selection
from ..orchestration.scene_grounding import resolved_roles, task_role_groups
from .compiled_task import bind_compiled_task
from ..robot.errors import DiagnosticError


def initial_hold_evidence(task, answer, registered_groups, bindings):
    """A read-only branch needs an explicit user clause and distinct measured IDs matching the count on the initial exposure."""
    check = answer.get('initial_hold')
    if not check:
        raise DiagnosticError('initial_no_motion_condition_unconfirmed', {'observation_id': answer['observation_id']})
    clause = check['clause'].strip()
    groups = check['groups']
    ids = [registered_groups.get(group) for group in groups]
    expected = [bindings.get(ref) for ref in task.target_refs]
    if (not clause or clause not in task.instruction or not check['source_covered'] or answer['hold']
            or not answer.get('request_hash') or not ids or not all(isinstance(i, str) for i in ids + expected)
            or len(set(ids)) != len(ids) or len(expected) != len(ids) or len(ids) != check['count'] or set(ids) != set(expected)):
        raise DiagnosticError('initial_no_motion_condition_unconfirmed', {
            'observation_id': answer['observation_id'], 'condition': check})
    return {'clause': clause, 'counted_ids': ids, 'count': check['count'], 'source_covered': True,
            'generation': answer['generation'], 'observation_id': answer['observation_id'],
            'request_hash': answer['request_hash']}


def collection_census(task, assignment, target_refs, *, completed, previous_refs):
    """Admit a localized next item or a covered empty source, retaining outstanding IDs."""
    selected = {name for ref in target_refs for name in assignment['selector_groups'].get(ref, ())}
    count = assignment['source_match_count']
    missing_ids = set()
    if task.scope == 'all':
        known = set()
        for ref in target_refs:
            bound = previous_refs.get(ref, ())
            known.update([bound] if isinstance(bound, str) else bound)
        matched = {row['history'] for row in assignment['groups'] if row['group'] in selected}
        missing_ids = known - completed - matched
        required = count
        state = assignment['source_state']
        if state == 'HAS_MATCH' and task.selection_order == 'visual':
            # An unordered transfer needs one localized item. Only a later
            # covered empty survey can finish the collection.
            covered = bool(selected) and (count is None or len(selected) <= count)
        else:
            covered = (count is not None and len(selected) == count
                       and state == ('HAS_MATCH' if count else 'EMPTY_CONFIRMED'))
    else:
        required = max(0, task.quantity - len(completed))
        covered = len(selected) >= required and (count is None or count >= len(selected))
    evidence = {'observation_id': assignment['observation_id'], 'request_hash': assignment['request_hash'],
                'generation': assignment['generation'],
                'scope': task.scope, 'required_count': required, 'source_match_count': count,
                'selected_groups': sorted(selected), 'source_state': assignment['source_state'],
                'purpose': assignment['purpose'],
                'missing_previous_ids': sorted(missing_ids)}
    if not covered or missing_ids:
        raise DiagnosticError('collection_inventory_incomplete', {**evidence, 'status': 'unknown'})
    return evidence


def fixed_targets_delivered(spec, progress):
    """Keep the selected task roles once every member of a finite selection is delivered."""
    if spec is None or spec.scope not in {'ids', 'count'}:
        return False
    delivered = progress.completed_input_ids()
    if not delivered or delivered != set(progress.input_ids):
        return False
    if spec.quantity is not None and len(delivered) != spec.quantity:
        return False
    return delivered == set(spec.target_refs) if spec.scope == 'ids' else spec.quantity is not None


def retained_transfer_roles(plan, refs, progress):
    """Once-bound IDs survive individual deliveries. Selection and current support are checked at use."""
    if not refs or progress is None or progress.task_spec is None:
        return False
    spec = progress.task_spec
    if progress.phase_history or fixed_targets_delivered(spec, progress):
        return True
    selectors = plan.grounding_selectors()
    return (spec.scope == 'ids' and bool(progress.completed_input_ids()) and bool(selectors)
            and all(selector.selection.binding_mode == 'once' and isinstance(refs.get(selector.ref), str)
                    for selector in selectors))


def _geometry_binding(capture, result, registration, entities, sam3_queries):
    assignment = result.evidence['assignments']
    evidence = {'source': 'rgbd_instance_association', 'component': 'responses', 'purpose': assignment.get('purpose', 'scene_identity_and_roles'),
        'request_hash': assignment['request_hash'], 'questions': [], 'answers': [], 'diagnostic_checks': [],
        'observation_id': capture['observation_id'], 'generation': capture['generation'],
        'registration_basis': 'responses_scene_assignment', 'identity_derivation': 'responses_boxes_and_history',
        'grounding': result.evidence, 'missing_evidence': list(result.missing_evidence)}
    if not assignment.get('request_hash'):
        raise DiagnosticError('scene_responses_evidence_required', {'observation_id': capture['observation_id']})
    visual_masks = {camera: {} for camera in capture['views']}
    evidence['committed_group_ids'] = dict(registration['group_ids'])
    if registration.get('searched_ids') is not None:
        evidence['searched_ids'] = sorted(registration['searched_ids'])
    evidence['association_digest'] = association_digest(capture, registration['group_ids'])
    matches = {match.group_id: match for match in result.history_matches}
    detections, confirmed, fragments = [], [], []
    measurement_cameras = {registration['group_ids'][group.group_id]: group.geometry_evidence['required_camera_id']
                           for group in result.groups if group.group_id in registration['group_ids']}
    for group in result.groups:
        identifier = registration['group_ids'].get(group.group_id)
        if identifier is None:
            continue
        if group.geometry_evidence.get('head_fragment'):
            fragments.append(identifier)
        for index in group.candidate_indices:
            candidate = result.observation.candidates[index]
            visual_masks[candidate['camera_id']][identifier] = candidate['silhouette_mask']
            if identifier in fragments or candidate['depth_evidence']['status'] != 'measured':
                continue
            entry = dict(candidate)
            entry.update(kind=entities[identifier]['kind'], entity_id=identifier)
            confirmed.append(entry)
            if entry['kind'] in {'table', 'marker'}:
                continue
            entry['identity_evidence'] = [{**identity_provenance(matches[group.group_id]), 'entity_id': identifier,
                'candidate': candidate['candidate_id'], 'camera': candidate['camera_id'],
                'observation_id': capture['observation_id'], 'generation': capture['generation'],
                'registration_basis': 'responses_scene_assignment', 'group_id': group.group_id}]
            detections.append(entry)
    visual = group_bound_surfaces(detections, entities, evidence)
    pending = set(registration['unresolved_candidates'])
    visual['unassociated_candidates'] = [
        {'group_id': group.group_id, 'kind': result.evidence['scene']['physical_metadata'][group.group_id]['kind'],
         'camera_ids': group.geometry_evidence['visual_camera_ids'],
         'measured_head_depth': any(result.observation.candidates[i]['camera_id'] == '3'
             and result.observation.candidates[i]['depth_evidence']['status'] == 'measured'
             for i in group.candidate_indices)}
        for group in result.groups if group.group_id in pending]
    visual.update(membership=registration['membership'], registered_entities={})
    # Unbound silhouettes can measure a surface at a fixed location without assigning an entity ID.
    unbound = (result.observation.candidates[i] for group in result.groups if group.group_id in pending
               for i in group.candidate_indices)
    head_table_masks = [c['silhouette_mask'] for c in unbound if c['kind'] == 'table' and c['camera_id'] == '3']
    return {'observation_id': capture['observation_id'], 'generation': capture['generation'],
        'measurement_cameras': measurement_cameras, 'head_fragments': fragments,
        'visual_masks': visual_masks, 'unbound_head_table_masks': head_table_masks, 'confirmed_candidates': confirmed, 'visual_result': visual,
        'sam3_queries': deepcopy(sam3_queries)}


def _check_capture(controller, context, capture, run_id):
    controller.check_generation()
    if controller.run_id != run_id or controller.state['status'] != 'running':
        raise DiagnosticError('grounding_cancelled', {'run_id': run_id})
    feedback = controller.simulation.robot_snapshot(include_tcp=False)
    idle = capture.get('active_commands') == [] and feedback.get('active_commands') == []
    if idle and (not feedback['available'] or any(
            'gripper_position_rad' not in feedback['arms'].get(arm, {}) for arm in ('A', 'B'))):
        # Refresh missing telemetry without losing an active command already seen at either check.
        try:
            feedback = controller.simulation.robot_snapshot(expected_generation=controller.state['generation'])
        except RobotFeedbackUnavailable as error:
            raise DiagnosticError('grounding_capture_invalidated', {
                **error.details, 'observation_id': capture['observation_id'], 'reason': 'robot_feedback_unavailable',
            }) from error
    reason = capture_reuse_rejection(capture, feedback,
        epoch_matches=context.get('capture_epochs', {}).get(capture['observation_id']) == controller.observation_epoch,
        now=time.monotonic(), max_age_s=None)
    if reason:
        raise DiagnosticError('grounding_capture_invalidated', {
            'failure_source': 'tianji_base' if reason in {'robot_feedback_unavailable', 'robot_feedback_error',
                                                          'command_state_unavailable'} else 'task',
            'reason': reason, 'observation_id': capture['observation_id'],
            'capture_active_commands': capture.get('active_commands'),
            'feedback_active_commands': feedback.get('active_commands'), 'feedback_error': feedback.get('physics_error'),
        })


def review_followup(controller, target, *, destination=None, processing=None):
    """Project the current commitment and its consumers onto one post-action frame."""
    progress, spec = controller.task_progress, controller.task_spec
    evidence = progress.review_context(target, destination=destination, processing=processing)
    final_for_input = not evidence['outstanding_if_verified']
    successor = controller.graph_executor.next_consumer()
    if successor and successor['type'] == 'skill':
        skill = successor['skill']
        contract = controller.registry.contracts[skill]
        evidence['on_success'] = {'skill': skill, 'preconditions': contract.preconditions,
                                  'visual_needs': contract.visual_needs}
        if successor['owner_id']:
            evidence['on_success']['input_id'] = successor['owner_id']
    elif successor and successor['type'] == 'router':
        evidence['undecided_condition'] = successor['condition']

    accounted = set(evidence['confirmed'].get('completed_inputs', ()))
    if final_for_input:
        accounted.add(evidence['input_id'])
    survey = final_for_input and spec.scope == 'all'
    remaining = [i for i in spec.target_refs if i not in accounted] if spec.scope == 'ids' else []
    locate = survey or (final_for_input and (
        bool(remaining) or spec.scope == 'count' and len(accounted) < spec.quantity))
    if final_for_input and remaining:
        evidence['pending_ids_if_verified'] = remaining
    if final_for_input and spec.scope == 'count':
        evidence['remaining_count_if_verified'] = spec.quantity - len(accounted)
    extra, subjects = [], {}
    if final_for_input and 'later_transfers' not in evidence and (survey or not locate):
        extra, subjects = controller.completion_questions()
    return {'review_context': evidence, 'next_input': locate, 'condition_subjects': subjects,
            'questions': [q.model_dump(mode='json') for q in extra]}


async def prepare_grounding(controller, context, capture, *, initial=False, scene_only=False, initial_probe_quotes=(),
                            next_input=False, census_only=False, unpack_check=None, placement=None, for_motion=False):
    """No capture or robot movement occurs here. The calling graph owns those effects."""
    from ..orchestration.schema import object_task_specs

    plan = context['initial_plan']
    if controller.task_progress.phase_history:
        # A later pickup already has a permanent ID. Only remeasure the live scene.
        scene_only = True
        plan = plan.model_copy(update={'task': controller.task_spec})
    # Initial grounding applies only before the ledger claims its first input.
    initial = initial and not controller.task_progress.input_ids
    run_id = controller.run_id
    _check_capture(controller, context, capture, run_id)
    revision = controller.memory.revision
    grounded_refs = context.get('grounded_refs', {})
    key = (capture['observation_id'], capture['generation'], revision,
           json.dumps(grounded_refs, sort_keys=True))
    cached = context.get('_grounding_attempt', {})
    if not scene_only and not census_only and not placement and unpack_check is None and cached.get('key') == key:
        if cached['status'] != 'success':
            raise DiagnosticError(cached['reason'], cached['details'])
        return cached['summary']
    perception = controller.algorithms.perception
    memory = controller.memory.active_entities()
    deliveries = confirmed_deliveries(memory)
    settled, reopened = controller.task_progress.delivery_candidates(deliveries, memory, reviewing=bool(placement))
    active = {key: row for key, row in memory.items() if key not in settled}
    if unpack_check is not None:
        # The staged input remains in the database until its visual verdict. Its before image identifies it.
        active.pop(unpack_check['input_entity_id'], None)
    history = {**active, **{key: memory[key] for key in settled}}
    reference = controller.memory.reference(history)
    delivery_ids = set(settled)
    if placement:
        # Reserve the released ID for this frame's review, never for new source candidates.
        reviewing = placement['subject']['target_id']
        if reviewing not in reference['identity_references']:
            raise DiagnosticError('placement_reference_missing', {'target_id': reviewing})
        active.pop(reviewing)
        delivery_ids.add(reviewing)
        reference['placement_review'] = placement
    reference['delivery_ids'] = sorted(delivery_ids)
    reference['departure_sites'] = {key: site for key, receipt in deliveries.items()
        if key in history and (site := delivery_support(receipt)) in history and not (placement and key == reviewing)}
    continuity = stationary_capture_reference(context.get('registered_capture'), capture)
    if continuity:
        reference['stationary_capture'] = continuity
    retained = controller.memory.objects.entities()
    delivered = controller.task_progress.completed_input_ids()
    if placement:
        delivered = delivered | {controller.task_progress.records[reviewing].get('root_input_id') or reviewing}
    if unpack_check is not None:
        delivered = delivered | {unpack_check['input_entity_id']}
    task_selectors = plan.grounding_selectors()
    proposals = [] if scene_only else [selector for selector in plan.task_selectors if not (
        isinstance(grounded_refs.get(selector.ref), str)
        and (retained.get(grounded_refs[selector.ref], {}).get('status') in {'consumed', 'removed', 'lost'}
             or selector.selection.role == 'target' and grounded_refs[selector.ref] in delivered))]
    audit, done = controller.visual_audit_sink()
    origin = context['initial_capture']
    try:
        single = context.get('single_transfer') is True
        later = single and capture['observation_id'] != origin['observation_id'] and not context.get('recovery_observation')
        recovery_id = context.get('recovery_observation', {}).get('target_id')
        if recovery_id:
            if recovery_id not in active:
                raise DiagnosticError('recovery_target_not_active', {'target_id': recovery_id})
            reference['recovery_target_id'] = recovery_id
        if later and not for_motion and capture['observation_id'] != (context.get('delivery_view') or {}).get('next_capture_id'):
            raise DiagnosticError('single_transfer_frame_unavailable', {'purpose': 'temporal_association'})
        if later:
            reference.pop('stationary_capture', None)
        first_frame = capture['observation_id'] == origin['observation_id']
        declarations = list(plan.declared_objects)
        pending = unpack_check if unpack_check is not None else context.get('pending_unpack_product') or {}
        product_id = pending.get('id')
        matching_product = (not first_frame and product_id in active
                            and pending['generation'] == capture['generation']
                            and (not next_input or pending.get('associated_frame') == capture['observation_id']))
        product_view = matching_product or unpack_check is not None
        # A delivered product leaves the pickup set, but the review still needs its CAD category.
        if product_view or any(
                memory[i].get('input_entity_id') for i in delivery_ids):
            from ..orchestration.schema import DeclaredObject
            from ..workcell.unpack import vla_processing_effect

            output = vla_processing_effect()['output']
            product_subject = DeclaredObject(scene_quote=output['description'], kind=output['kind'],
                color=output['color'], segmentation_prompt='black mechanical part', asset_id=output['asset_id'])
            declarations = [s for s in declarations if s.scene_quote != product_subject.scene_quote] + [product_subject]
        if product_view:
            product_quotes = {s.scene_quote for s in declarations if s.asset_id == output['asset_id']}
            reference['current_unpack_product'] = {'product_id': product_id, 'input_entity_id': pending['input_entity_id'],
                'processing_effect': 'one newly exposed black CAD part on the work table',
                'verify_result': unpack_check is not None, 'asset_id': output['asset_id'],
                'process_id': pending['process_id']}
            if pending.get('transfer_destination_id'):
                reference['current_unpack_product']['transfer_destination_id'] = pending['transfer_destination_id']
            if unpack_check is not None:
                before = unpack_check['before_unpack']
                if (before['generation'] != capture['generation'] or before['session_id'] != capture['session_id']
                        or before['time'] >= capture['time'] or before['observation_id'] == capture['observation_id']):
                    raise DiagnosticError('unpack_reference_frame_mismatch', {'product_id': product_id})
                reference['before_unpack'] = before
                if unpack_check['questions']:
                    reference['task_conditions'] = {k: unpack_check[k] for k in ('questions', 'condition_subjects')}
        reference['temporal_track_ids'] = sorted(history)
        reference['geometry_only'] = not declarations and bool(settled)
        reference['completed_box_regions'] = [r for r in settled.values() if r.get('source') != 'bound_surface_release']
        last_boxes = context.get('current_camera_boxes', {})
        frame = (capture['generation'], capture['observation_id'])
        cached = last_boxes if last_boxes.get('frame') == frame else {}
        current_inventory = cached.get('rows', [])
        asked = set(cached.get('asked', ()))
        allowed_quotes = {s.scene_quote for s in declarations}
        spatial = plan.task.selection_order in {'left_to_right', 'right_to_left'} and not scene_only
        census = (not scene_only and (first_frame or next_input or context.get('recovery_observation', {}).get('census'))
                  and (plan.task.scope == 'all' or plan.task.scope == 'count' and (plan.task.quantity > 1 or spatial)))
        initial_inventory = plan.scene_inventory
        locate = unpack_check is not None or (not first_frame and bool(allowed_quotes - asked))
        boxes = [row for row in (initial_inventory if first_frame else current_inventory)
                 if row.scene_quote in allowed_quotes and row.bbox]
        source_requested = plan.task.scope == 'all' and not scene_only
        if census_only and not (census and source_requested):
            raise DiagnosticError('source_survey_not_requested', {'observation_id': frame[1]})
        frame_state = (frame, tuple(sorted(allowed_quotes)), tuple(s.ref for s in proposals), source_requested, census,
                       pending.get('process_id') if product_view else None, recovery_id)
        prior_result = context.get('_responses_assignment', {})
        prior = prior_result.get('answer', {})
        # The last committed placement can provide measured-frame identities to the next phase.
        # Selection still comes exclusively from bind_next_transfer and its ordered receipts.
        closed = controller.task_progress.phase_history
        last = closed[-1]['placements'][-1] if closed else None
        handoff = bool(last and not next_input and not placement and last['observation_id'] == frame[1])
        same_frame = bool(prior_result and prior_result['key'][0] == frame)
        placement_answer = prior.get('placement_review')
        product_answer = prior.get('purpose') == 'verify_unpacking'
        review_mismatch = placement_answer and any(
            placement_answer['evidence'].get(k) != prior.get(k) for k in ('generation', 'observation_id', 'request_hash'))
        # Check the committed request before the general same-frame lookup. An identical
        # inventory key alone cannot authorize a different answer for the same release.
        view = context.get('delivery_view') or {}
        review_frame = (view.get('review_observation_id') if view.get('processed_input_id')
                        else (context.get('post_place_capture') or {}).get('observation_id'))
        reuse_review = next_input and not placement and unpack_check is None and frame[1] == review_frame
        if same_frame and for_motion:
            # A VLA approach can only reuse the bound placement review of this frame.
            action = prior_result.get('action_id')
            reviewed_hash = view.get('request_hash') if view.get('next_capture_id') == frame[1] else None
            if (not prior.get('request_hash') or (prior.get('generation'), prior.get('observation_id')) != frame
                    or prior_result.get('epoch') != controller.observation_epoch
                    or reviewed_hash and reviewed_hash != prior['request_hash']
                    or review_mismatch
                    or action and action not in {(context.get('release_receipt') or {}).get('release_feedback_id'),
                                                 (context.get('processing_action') or {}).get('process_id'),
                                                 view.get('process_id')}):
                raise DiagnosticError('action_survey_frame_mismatch', {'observation_id': frame[1]})
        elif handoff or reuse_review or (same_frame and (placement_answer or product_answer)):
            if handoff:
                proof, observed = last, last['observation_id']
            elif product_answer and matching_product:
                proof, observed = pending, pending.get('associated_frame')
            else:
                proof, observed = view, view.get('next_capture_id')
            expected = proof.get('request_hash')
            if (not expected or not same_frame or prior.get('request_hash') != expected
                    or (proof.get('generation'), observed) != frame
                    or (prior.get('generation'), prior.get('observation_id')) != frame
                    or handoff and not placement_answer
                    or review_mismatch):
                raise DiagnosticError('next_input_frame_invalidated', {'observation_id': frame[1],
                    'reason': 'previous_phase_review_mismatch' if handoff else 'action_review_mismatch'})
        covered = same_frame and 'selector_groups' in prior and all(s.ref in prior['selector_groups'] for s in proposals)
        shared_review = covered and (next_input or handoff or for_motion) and placement_answer and not placement
        shared_product = covered and matching_product and product_answer and prior_result['key'][3:] == frame_state[3:]
        # Only an explicitly observation-only graph may discharge a conditional without transfer receipts.
        count_hold = (first_frame and not scene_only and plan.task.scope == 'ids'
            and not any((plan.task.destination_ref, plan.task.placement_position, plan.task.processing,
                         plan.task.work_area_ref, plan.task.allowed_intermediate_refs))
            and all(scope.task is None for scope in plan.graph.subgraphs)
            and all(n.type in {'end', 'subgraph'} or n.type == 'skill' and n.skill in {'ground_task', 'verify_task_completion'}
                    for scope in [plan.graph, *plan.graph.subgraphs] for n in scope.nodes))
        if placement or unpack_check is not None:
            action_view = placement['action_view'] if placement else unpack_check['action_view']
            action_id = context['release_receipt']['release_feedback_id'] if placement else unpack_check['process_id']
            if (first_frame or action_view['action_id'] != action_id or action_view['next_capture_id'] != frame[1]
                    or action_view['epoch'] != controller.observation_epoch
                    or action_view['session_id'] != capture['session_id'] or action_view['generation'] != capture['generation']
                    or capture['time'] <= action_view['feedback_time']
                    or any(v.get('capture_time', 0) <= action_view['feedback_time'] for v in capture['views'].values())):
                raise DiagnosticError('post_action_frame_required', {'observation_id': frame[1]})
        if first_frame:
            seed = controller.compiler.initial_assignment
            if not seed or (seed['generation'], seed['observation_id']) != frame:
                raise DiagnosticError('initial_assignment_frame_changed', {'observation_id': frame[1]})
            assignment = {**seed, 'selector_groups': {s.ref: seed['selector_groups'][s.ref] for s in proposals},
                          'source_state': seed['source_state'] if source_requested else 'NOT_REQUESTED'}
        elif not placement and unpack_check is None and covered and (
                for_motion or not locate and (shared_review or shared_product or scene_only
                                              or prior_result['key'] == frame_state)):
            assignment = prior
            controller.emit('scene_responses_reused', '沿用当前三图的 Responses 定位与身份', {
                'observation_id': frame[1], 'request_hash': prior['request_hash'], 'purpose': prior['purpose']})
            if handoff:
                assignment = {**assignment, 'selector_groups': {}, 'source_state': 'NOT_REQUESTED',
                              'source_match_count': None}
        else:
            # A partial answer cannot justify a second survey of the same frozen triplet.
            if same_frame or (for_motion and (controller.state['current_step']['skill'] != 'observe_scene'
                    or controller.state['current_step'].get('template_id') == 'unpack_v1')):
                raise DiagnosticError('scene_responses_evidence_required', {
                    'observation_id': frame[1], 'request_hash': prior.get('request_hash') if same_frame else None,
                    'missing_roles': [s.ref for s in proposals if s.ref not in prior.get('selector_groups', {})]})
            controller.compiler.audit = audit
            if context.get('recovery_observation'):
                reason = '失败恢复重新采样：' + context['recovery_observation']['reason']
            elif unpack_check is not None:
                reason = '停机后核验拆包结果，定位本件产物'
            elif for_motion:
                reason = '授权恢复时补测当前三图中的任务物体'
            elif matching_product:
                reason = '用当前图像和历史参考定位已登记的本件产物'
            elif next_input and source_requested:
                reason = '交付后用当前视角清点来源余件并绑定下一件'
            elif next_input:
                reason = '交付后用当前视角重新定位下一件指定物体'
            else:
                reason = '任务图请求当前观测，定位物体并更新身份与角色'
            from ..orchestration.visual_contracts import visual_needs

            review = placement or unpack_check
            consumers = [controller.state['current_step']['skill'] if review else 'observe_scene']
            if source_requested:
                consumers.append('check_remaining_inputs')
            if next_input:
                consumers.extend(('select_target', 'observe_scene'))
            if review and any(q['name'] not in {'placement', 'input_on_table'} for q in review['questions']):
                consumers.append('verify_task_completion')
            needs = visual_needs(controller.registry, *consumers)
            if placement and not any(q['name'] == 'input_on_table' for q in placement['questions']):
                needs.remove('unpack_input')
            if unpack_check and not next_input and not any(d.kind == 'table' for d in declarations):
                needs.remove('support')
            trigger = {'trigger': reason, 'skill': (controller.state.get('current_step') or {}).get('skill'),
                       'target_refs': [s.ref for s in proposals if s.selection.role == 'target'],
                       'needs': [n for n in needs if locate or n != 'boxes'],
                       'previous_target_id': controller.state.get('target_id')}
            if context.get('recovery_observation'):
                trigger['recovery_observation'] = True
            if recovery_id and not proposals:
                trigger['recovery_target_id'] = recovery_id
                trigger['needs'] = [n for n in trigger['needs'] if n != 'roles']
            if next_input and source_requested:
                trigger['source_census'] = True
            if review:
                reference['review_context'] = {**review['review_context'], 'requested_evidence': trigger['needs'],
                    'effect_under_review': controller.registry.contracts[consumers[0]].expected_effects}
                trigger.update(action_view=dict(action_view), action_id=action_id)
            if placement:
                subject = placement['subject']
                trigger.update(target_id=reviewing, destination_id=subject['destination_id'],
                               trigger='验收刚释放的同一粉件是否直接放在白色桌面上' if subject['operation'] == 'task1'
                               else '核对本件的交付关系并关联原件')
            assignment = await controller.call_algorithm(controller.compiler.assign_instances, capture,
                [] if locate else boxes, history, reference, proposals,
                instruction=controller.state['instruction'], task=plan.task, bound_refs=grounded_refs,
                inspect_source=source_requested, post_release=bool(settled or later or context.get('pending_transfer')),
                subjects=declarations if locate else (), empty_source_finishes=next_input and source_requested,
                trigger=trigger, collection_census=census)
            _check_capture(controller, context, capture, run_id)
            if locate:
                from ..orchestration.schema import SceneProposal

                # Keep the detailed boxes in this frame's inventory and visual call archive.
                camera_boxes = assignment['camera_boxes']
                assignment = {key: value for key, value in assignment.items() if key != 'camera_boxes'}
                current_inventory = [SceneProposal.model_validate(row) for row in camera_boxes]
                asked = allowed_quotes
                context['current_camera_boxes'] = {'frame': frame, 'rows': current_inventory, 'asked': sorted(asked)}
                controller.emit('current_camera_boxes', '同一 Responses 返回当前帧实例框、身份与角色', {
                    'observation_id': frame[1], 'generation': frame[0], 'request_hash': assignment['request_hash'],
                    'subjects': sorted(asked), 'boxes': camera_boxes})
            context['_responses_assignment'] = {'key': frame_state, 'answer': assignment,
                'action_id': trigger.get('action_id'), 'epoch': controller.observation_epoch}
        reselected = set(assignment.get('reselected_ids', ())) & delivery_ids if first_frame else set()
        if reselected:
            delivery_ids -= reselected
            for identifier in reselected:
                active[identifier] = memory[identifier]
                settled.pop(identifier)
        if (delivery_ids or assignment.get('departures')) and not shared_review:
            if assignment.get('purpose') not in {'compile_task', 'initial_scene', 'locate_and_assign_instances',
                                                   'scene_identity_and_roles', 'verify_unpacking'}:
                raise ValueError('delivery_identity_frame_mismatch')
            delivery = delivery_observation(assignment, initial_inventory if first_frame else current_inventory, delivery_ids)
            matches, removed = controller.memory.record_delivery_observation(capture, delivery, expected_revision=revision)
            revision = controller.memory.revision
            for identifier in removed:
                history.pop(identifier)
                settled.pop(identifier, None)
                active.pop(identifier, None)
                delivery_ids.discard(identifier)
            controller.emit('delivery_identity', '交付物体身份关联', {'observation_id': frame[1],
                'generation': frame[0], 'request_hash': assignment['request_hash'], 'boxes_by_id': matches,
                'unbound_ids': sorted(delivery_ids - matches.keys()), 'removed_ids': sorted(removed)})
            if matches:
                from ..perception.instances.observation_labels import registered_reference_labels
                updated = controller.memory.active_entities()
                controller.record_annotation(capture, registered_reference_labels(capture,
                    controller.memory.reference({i: updated[i] for i in matches})))
        if placement:
            # The graph's next input step owns census validation, segmentation and registration.
            if controller.memory.revision != revision:
                raise DiagnosticError('grounding_database_revision_changed', {'observation_id': frame[1]})
            return {**assignment['placement_review'], 'boxes': matches.get(reviewing, {}), 'needs': trigger['needs']}
        if unpack_check is not None:
            # The next survey reuses these boxes for scene measurement, without another Responses call.
            comparison = assignment['unpack_comparison']
            name = comparison.get('accepted_group')
            selected = next((g for g in assignment['groups'] if g['group'] == name), None)
            boxes = {row.camera_id: list(row.bbox) for row in current_inventory
                     if selected and row.proposal_id in selected['proposals'] and row.bbox
                     and row.scene_quote in product_quotes}
            reported = comparison['verdict']
            verdict = 'REOBSERVE' if reported == 'PASS' and not (name and boxes) else reported
            return {'verdict': verdict, 'responses_verdict': reported, 'reason': comparison['reason'], 'product_group': name,
                    'boxes': boxes, 'observation_id': frame[1], 'generation': frame[0],
                    'request_hash': assignment['request_hash'], 'before_observation_id': before['observation_id']}
        if not first_frame:
            reference['temporal_box_frame'] = frame
            reference['temporal_box_quotes'] = sorted(asked)
        # Role counts apply to the current task inventory.
        task_refs = {s.ref for s in task_selectors}
        proposals = [s for s in proposals if s.ref in task_refs]
        remaining = max(0, plan.task.quantity - len(delivered)) if plan.task.scope == 'count' else None
        requested_groups = [name for selector in proposals if selector.selection.role == 'target'
                            for name in assignment['selector_groups'][selector.ref]] if spatial else []
        if spatial and census and assignment['source_match_count'] != len(set(requested_groups)):
            raise DiagnosticError('collection_inventory_incomplete', {'observation_id': frame[1],
                'source_state': assignment['source_state'], 'source_match_count': assignment['source_match_count'],
                'selected_groups': requested_groups, 'request_hash': assignment['request_hash'], 'missing_previous_ids': []})
        assignment = {**assignment, 'selector_groups': task_role_groups(assignment, proposals, remaining)}
        if census:
            target_refs = [s.ref for s in proposals if s.selection.role == 'target']
            try:
                evidence = collection_census(plan.task, assignment, target_refs, completed=delivered,
                    previous_refs={} if first_frame else grounded_refs)
            except DiagnosticError as error:
                controller.memory.record_missing_inputs(capture, error.details['missing_previous_ids'],
                    error.details['request_hash'], assignment['source_state'])
                raise
            controller.emit('collection_census', '本地核对来源数量与物体分组', evidence)
        # A census needs visual evidence, not pickup depth, segmentation or a new target binding.
        empty = next_input and source_requested and assignment['source_state'] == 'EMPTY_CONFIRMED'
        if empty:
            target_quotes = {s.scene_quote for s in task_selectors if s.selection.role == 'target'}
            if not target_quotes or not target_quotes <= asked or assignment['source_match_count'] != 0:
                raise DiagnosticError('source_visibility_unconfirmed', {'observation_id': frame[1],
                    'request_hash': assignment['request_hash'], 'status': 'unknown'})
            context['responses_target_order'] = []
        if census_only or empty:
            context['responses_source'] = {'status': assignment['source_state'], 'observation_id': frame[1],
                'source_match_count': assignment['source_match_count'], 'generation': frame[0],
                'request_hash': assignment['request_hash'], 'source': assignment['purpose']}
            if empty:
                controller.emit('source_survey', '来源区完整可见且没有余件', context['responses_source'])
            return context['responses_source']
        if matching_product and not for_motion:
            selected = [g for g in assignment['groups'] if g['history'] == product_id]
            product_boxes = {row.proposal_id for row in current_inventory if row.scene_quote in product_quotes}
            if len(selected) != 1 or not selected[0]['proposals'] or not set(selected[0]['proposals']) <= product_boxes:
                raise DiagnosticError('unpack_product_not_localized', {'target_id': product_id,
                    'process_id': pending['process_id'], 'observation_id': frame[1], 'request_hash': assignment['request_hash']})
        # A completed delivery can no longer count as a source input, but it still occupies space.
        reference['responses_assignments'] = assignment
        from .support import task1_pickup_groups

        reference['task1_pickup_groups'] = [] if for_motion else sorted(
            task1_pickup_groups(plan, assignment, controller.task_progress))
        result = await controller.call_algorithm(perception.ground, capture, entities=history, reference=reference,
            inventory=initial_inventory, current_inventory=current_inventory,
            declared_objects=declarations, initial_probe_quotes=initial_probe_quotes,
            proposal_observation_id=origin['observation_id'])
        _check_capture(controller, context, capture, run_id)
        order_evidence = None
        if spatial and requested_groups:
            order_evidence = current_spatial_order(plan.task.selection_order, requested_groups, result, capture)
            if not order_evidence['confirmed']:
                raise DiagnosticError('target_spatial_order_unconfirmed', {**order_evidence,
                    'observation_id': frame[1], 'request_hash': assignment['request_hash']})
        existing_matches = {m.entity_id: m for m in result.history_matches if m.outcome == 'existing'}
        measured_groups = {g.group_id for g in result.groups if g.geometry_evidence['status'] == 'measured'}
        if not for_motion:
            for identifier in (reopened | reselected) & existing_matches.keys():
                if existing_matches[identifier].group_id not in measured_groups:
                    raise DiagnosticError('reselected_delivery_requires_new_measurement', {'target_id': identifier})
        product_match = existing_matches[product_id] if matching_product and not for_motion else None
        if recovery_id:
            context['recovery_identity'] = {'target_id': recovery_id, 'observation_id': frame[1],
                'generation': frame[0], 'request_hash': assignment.get('request_hash'),
                'confirmed': recovery_id in existing_matches and bool(assignment.get('request_hash'))}
        searched_ids = set(history) if settled or for_motion else None
        if controller.experiment is not None and capture['observation_id'] == origin['observation_id']:
            from ..perception.instances.observation_labels import boxed_mask_preview
            controller.record_annotation(*boxed_mask_preview(capture, result.observation, initial_inventory))
        identities = registration_frame(capture, result, initial_inventory if first_frame else ())
        registration = controller.memory.commit_grounding(capture, identities, expected_revision=revision,
                                                         searched_ids=searched_ids)
        registration.update(unresolved_candidates=result.evidence['scene'].get('unresolved_groups', []),
                            missing_tracks=result.evidence['scene'].get('missing_tracks', []),
                            coverage=result.observation.coverage)
        if registration.get('searched_ids') is not None:
            registration['searched_ids'] = set(registration['searched_ids']) | set(registration['group_ids'].values())
        context['registered_capture'] = capture
        registered_revision = controller.memory.revision
        roles = {'identifiers': {}, 'membership': {}, 'unresolved_proposals': []}
        if not scene_only:
            role_entities = {i: row for i, row in registration['entities'].items() if i not in settled}
            from ..workcell.named_positions import IN_BOX, bare_box_destination
            if plan.task.placement_position == IN_BOX and bare_box_destination(plan.task.placement_quote):
                metadata = result.evidence['scene']['physical_metadata']
                visible_bins = sum(metadata[g.group_id]['kind'] == 'bin' and g.geometry_evidence['status'] == 'measured'
                                   for g in result.groups)
                if visible_bins > 1 or sum(e.get('kind') == 'bin' for e in role_entities.values()) > 1:
                    raise DiagnosticError('destination_box_not_specified', {'message': '请指明要放入哪个盒子。'})
            names = result.evidence['scene']['group_names']
            role_ids = {name: registration['group_ids'][key] for name, key in names.items() if key in registration['group_ids']}
            roles = resolved_roles(assignment, proposals, role_ids, grounded_refs)
            checks = check_initial_selection(controller.memory.history, proposals, roles,
                grounded_refs | roles['identifiers'], origin['observation_id'], frame[1])
            if checks:
                controller.emit('selection_evidence', '核对初始位置和物体身份', {'checks': checks})
            if count_hold:
                context['initial_hold_evidence'] = initial_hold_evidence(plan.task, assignment, role_ids, roles['identifiers'])
            ranked = [g for s in proposals if s.selection.role == 'target' for g in assignment['selector_groups'][s.ref]]
            if spatial and any(g not in role_ids for g in ranked):
                raise DiagnosticError('ranked_target_not_measured', {'ranked_groups': ranked, 'observation_id': frame[1]})
            context['responses_target_order'] = [role_ids[g] for g in ranked if g in role_ids]
            context['responses_source'] = {'status': assignment['source_state'], 'observation_id': capture['observation_id'],
                'source_match_count': assignment.get('source_match_count'),
                'generation': capture['generation'], 'request_hash': assignment['request_hash']}
            if order_evidence:
                context['responses_source']['spatial_order'] = order_evidence
            _check_capture(controller, context, capture, run_id)
            if controller.memory.revision != registered_revision:
                raise DiagnosticError('grounding_database_revision_changed', {'observation_id': capture['observation_id']})
    finally:
        done.set()
    registration.update(roles)
    refs = {**grounded_refs, **roles['identifiers']}
    registration['identifiers'] = refs
    task_status = 'not_checked' if scene_only else 'unknown' if roles['unresolved_proposals'] else 'success'
    controller.emit('task_grounding_evidence', 'Responses 实例与任务角色绑定', {
        'status': task_status, 'observation_id': capture['observation_id'], 'generation': capture['generation'],
        'registered_ids': registration['group_ids'], 'role_bindings': roles['identifiers'],
        'missing_evidence': roles['unresolved_proposals'],
        'evidence': result.evidence})
    entities = controller.memory.objects.entities()
    context['grounded_refs'] = refs
    grounded = _geometry_binding(capture, result, registration, entities, perception.segmentation_evidence)
    # Join the answer to registered IDs, never to a label or an unbound history hint.
    names = result.evidence['scene']['group_names']
    grounded['bin_sites'] = {registration['group_ids'][names[g['group']]]: g['bin_sites']
        for g in assignment['groups'] if g.get('bin_sites') and not g.get('head_fragment')
        and names.get(g['group']) in registration['group_ids']}
    grounded['request_hash'] = assignment['request_hash']
    context['grounded_observation'] = grounded
    context['identity_reference'] = {**controller.memory.reference(registration['entities']),
        'observation_id': capture['observation_id'], 'generation': capture['generation'], 'time': capture['time'],
        'object_memory_snapshot': controller.memory.objects.snapshot(), 'owner_id': controller.run_id}
    from ..perception.instances.observation_labels import registered_reference_labels
    controller.record_annotation(capture, registered_reference_labels(capture, context['identity_reference']))
    scene_summary = {'observation_id': capture['observation_id'], 'group_ids': registration['group_ids'],
        'unresolved_candidates': registration['unresolved_candidates'], 'missing_tracks': registration['missing_tracks'],
        'coverage': registration['coverage'], 'task_status': task_status,
        'unconfirmed_deliveries': registration['unconfirmed_deliveries'],
        'lost_entity_ids': sorted(registration['lost_entities'])}
    controller.emit('scene_association_committed', '已保存场景实例与观测', scene_summary)
    controller.state['scene_association'] = scene_summary
    if surface_error := result.evidence.get('surface_error'):
        from ..perception.errors import PerceptionError
        raise PerceptionError(surface_error['message'], details=surface_error['details'])
    if product_match and product_match.group_id not in measured_groups:
        raise DiagnosticError('perception_depth_insufficient', {'target_id': product_id, 'observation_id': capture['observation_id'],
            'identity_confirmed': True, 'request_hash': assignment['request_hash'], 'camera_ids': list(product_match.evidence['boxes'])})
    if scene_only:
        return scene_summary
    if roles['unresolved_proposals']:
        details = {'missing_evidence': roles['unresolved_proposals'], 'observation_id': capture['observation_id'],
                   'confirmed_scene_ids': list(registration['group_ids'].values())}
        reason = next((item['reason'] for item in roles['unresolved_proposals']
                       if item['reason'].startswith('historical_selection_')), 'task_grounding_unknown')
        context['_grounding_attempt'] = {'key': (capture['observation_id'], capture['generation'],
            controller.memory.revision, json.dumps(refs, sort_keys=True)), 'status': 'unknown',
            'reason': reason, 'details': details}
        controller.state['facts']['task_grounded'] = False
        raise DiagnosticError(reason, details)
    binding = bind_compiled_task(plan, registration, entities)
    controller.task_spec = plan.task.model_validate(binding['task_spec'])
    controller.task_bindings = binding['task_bindings']
    controller.object_tasks = object_task_specs(binding['policy_graph'])
    if controller.object_tasks:
        from ..workcell.named_positions import requires_task1

        selectors = [s.model_dump() for s in plan.task_selectors]
        controller.task_progress.task1_input_ids = {refs[scope.input_id] for scope in plan.graph.subgraphs
            if scope.task and scope.input_id in refs and requires_task1(scope.task.model_dump(), selectors)}
    controller.task_progress.register_entities(entities, roles['membership'])
    active = set(controller.task_progress.input_ids) | controller.task_progress.completed_input_ids()
    for identifier, membership in roles['membership'].items():
        record = controller.task_progress.records.get(identifier)
        if record and identifier not in active and controller.task_progress.membership.get(identifier) != membership:
            controller.task_progress.membership[identifier] = record['visual_membership'] = membership
            controller.task_progress.ledger_revision += 1
    if initial:
        controller.task_progress.configure_task(controller.task_spec, [], object_tasks=controller.object_tasks)
    else:
        controller.task_progress.task_spec = controller.task_spec
        controller.task_progress.object_tasks = controller.object_tasks
    executor = controller.graph_executor
    if executor is not None:
        executor.update_entity_refs(refs)
        if controller.active_object_task is not None and executor.active_task_template is not None:
            controller.active_object_task = controller.task_spec.model_validate(executor.bind_task(executor.active_task_template))
            controller.state['active_object_task'] = controller.active_object_task.model_dump(mode='json')
        executor.bindings.update({'$source': controller.task_bindings.get('source_id'),
            '$destination': controller.task_bindings.get('destination_id'), '$work_area': controller.task_bindings.get('work_area_id')})
    controller.state.update(task_spec=controller.task_spec.model_dump(mode='json'),
                            task_bindings=deepcopy(controller.task_bindings))
    controller.state['facts']['task_grounded'] = True
    summary = {'success': True, 'status': 'success', 'observation_id': capture['observation_id'],
        'entity_ref_bindings': deepcopy(refs), 'registration_basis': 'responses_scene_assignment'}
    context['_grounding_attempt'] = {'key': (capture['observation_id'], capture['generation'],
        controller.memory.revision, json.dumps(refs, sort_keys=True)), 'status': 'success', 'summary': summary}
    controller.emit('task_grounding_committed', '已提交 RGBD 身份与任务引用', summary)
    controller.state['grounding'] = summary
    return summary
