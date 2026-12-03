"""Execute frozen-frame grounding and publish accepted bindings at the runtime boundary."""
import asyncio
import hashlib
import json
import time
from copy import deepcopy
from functools import partial

from ..core.grounding import identity_provenance
from ..visual_identity import group_bound_surfaces
from ..object_memory import restored_object_record
from ..robot_contracts import RobotFeedbackUnavailable
from ..robot_skills.observation import capture_reuse_rejection, stationary_capture_reference
from ..role_constraints import uses_history
from ..agent.scene_grounding import resolved_roles
from .compiled_task import bind_compiled_task
from .diagnostics import DiagnosticError


async def _measure_during_assignment(assignment, measure):
    """Initial boxes are already frozen. Join their SAM3 work before releasing the shared perception client."""
    worker = asyncio.create_task(asyncio.to_thread(measure))
    try:
        result = await assignment
        return result, await asyncio.shield(worker)
    finally:
        await asyncio.shield(asyncio.gather(worker, return_exceptions=True))


def initial_hold_evidence(task, answer, registered_groups, bindings):
    """A read-only branch needs an explicit user clause and an independent census on the initial exposure."""
    check = answer['initial_hold']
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


def fixed_targets_delivered(spec, progress):
    """Keep the selected task roles once every member of a finite selection is delivered."""
    if spec is None or spec.scope not in {'ids', 'count'}:
        return False
    delivered = progress.completed_input_ids(require_landing=False)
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
    if fixed_targets_delivered(spec, progress):
        return True
    return (spec.scope == 'ids' and bool(progress.completed_input_ids(require_landing=False)) and bool(plan.task_selectors)
            and all(selector.selection.binding_mode == 'once' and isinstance(refs.get(selector.ref), str)
                    for selector in plan.task_selectors))


def _geometry_binding(capture, result, registration, entities, sam3_queries):
    assignment = result.evidence['assignments']
    evidence = {'source': 'rgbd_instance_association', 'component': 'responses', 'purpose': assignment.get('purpose', 'scene_identity_and_roles'),
        'request_hash': assignment['request_hash'], 'questions': [], 'answers': [], 'diagnostic_checks': [],
        'observation_id': capture['observation_id'], 'generation': capture['generation'],
        'registration_basis': 'responses_scene_assignment', 'identity_derivation': 'responses_boxes_and_history',
        'grounding': result.evidence, 'missing_evidence': list(result.missing_evidence)}
    if assignment['request_hash'] is None:
        evidence.update(component='local_map', purpose='inherit_unchanged_geometry',
                        identity_derivation='no_current_identity_candidates')
    visual_masks = {camera: {} for camera in capture['views']}
    frame_obstacles = []
    evidence['committed_group_ids'] = dict(registration['group_ids'])
    if registration.get('searched_ids') is not None:
        evidence['searched_ids'] = sorted(registration['searched_ids'])
    evidence['association_digest'] = hashlib.sha256(json.dumps(
        [capture['observation_id'], capture['generation'], registration['group_ids']], sort_keys=True).encode()).hexdigest()
    matches = {match.group_id: match for match in result.history_matches}
    detections, confirmed = [], []
    for group in result.groups:
        identifier = registration['group_ids'].get(group.group_id)
        if identifier is None:
            if matches[group.group_id].evidence.get('transient_obstacle'):
                members = [result.observation.candidates[i] for i in group.candidate_indices
                           if result.observation.candidates[i]['depth_evidence']['status'] == 'measured']
                if members:
                    frame_obstacles.append([{**row, 'entity_id': 'frame-obstacle:' + group.group_id} for row in members])
            continue
        for index in group.candidate_indices:
            candidate = result.observation.candidates[index]
            visual_masks[candidate['camera_id']][identifier] = candidate['silhouette_mask']
            if candidate['depth_evidence']['status'] != 'measured':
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
        {'group_id': group.group_id, 'kind': result.observation.candidates[group.candidate_indices[0]]['kind'],
         'camera_ids': [result.observation.candidates[n]['camera_id'] for n in group.candidate_indices]}
        for group in result.groups if group.group_id in pending]
    visual.update(membership=registration['membership'], registered_entities={})
    # Unbound silhouettes can measure a surface at a fixed location without assigning an entity ID.
    unbound = (result.observation.candidates[i] for group in result.groups if group.group_id in pending
               for i in group.candidate_indices)
    head_table_masks = [c['silhouette_mask'] for c in unbound if c['kind'] == 'table' and c['camera_id'] == '3']
    return {'observation_id': capture['observation_id'], 'generation': capture['generation'],
        'visual_masks': visual_masks, 'frame_obstacles': frame_obstacles, 'unbound_head_table_masks': head_table_masks, 'confirmed_candidates': confirmed, 'visual_result': visual,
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


async def prepare_grounding(controller, context, capture, *, initial=False, scene_only=False, initial_probe_quotes=(), return_motion=False, next_input=False):
    """No capture or robot movement occurs here. The calling graph owns those effects."""
    from ..agent.schema import object_task_specs

    plan = context['initial_plan']
    # Initial grounding applies only before the ledger claims its first input.
    initial = initial and not controller.task_progress.input_ids
    run_id = controller.run_id
    revision = controller.object_database.revision
    grounded_refs = context.get('grounded_refs', {})
    key = (capture['observation_id'], capture['generation'], revision,
           json.dumps(grounded_refs, sort_keys=True))
    _check_capture(controller, context, capture, run_id)
    cached = context.get('_grounding_attempt', {})
    if not scene_only and cached.get('key') == key:
        if cached['status'] != 'success':
            raise DiagnosticError('task_grounding_unknown', cached['details'])
        return cached['summary']
    perception = controller.algorithms.perception
    await controller.call_algorithm(controller.algorithms.prepare_observation_memory)
    memory = controller.object_registrar.entities()
    from ..container_occupancy import completed_box_entries
    settled = completed_box_entries(memory)
    active = {key: row for key, row in memory.items() if key not in settled}
    reference = controller.object_database.reference(active)
    continuity = stationary_capture_reference(context.get('registered_capture'), capture)
    if continuity:
        reference['stationary_capture'] = continuity
    retained = controller.object_memory.entities()
    delivered = controller.task_progress.completed_input_ids()
    proposals = [] if scene_only else [selector for selector in plan.task_selectors if not (
        isinstance(grounded_refs.get(selector.ref), str)
        and (retained.get(grounded_refs[selector.ref], {}).get('status') in {'consumed', 'removed', 'lost'}
             or selector.selection.role == 'target' and grounded_refs[selector.ref] in delivered))]
    audit, done = controller.visual_audit_sink()
    origin = context['initial_capture']
    try:
        single = context.get('single_transfer') is True
        later = single and capture['observation_id'] != origin['observation_id']
        if later and capture['observation_id'] != (context.get('post_place_capture') or {}).get('observation_id'):
            raise DiagnosticError('single_transfer_frame_unavailable', {'purpose': 'temporal_association'})
        from .return_geometry import return_geometry_tracks

        tracked = None
        if return_motion:
            lifecycle = controller.spatial_memory.lifecycle()
            tracked = return_geometry_tracks(context, capture, controller.spatial_memory.scene, lifecycle, {**reference, 'entities': memory}, run_id)
            if tracked is None:
                raise DiagnosticError('return_local_map_binding_unavailable', {'observation_id': capture['observation_id']})
            if tracked:
                newly_stale = tracked - set(lifecycle.get('invalidated_entity_ids', ()))
                if newly_stale:
                    controller.spatial_memory.invalidate(sorted(newly_stale), changed_by_operation=[])
        required_return_ids = tracked or set()
        missing_return_ids = set()
        receipt_frame = (context.get('container_entry_receipt') or {}).get('observation_id')
        existing_only = later or tracked is not None or (return_motion and receipt_frame == capture['observation_id'])
        reference['existing_ids_only'] = existing_only
        if later:
            reference.pop('stationary_capture', None)
        first_frame = capture['observation_id'] == origin['observation_id']
        declarations = plan.declared_objects
        if tracked is not None:
            quotes = {active[i]['segmentation_query']['scene_quote'] for i in tracked}
            declarations = [s for s in declarations if s.scene_quote in quotes]
            if quotes != {s.scene_quote for s in declarations}:
                raise DiagnosticError('return_local_map_binding_unavailable', {'observation_id': capture['observation_id']})
        elif settled:
            retired_quotes = {(memory[i].get('segmentation_query') or {}).get('scene_quote') for i in settled}
            active_quotes = {(row.get('segmentation_query') or {}).get('scene_quote') for row in active.values()}
            # A collection can contain additional inputs of the same category beyond its initial census.
            collection = plan.task.scope in {'count', 'all'}
            declarations = [s for s in declarations if s.scene_quote not in retired_quotes - active_quotes
                            or collection and s.kind == 'object']
        required = set(active) if tracked is None else tracked
        reference['temporal_track_ids'] = sorted(required)
        reference['geometry_only'] = not declarations and bool(settled or tracked is not None)
        reference['completed_box_regions'] = list(settled.values())
        last_boxes = context.get('current_camera_boxes', {})
        frame = (capture['generation'], capture['observation_id'])
        cached = last_boxes if last_boxes.get('frame') == frame else {}
        current_inventory = cached.get('rows', [])
        asked = set(cached.get('asked', ()))
        allowed_quotes = {s.scene_quote for s in declarations}
        locate = not first_frame and bool(allowed_quotes - asked)
        boxes = [row for row in (plan.scene_inventory if first_frame else current_inventory)
                 if row.scene_quote in allowed_quotes and row.bbox]
        if scene_only and capture['observation_id'] == (context.get('post_place_capture') or {}).get('observation_id') and not return_motion:
            proposals = [s for s in plan.task_selectors if s.selection.role in {'target', 'destination', 'reference', 'support'}
                         and s.selection.binding_mode == 'once' and isinstance(grounded_refs.get(s.ref), str)]
        source_requested = plan.task.scope == 'all' and not scene_only
        landing = None
        target = controller.state.get('target_id')
        receipt = context.get('pending_landings', {}).get(target)
        if (receipt and frame[1] == (context.get('post_place_capture') or {}).get('observation_id')
                and receipt.get('generation') == capture['generation'] and not next_input):
            from ..agent.placement_verification import landing_region
            table = (context.get('observation') or {}).get('demo_tables', {}).get('tables', {}).get(receipt['support_entity_id'])
            landing = landing_region(capture, receipt, table)
        frame_state = (frame, tuple(sorted(allowed_quotes)), tuple(s.ref for s in proposals), source_requested,
                       landing['release_feedback_id'] if landing else None)
        prior_result = context.get('_responses_assignment', {})
        measured_observation = None
        # Only an explicitly observation-only graph may discharge a conditional without transfer receipts.
        count_hold = (first_frame and not scene_only and plan.task.scope == 'ids'
            and not any((plan.task.destination_ref, plan.task.placement_position, plan.task.processing,
                         plan.task.work_area_ref, plan.task.allowed_intermediate_refs))
            and all(scope.task is None for scope in plan.graph.subgraphs)
            and all(n.type in {'end', 'subgraph'} or n.type == 'skill' and n.skill in {'ground_task', 'verify_task_completion'}
                    for scope in [plan.graph, *plan.graph.subgraphs] for n in scope.nodes))
        if tracked == set():
            # The local map inherits all unchanged obstacles; there is no identity question on this exposure.
            assignment = {'groups': [], 'hold': [], 'reject': [], 'selector_groups': {},
                'source_state': 'NOT_REQUESTED', 'request_hash': None, 'observation_id': frame[1], 'generation': frame[0]}
        elif first_frame and not count_hold and controller.compiler.initial_assignment is not None:
            seed = controller.compiler.initial_assignment
            if (seed['generation'], seed['observation_id']) != frame:
                raise DiagnosticError('initial_assignment_frame_changed', {'observation_id': frame[1]})
            assignment = {**seed, 'selector_groups': {s.ref: seed['selector_groups'][s.ref] for s in proposals},
                          'source_state': seed['source_state'] if source_requested else 'NOT_REQUESTED'}
        elif (not locate and prior_result.get('key', ())[:4] == frame_state[:4]
              and (landing is None or prior_result['key'] == frame_state)):
            assignment = prior_result['answer']
        else:
            controller.compiler.audit = audit
            assignment_call = controller.call_algorithm(controller.compiler.assign_instances, capture,
                [] if locate else boxes, {i: active[i] for i in required}, reference, proposals,
                instruction=controller.state['instruction'], task=plan.task, bound_refs=grounded_refs,
                inspect_source=source_requested, post_release=bool(settled or later or context.get('pending_landings')),
                landing=landing, subjects=declarations if locate else (), empty_source_finishes=next_input and source_requested,
                count_hold=count_hold)
            if first_frame and boxes:
                measure = partial(perception.measure_grounding_candidates, capture, reference=reference,
                    inventory=plan.scene_inventory, current_inventory=current_inventory,
                    proposal_observation_id=origin['observation_id'], declared_objects=declarations,
                    initial_probe_quotes=initial_probe_quotes)
                assignment, measured_observation = await _measure_during_assignment(assignment_call, measure)
            else:
                assignment = await assignment_call
            _check_capture(controller, context, capture, run_id)
            if locate:
                from ..agent.schema import SceneProposal

                # Keep the detailed boxes in this frame's inventory and visual call archive.
                camera_boxes = assignment['camera_boxes']
                assignment = {key: value for key, value in assignment.items() if key != 'camera_boxes'}
                current_inventory = [SceneProposal.model_validate(row) for row in camera_boxes]
                asked = allowed_quotes
                context['current_camera_boxes'] = {'frame': frame, 'rows': current_inventory, 'asked': sorted(asked)}
                controller.emit('current_camera_boxes', '同一 Responses 返回当前帧实例框、身份与角色', {
                    'observation_id': frame[1], 'generation': frame[0], 'request_hash': assignment['request_hash'],
                    'subjects': sorted(asked), 'boxes': camera_boxes})
            context['_responses_assignment'] = {'key': frame_state, 'answer': assignment}
        if not first_frame:
            reference['temporal_box_frame'] = frame
            reference['temporal_box_quotes'] = sorted(asked)
        target_quotes = {s.scene_quote for s in plan.task_selectors if s.selection.role == 'target'}
        if (next_input and source_requested and assignment['source_state'] == 'EMPTY_CONFIRMED'
                and target_quotes and target_quotes <= asked
                and not any(row.scene_quote in target_quotes for row in current_inventory)):
            context['responses_target_order'] = []
            context['responses_source'] = {'status': 'EMPTY_CONFIRMED', 'observation_id': frame[1],
                'generation': frame[0], 'request_hash': assignment['request_hash'], 'source': assignment['purpose']}
            controller.emit('source_survey', '来源区完整可见且没有余件', context['responses_source'])
            return context['responses_source']
        reference['responses_assignments'] = assignment
        reference['batch_refs'] = [s.ref for s in proposals if s.selection.role == 'target'
            and s.selection.binding_mode == 'each_selection' and plan.task.selection_order != 'explicit']
        result = await controller.call_algorithm(perception.ground, capture, entities={i: active[i] for i in required}, reference=reference,
            inventory=plan.scene_inventory, current_inventory=current_inventory,
            declared_objects=declarations, initial_probe_quotes=initial_probe_quotes,
            proposal_observation_id=context['initial_capture']['observation_id'], measured_observation=measured_observation)
        _check_capture(controller, context, capture, run_id)
        searched_ids = set(active) if settled else None
        if tracked is not None:
            accepted = {m.entity_id for m in result.history_matches if m.outcome == 'existing'}
            searched_ids = tracked | accepted
            controller.emit('return_geometry_scope', '释放帧局部建图', {
                'observation_id': frame[1], 'required_ids': sorted(tracked),
                'measured_ids': sorted(accepted), 'retained_ids': sorted(set(memory) - searched_ids),
                'receipt_id': context['container_entry_receipt']['receipt_id']})
        if required_return_ids:
            accepted = {m.entity_id for m in result.history_matches if m.outcome == 'existing'}
            missing_return_ids = required_return_ids - accepted
        if controller.experiment is not None and capture['observation_id'] == origin['observation_id']:
            from ..observation_labels import boxed_mask_preview
            controller.record_annotation(*boxed_mask_preview(capture, result.observation, plan.scene_inventory))
        registration = controller.object_registrar.commit_grounding(capture, result, expected_revision=revision,
            existing_ids_only=existing_only, searched_ids=searched_ids,
            inventory=plan.scene_inventory if capture['observation_id'] == origin['observation_id'] else ())
        if registration.get('searched_ids') is not None:
            registration['searched_ids'] = set(registration['searched_ids']) | set(registration['group_ids'].values())
        context['registered_capture'] = capture
        registered_revision = controller.object_database.revision
        roles = {'identifiers': {}, 'membership': {}, 'unresolved_proposals': [], 'decision_records': []}
        if not scene_only:
            role_entities = {i: row for i, row in registration['entities'].items() if i not in settled}
            if grounded_refs and any(uses_history(s.selection.predicate) for s in proposals):
                role_entities = {i: row for i, row in (retained | registration['lost_entities'] | role_entities).items() if i not in settled}
            from ..named_positions import IN_BOX, bare_box_destination
            if (plan.task.placement_position == IN_BOX and bare_box_destination(plan.task.placement_quote)
                    and sum(e.get('kind') == 'bin' for e in role_entities.values()) > 1):
                raise DiagnosticError('destination_box_not_specified', {'message': '请指明要放入哪个盒子。'})
            names = result.evidence['scene']['group_names']
            role_ids = {name: registration['group_ids'][key] for name, key in names.items() if key in registration['group_ids']}
            roles = resolved_roles(assignment, proposals, role_ids, grounded_refs)
            if count_hold:
                context['initial_hold_evidence'] = initial_hold_evidence(plan.task, assignment, role_ids, roles['identifiers'])
            context['responses_target_order'] = [role_ids[g] for s in proposals if s.selection.role == 'target'
                for g in assignment['selector_groups'][s.ref] if g in role_ids]
            context['responses_source'] = {'status': assignment['source_state'], 'observation_id': capture['observation_id'],
                'generation': capture['generation'], 'request_hash': assignment['request_hash']}
            _check_capture(controller, context, capture, run_id)
            if controller.object_database.revision != registered_revision:
                raise DiagnosticError('grounding_database_revision_changed', {'observation_id': capture['observation_id']})
            if not roles['unresolved_proposals']:
                controller.object_registrar.apply_geometry_policies(proposals, roles['identifiers'],
                                                                   expected_revision=registered_revision)
                if controller.object_database.revision != registered_revision:
                    registration['entities'] = controller.object_registrar.entities()
    finally:
        done.set()
    registration.update(roles)
    refs = {**grounded_refs, **roles['identifiers']}
    registration['identifiers'] = refs
    task_status = 'not_checked' if scene_only else 'unknown' if roles['unresolved_proposals'] else 'success'
    controller.emit('task_grounding_evidence', 'Responses 实例与任务角色绑定', {
        'status': task_status, 'observation_id': capture['observation_id'], 'generation': capture['generation'],
        'registered_ids': registration['group_ids'], 'role_bindings': roles['identifiers'],
        'missing_evidence': roles['unresolved_proposals'], 'role_decisions': roles['decision_records'],
        'evidence': result.evidence})
    controller.object_memory.restore(tuple(restored_object_record(row) for row in
        (*registration['entities'].values(), *registration['lost_entities'].values())))
    controller.object_memory.observation_id = capture['observation_id']
    entities = controller.object_memory.entities()
    context['grounded_refs'] = refs
    context['grounded_observation'] = _geometry_binding(capture, result,
        registration, entities, perception.segmentation_evidence)
    context['grounded_observation']['visual_result']['evidence']['declared_scene_quotes'] = [
        subject.scene_quote for subject in plan.declared_objects]
    context['identity_reference'] = {**controller.object_database.reference({i: row for i, row in registration['entities'].items() if i not in settled}),
        'observation_id': capture['observation_id'], 'generation': capture['generation'], 'time': capture['time'],
        'object_memory_snapshot': controller.object_memory.snapshot(), 'owner_id': controller.run_id}
    from ..observation_labels import registered_reference_labels
    controller.record_annotation(capture, registered_reference_labels(capture, context['identity_reference']))
    scene_summary = {'observation_id': capture['observation_id'], 'group_ids': registration['group_ids'],
        'unresolved_candidates': registration['unresolved_candidates'], 'missing_tracks': registration['missing_tracks'],
        'coverage': registration['coverage'], 'task_status': task_status,
        'unconfirmed_deliveries': registration['unconfirmed_deliveries'],
        'lost_entity_ids': sorted(registration['lost_entities'])}
    controller.emit('scene_association_committed', '已保存场景实例与观测', scene_summary)
    controller.state['scene_association'] = scene_summary
    if missing_return_ids:
        raise DiagnosticError('return_geometry_unconfirmed', {
            'observation_id': capture['observation_id'], 'missing_entity_ids': sorted(missing_return_ids)})
    if scene_only:
        return scene_summary
    if roles['unresolved_proposals']:
        details = {'missing_evidence': roles['unresolved_proposals'], 'observation_id': capture['observation_id'],
                   'confirmed_scene_ids': list(registration['group_ids'].values())}
        context['_grounding_attempt'] = {'key': (capture['observation_id'], capture['generation'],
            controller.object_database.revision, json.dumps(refs, sort_keys=True)), 'status': 'unknown', 'details': details}
        controller.state['facts']['task_grounded'] = False
        raise DiagnosticError('task_grounding_unknown', details)
    binding = bind_compiled_task(plan, registration, entities)
    controller.task_spec = plan.task.model_validate(binding['task_spec'])
    controller.task_bindings = binding['task_bindings']
    controller.object_tasks = object_task_specs(binding['policy_graph'])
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
        controller.object_database.revision, json.dumps(refs, sort_keys=True)), 'status': 'success', 'summary': summary}
    controller.emit('task_grounding_committed', '已提交 RGBD 身份与任务引用', summary)
    controller.state['grounding'] = summary
    return summary
