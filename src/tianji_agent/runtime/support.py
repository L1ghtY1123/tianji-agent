"""Use current Responses groups for support relations and check explicit source regions separately."""
from copy import deepcopy

import numpy as np

from ..orchestration.role_constraints import check_selection, observation_times
from ..task_graph.evidence_versions import digest
from ..robot.errors import DiagnosticError


def _bound_groups(evidence):
    grounding = evidence.get('grounding') or {}
    names = grounding.get('scene', {}).get('group_names') or {}
    committed = evidence.get('committed_group_ids') or {}
    rows = {row['group']: row for row in (grounding.get('assignments') or {}).get('groups', ())}
    ids = {g: committed.get(names.get(g)) for g, row in rows.items() if row.get('history') != 'NO_BIND'}
    return rows, ids


def task1_pickup_groups(plan, assignment, progress):
    """Bind the metric view before the first XYZ measurement, including re-observations by ID."""
    from ..workcell.named_positions import requires_task1

    references = set(plan.task.target_refs) if progress.task1_required else set()
    for scope in plan.graph.subgraphs:
        if scope.task and requires_task1(scope.task.model_dump(), [s.model_dump() for s in plan.task_selectors]):
            references.add(scope.input_id)
    groups = {group for ref in references for group in assignment['selector_groups'].get(ref, ())}
    for row in assignment['groups']:
        key = row['history']
        if key in progress.records and progress.membership.get(key) == 'required' and progress.uses_task1(key):
            if progress.records[key].get('transfers'):
                groups.discard(row['group'])
            else:
                groups.add(row['group'])
    return groups


def visual_support(observation, identifier, entities):
    """Resolve only current-frame references that survived the existing identity registrar."""
    evidence = observation.get('visual_identity', {}).get('evidence') or {}
    assignment = (evidence.get('grounding') or {}).get('assignments') or {}
    request = evidence.get('request_hash')
    frame = {key: observation.get(key) for key in ('observation_id', 'generation')}

    def unknown(reason):
        raise DiagnosticError('observed_support_unknown', {**frame, 'status': 'unknown',
                              'target_id': identifier, 'reason': reason})

    if (not request or request != assignment.get('request_hash')
            or any(value is None or assignment.get(key) != value for key, value in frame.items())):
        unknown('visual_evidence_missing_or_stale')
    from ..memory.references import bound_identity_coverage_source

    coverage = observation.get('visual_identity', {}).get('identity_coverage') or {}
    accepted = coverage.get('accepted_entity_ids', ())
    if identifier not in accepted or not bound_identity_coverage_source(observation):
        unknown('target_identity_unconfirmed')
    rows, ids = _bound_groups(evidence)
    targets = [g for g, key in ids.items() if key == identifier]
    if len(targets) != 1 or identifier not in entities:
        unknown('target_group_unconfirmed')
    target = targets[0]
    if 'support' in rows[target] and rows[target]['support'] is None:
        # A task with no source constraint can use the workspace plane as a metric datum only.
        return {**frame, 'source': 'unconstrained_pickup', 'status': 'unspecified', 'request_hash': request,
                'target_id': identifier, 'target_group': target, 'source_id': None, 'relation': None}
    link = rows[target].get('support') or {}
    other = link.get('group')
    support = ids.get(other)
    kind = entities.get(support, {}).get('kind')
    relation = link.get('relation')
    if (not support or support == identifier or list(ids.values()).count(support) != 1
            or entities.get(support, {}).get('status', 'active') != 'active'
            or (kind != 'table' and support not in accepted)
            or kind not in {'bin', 'table', 'object'} or relation != ('in' if kind == 'bin' else 'on')):
        unknown('support_group_unconfirmed')
    proof = {**frame, 'source': 'responses_visual_support', 'request_hash': request,
             'target_id': identifier, 'target_group': target, 'support_group': other,
             'source_id': support, 'support_entity_id': support, 'source_kind': kind,
             'relation': relation, 'requested_source_id': support, 'status': 'yes'}
    return {**proof, 'measurement_digest': digest(proof)}


def source_region_evidence(observation, identifier, expected, support_id):
    from ..perception.geometry.measured_regions import region_contains_xy
    from ..perception.geometry.table_region import measured_table_region
    from ..perception.geometry.measured_regions import measured_object_region

    objects = {o['id']: o for o in observation.get('objects', ())}
    region = objects.get(expected)
    if region is None:
        try:
            if expected.startswith('table-region:'):
                region = measured_table_region(observation, expected.removeprefix('table-region:'))
            elif expected.startswith('surface-region:'):
                region = measured_object_region(observation, expected.removeprefix('surface-region:'))
        except (KeyError, ValueError):
            return None
    reference = (region or {}).get('placement_reference', {})
    if not reference.get('support_entity_id'):
        return None
    if reference['support_entity_id'] != support_id:
        return False
    polygon = reference.get('region_polygon_world_xy_m')
    points = np.asarray(objects.get(identifier, {}).get('points_world_m', []))
    if polygon is None or points.ndim != 2 or points.shape[1] != 3 or not len(points):
        return None
    fraction = region_contains_xy(points[:, :2], polygon).mean()
    if fraction == 0:
        return False
    if reference.get('named_position'):
        # The named patch accepts material touching or occupying it, as on the preceding landing.
        return True
    return True if fraction >= .5 else None


def bound_target_selectors(context, identifier):
    refs = context.get('grounded_refs', {})
    plan = context.get('initial_plan')
    if not plan:
        return []
    return [s for s in plan.task_selectors if s.selection.role == 'target' and
            (refs.get(s.ref) == identifier or isinstance(refs.get(s.ref), list) and identifier in refs[s.ref])]


def task_source_proofs(context, identifier, task, entities, *, observed=None, initial_selection=True):
    """Compare the current visual relation to typed selectors. Only explicit regions require XY."""
    observation = context['observation']
    if observed is None:
        observed = visual_support(observation, identifier, entities)
    refs = context.get('grounded_refs', {})
    checked = {}

    def check(expected, relation=None):
        support = expected
        if expected not in entities:
            region = next((o for o in observation['objects'] if o['id'] == expected), {})
            support = region.get('placement_reference', {}).get('support_entity_id')
            if not support and isinstance(expected, str) and expected.startswith(('table-region:', 'surface-region:')):
                support = expected.split(':', 1)[1]
        if relation is None:
            relation = 'in' if entities.get(support, {}).get('kind') == 'bin' else 'on'
        key = (expected, relation)
        if key not in checked:
            status = 'unknown'
            if support in entities and observed['source_id']:
                status = 'yes' if (support, relation) == (observed['source_id'], observed['relation']) else 'no'
            if expected != support and status == 'yes':
                contained = source_region_evidence(observation, identifier, expected, support)
                status = 'unknown' if contained is None else ('yes' if contained else 'no')
            checked[key] = {**observed, 'requested_source_id': expected, 'requested_relation': relation,
                            'status': status}
        return checked[key]['status']

    def evaluate(predicate):
        if predicate.op in ('inside', 'on'):
            return check(refs.get(predicate.ref), 'in' if predicate.op == 'inside' else 'on')
        if predicate.op not in ('and', 'or', 'not'):
            return None  # The selected role already owns its appearance, direction and history.
        terms = [evaluate(term) for term in predicate.terms]
        if not any(terms):
            return None
        if predicate.op == 'not':
            return {'yes': 'no', 'no': 'yes', 'unknown': 'unknown'}[terms[0]]
        if predicate.op == 'and':
            return 'no' if 'no' in terms else ('unknown' if 'unknown' in terms else 'yes')
        return 'yes' if 'yes' in terms else ('unknown' if None in terms or 'unknown' in terms else 'no')

    selectors = bound_target_selectors(context, identifier) if initial_selection else ()
    statuses = [evaluate(s.selection.predicate) for s in selectors
                if observation_times(s.selection.predicate) == {'current'}]
    # Multiple target selectors can describe different alternatives for the same input.
    selected_status = 'yes' if not statuses or 'yes' in statuses or None in statuses else (
        'unknown' if 'unknown' in statuses else 'no')
    expected = task.source_ref if task else None
    source_status = 'yes'
    if expected:
        applicable = [p for (ref, _), p in checked.items() if ref == expected]
        if len(applicable) == 1:
            source_status = applicable[0]['status']
        else:
            source_status = check(expected)
    status = 'no' if 'no' in (selected_status, source_status) else (
        'unknown' if 'unknown' in (selected_status, source_status) else 'yes')
    if not observed['source_id'] and (checked or expected):
        status = 'unknown'
    return status, list(checked.values())


def recovery_table_observation(observation, identifier):
    """Measure current support for recovery without comparing it to the parent map."""
    from ..perception.geometry.surfaces import fit_objects_table
    from ..perception.errors import PerceptionError
    from ..perception.geometry.support_geometry import current_table_surface
    from ..perception.instances.image_masks import mask_box

    tables = observation.get('demo_tables', {}).get('tables', {})
    prior = tables.get(identifier)
    if not prior or current_table_surface(observation, identifier):
        return observation
    frame, generation = observation['observation_id'], observation['generation']
    entity = observation.get('scene_entities', {}).get(identifier, {})
    if prior.get('measurement_generation') != generation or entity.get('reference_observation_id') != frame:
        return observation
    camera = '3'
    view = observation.get('views', {}).get(camera, {})
    masks = view.get('identity_masks', {})
    mask, robot = masks.get(identifier), view.get('robot_mask')
    if (view.get('frame_id') != frame or view.get('robot_generation') != generation
            or mask is None or robot is None or not np.any(mask)):
        return observation
    excluded = ~np.asarray(mask, dtype=bool) | np.asarray(robot, dtype=bool)
    for other, pixels in masks.items():
        if other != identifier:
            excluded |= pixels
    try:
        fresh = fit_objects_table(view, mask_box(mask), excluded)
    except (KeyError, ValueError, PerceptionError):
        return observation
    fresh.update(measurement_observation_id=frame, measurement_generation=generation, surface_height_camera_id=camera)
    return {**observation, 'demo_tables': {**observation['demo_tables'], 'tables': {**tables, identifier: fresh}}}


def check_task_source(controller, context, identifier, task, entities):
    observation = context['observation']
    if any(observation.get(k) != context['latest_capture'].get(k) for k in ('observation_id', 'generation')):
        raise DiagnosticError('observed_support_current_geometry_required', {'status': 'unknown', 'target_id': identifier})
    record = controller.task_progress.records.get(identifier)
    observed = visual_support(observation, identifier, entities)
    task1 = (controller.state.get('active_policy_node') or {}).get('template_id') == 'task1'
    if task1 and (entities[identifier].get('color') != 'pink' or not task or not task.source_ref
                 or entities.get(task.source_ref, {}).get('kind') != 'bin'):
        raise DiagnosticError('task1_scope_mismatch', observed)
    recovery = context.get('recovery_pickup_id') == identifier
    initial_selection = not record or not (record.get('transfers') or record.get('input_entity_id'))
    if (initial_selection and task and 'vla_unpack' in task.processing and not task.work_area_ref):
        if not observed['source_id']:
            raise DiagnosticError('observed_support_unknown', observed)
        if observed['source_kind'] != 'table' or observed['relation'] != 'on':
            raise DiagnosticError('unpack_input_not_on_table', observed)
    if recovery:
        if not observed['source_id']:
            raise DiagnosticError('observed_support_unknown', observed)
        identity = context.get('recovery_identity') or {}
        if (not record or identifier != controller.task_progress.current_id or identity.get('confirmed') is not True
                or any(identity.get(k) != observed[k] for k in ('observation_id', 'generation', 'target_id', 'request_hash'))):
            raise DiagnosticError('recovery_target_not_identified', {'target_id': identifier})
    earlier_pickup = any(p['entity_id'] == identifier for stage in controller.task_progress.phase_history
                         for p in stage['placements'])
    if not recovery and initial_selection and not earlier_pickup:
        for selector in bound_target_selectors(context, identifier):
            predicate = selector.selection.predicate
            if observation_times(predicate) == {'current'}:
                continue
            check = check_selection(controller.memory.history, predicate, identifier, context['grounded_refs'],
                                    context['initial_capture']['observation_id'], observation['observation_id'])
            controller.emit('selection_evidence', '取件前核对指定时刻的关系', check)
            if check['value'] is not True:
                raise DiagnosticError('historical_selection_unknown' if check['value'] is None else
                                      'historical_selection_conflict', check)
    if not recovery and task and task.pickup_event:
        request = task.pickup_event
        match = controller.memory.history.action_event(request.kind, request.ordinal, reference=request.reference_ref)
        proof = {'request': request.model_dump(), 'match': match, 'target_id': identifier}
        controller.emit('selection_evidence', '按动作顺序核对取件身份', proof)
        if not match or match['entity_id'] != identifier:
            raise DiagnosticError('pickup_event_unknown' if not match else 'pickup_event_conflict', proof)
        record['pending_pickup_event'] = proof
    # Recheck the current support on every pickup. The initial selector applies only at first selection.
    if not task1 and (recovery or (not initial_selection and (
            task is None or task is not controller.active_object_task or identifier not in task.target_refs))):
        task = None
    expected = task.source_ref if task else None
    status, proofs = task_source_proofs(context, identifier, task, entities, observed=observed,
                                        initial_selection=initial_selection and not recovery and not earlier_pickup)
    primary = next((p for p in proofs if p['requested_source_id'] == expected and p['status'] == 'yes'), observed)
    evidence = {**deepcopy(primary), 'status': status, 'task_source_ref': expected, 'tested_relations': proofs}
    if status != 'yes':
        controller.state['facts'].update(target_selected=False, source_support_current=False,
                                         grasp_candidates_generated=False, grasps_ready=False, grasp_plan_ready=False)
        raise DiagnosticError('task_source_conflict' if status == 'no' else 'observed_support_unknown',
                              {**evidence, 'visual_status': status, 'status': 'unknown'})

    if task1:
        from ..perception.geometry.observation_geometry import observed_object

        selection = observed_object(observation, identifier)['measurement_camera_selection']
        if selection['selected_camera_id'] != '2':
            raise DiagnosticError('grasp_view_has_insufficient_mask_points', {
                'target_id': identifier, 'status': 'unknown', 'observation_id': observation['observation_id'],
                'required_camera_id': '2', 'camera_selection': selection,
                'message': 'task1 取件只能使用左腕相机 2 测得的粉件几何。'})
    if recovery and primary.get('source_kind') == 'table':
        fresh = recovery_table_observation(observation, primary['source_id'])
        if fresh is not observation:
            controller.record_object_observation(context, fresh)
            for key in ('observation', 'scene_observation', 'objects_observation'):
                snapshot = context.get(key) or {}
                if all(snapshot.get(k) == observation[k] for k in ('observation_id', 'generation')):
                    snapshot['demo_tables'] = deepcopy(fresh['demo_tables'])
    if record is None or not primary['source_id']:
        return primary
    if recovery:
        # Recovery can start on another support. The original pickup receipt remains immutable.
        record['recovery_pickup_source'] = deepcopy(primary)
        return primary
    if initial_selection:
        initial = record.setdefault('initial_source', {})
        if initial.get('task_source_evidence') != evidence:
            initial.update(measurement_observation_id=evidence['observation_id'], task_source_evidence=evidence)
            controller.task_progress.ledger_revision += 1
    if expected:
        if primary['requested_source_id'] != expected:
            raise DiagnosticError('pickup_source_receipt_unavailable', evidence)
        receipt = {key: primary[key] for key in ('target_id', 'requested_source_id', 'source_id', 'relation',
                                                 'observation_id', 'generation', 'measurement_digest')}
        receipt['transfer_index'] = len(record.get('transfers', ()))
        if record.get('pending_pickup_source') != receipt:
            record['pending_pickup_source'] = receipt
            controller.task_progress.ledger_revision += 1
    return primary
