"""Bind task-source constraints to registered, current RGBD measurements."""
from copy import deepcopy

import numpy as np

from ..support_geometry import measured_relation

def source_region_evidence(observation, identifier, expected, support_id):
    from ..placement import region_contains_xy
    from ..robot_skills.placement_region import measured_table_region
    from ..robot_skills.placement_zone import measured_object_region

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


def task_source_proofs(context, identifier, task, entities, *, initial_selection=True):
    """Evaluate the bound physical references without assigning any instance ID."""
    observation = context['observation']
    if any(observation.get(k) != context['latest_capture'].get(k) for k in ('observation_id', 'generation')):
        from .diagnostics import DiagnosticError
        raise DiagnosticError('observed_support_current_geometry_required', {'status': 'unknown', 'target_id': identifier})
    refs = context.get('grounded_refs', {})
    measured = {}
    def measure(expected, relation=None):
        support = expected
        if expected not in entities:
            region = next((o for o in observation['objects'] if o['id'] == expected), {})
            support = region.get('placement_reference', {}).get('support_entity_id')
            if not support and isinstance(expected, str) and expected.startswith(('table-region:', 'surface-region:')):
                support = expected.split(':', 1)[1]
        if relation is None:
            relation = 'in' if entities.get(support, {}).get('kind') == 'bin' else 'on'
        key = (expected, relation)
        if key not in measured:
            proof = measured_relation(observation, identifier, support, relation)
            status = proof['status']
            if expected != support and status == 'yes':
                contained = source_region_evidence(observation, identifier, expected, support)
                status = 'unknown' if contained is None else ('yes' if contained else 'no')
            measured[key] = {**proof, 'requested_source_id': expected, 'source_id': support,
                             'source_kind': entities.get(support, {}).get('kind'), 'status': status}
        return measured[key]['status']

    def evaluate(predicate):
        if predicate.op in ('inside', 'on'):
            return measure(refs.get(predicate.ref), 'in' if predicate.op == 'inside' else 'on')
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
    statuses = [evaluate(s.selection.predicate) for s in selectors]
    # Multiple target selectors can describe different alternatives for the same input.
    selected_status = 'yes' if not statuses or 'yes' in statuses or None in statuses else (
        'unknown' if 'unknown' in statuses else 'no')
    expected = task.source_ref if task else None
    source_status = 'yes'
    if expected:
        applicable = [p for (ref, _), p in measured.items() if ref == expected]
        if len(applicable) == 1:
            source_status = applicable[0]['status']
        else:
            source_status = measure(expected)
    status = 'no' if 'no' in (selected_status, source_status) else (
        'unknown' if 'unknown' in (selected_status, source_status) else 'yes')
    return status, list(measured.values())


def check_task_source(controller, context, identifier, task, entities):
    from .diagnostics import DiagnosticError

    record = controller.task_progress.records.get(identifier)
    initial_selection = not record or not (record.get('transfers') or record.get('input_entity_id'))
    # The original selector is time-bound. An explicitly scoped pickup may impose a new source.
    if not initial_selection and (
            task is None or task is not controller.active_object_task or not task.source_ref or identifier not in task.target_refs):
        return None
    status, proofs = task_source_proofs(context, identifier, task, entities, initial_selection=initial_selection)
    if not proofs:
        return None
    expected = task.source_ref if task else None
    primary = next((p for p in proofs if p['requested_source_id'] == expected),
                   next((p for p in proofs if p['status'] == 'yes'), proofs[0]))
    evidence = {**deepcopy(primary), 'status': status, 'task_source_ref': expected, 'tested_relations': proofs}
    if primary['status'] != 'yes':
        evidence['source_id'] = None
    if initial_selection and record is not None:
        initial = record.setdefault('initial_source', {})
        if initial.get('task_source_evidence') != evidence:
            initial.update(measurement_observation_id=evidence['observation_id'], task_source_evidence=evidence)
            controller.task_progress.ledger_revision += 1
    if status != 'yes':
        controller.state['facts'].update(target_selected=False, source_support_current=False, grasp_candidates_generated=False, grasps_ready=False, plan_ready=False)
        raise DiagnosticError('task_source_conflict' if status == 'no' else 'observed_support_unknown',
                              {**evidence, 'measured_status': status, 'status': 'unknown'})
    if record is not None and expected:
        # Keep only a pointer to the measured source of this particular pickup.
        if not (primary['status'] == 'yes' and primary['requested_source_id'] == expected
                and primary.get('measurement_digest') and primary.get('target_id') == identifier):
            raise DiagnosticError('pickup_source_receipt_unavailable', evidence)
        receipt = {key: primary[key] for key in ('target_id', 'requested_source_id', 'source_id', 'relation',
                                                 'observation_id', 'generation', 'measurement_digest')}
        receipt['transfer_index'] = len(record.get('transfers', ()))
        if record.get('pending_pickup_source') != receipt:
            record['pending_pickup_source'] = receipt
            controller.task_progress.ledger_revision += 1
    return primary if primary['status'] == 'yes' else None
