"""Bind compiled task references to separately registered permanent instances."""
from copy import deepcopy

from ..orchestration.schema import TaskSpec, object_task_specs
from ..task_graph.graph import SKILL_ENTITY_FIELDS, TASK_REFERENCE_FIELDS
from ..robot.errors import DiagnosticError


def bind_conditions(task, bind):
    """Use the same physical IDs at initial grounding and on entering an owned subgraph."""
    for request in task.get('placement_pose_requests', ()):
        request['destination_ref'] = bind(request['destination_ref'])
    for condition in task.get('placement_conditions', ()):
        condition['reference_ref'] = bind(condition['reference_ref'])
    event = task.get('pickup_event')
    if event and event.get('reference_ref'):
        event['reference_ref'] = bind(event['reference_ref'])


def bind_compiled_task(plan, registration, memory_entities):
    """Bind explicit task references without changing graph topology or object memory."""
    update = registration
    identifiers, proposed = update['identifiers'], update['entities']
    unresolved_refs = {row['proposal']['ref'] for row in update['unresolved_proposals']}

    def bind_literals(value):
        if isinstance(value, str):
            if value in unresolved_refs:
                raise DiagnosticError('task_reference_unconfirmed', {
                    'reference': value, 'unresolved_proposals': update['unresolved_proposals']})
            return identifiers.get(value, value)
        if isinstance(value, (tuple, list)):
            result = []
            for item in value:
                bound = bind_literals(item)
                result.extend(bound if isinstance(bound, list) else [bound])
            return result
        return value

    entities = deepcopy(proposed)
    target_ids = bind_literals([ref for ref in plan.task.target_refs
                               if plan.task.scope == 'ids' or ref in identifiers])
    task_data = plan.task.model_dump(mode='json')
    task_data['target_refs'] = target_ids
    for name in ('source_ref', 'destination_ref', 'work_area_ref', 'allowed_intermediate_refs'):
        task_data[name] = bind_literals(task_data[name])
    bind_conditions(task_data, bind_literals)
    for step in task_data['then_transfers']:
        for field in ('target', 'source_ref', 'destination_ref'):
            value = step[field]
            if isinstance(value, str):
                resolved = bind_literals(value)
                if not isinstance(resolved, str) or (value.startswith('s') and value[1:].isdigit() and resolved == value):
                    raise DiagnosticError('transfer_reference_unconfirmed', {'reference': value})
                step[field] = resolved
        bind_conditions(step, bind_literals)
    task = TaskSpec.model_validate(task_data)

    graph = plan.graph.model_dump(mode='json')

    def bind_nodes(nodes):
        for node in nodes:
            if node['type'] == 'skill':
                arguments = node['arguments']
                for field in SKILL_ENTITY_FIELDS:
                    if field in arguments:
                        arguments[field] = bind_literals(arguments[field])
    bind_nodes(graph['nodes'])
    for subgraph in graph['subgraphs']:
        if subgraph['task'] is not None:
            subgraph['input_id'] = bind_literals(subgraph['input_id'])
            bind_conditions(subgraph['task'], bind_literals)
            for field in TASK_REFERENCE_FIELDS:
                subgraph['task'][field] = bind_literals(subgraph['task'][field])
        bind_nodes(subgraph['nodes'])
    task_data = task.model_dump(mode='json')
    support_ref = plan.task.work_area_ref or plan.task.destination_ref
    proposals = {entity.ref: entity for entity in plan.task_selectors}
    if support_ref not in proposals or proposals[support_ref].kind != 'table':
        support_ref = next((ref for ref in (*plan.support_table_refs, plan.task.source_ref)
                            if ref in identifiers and ref in proposals and proposals[ref].kind == 'table'), None)
    objects = {'source_id': task.source_ref, 'support_id': identifiers.get(support_ref),
                 'entity_ref_bindings': identifiers,
                 'destination_id': task.destination_ref, 'work_area_id': task.work_area_ref,
                 'object_tasks': {key: value.model_dump(mode='json')
                                  for key, value in object_task_specs(graph).items()}}
    return {'entities': entities, 'task_spec': task_data, 'policy_graph': graph,
            'task_bindings': objects, 'unresolved_proposals': deepcopy(update['unresolved_proposals'])}
