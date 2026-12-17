"""Expand explicitly authored route groups into the runtime's ordinary edges."""
from ..paths import PROJECT_ROOT
from ..workcell.named_positions import IN_BOX, TABLE_POSITION, pink_box_demo
import json
from copy import deepcopy
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from ..task_graph.graph import Edge, Identifier, StrictModel


# Both the model and root expander use the same task dimensions.
DELIVERY_ROOTS = {
    'transfer_once': {'scope': ['ids'], 'processing': []},
    'transfer_each': {'scope': ['all', 'count'], 'processing': []},
    'unpack_once': {'scope': ['ids'], 'processing': ['vla_unpack']},
    'unpack_each': {'scope': ['all', 'count'], 'processing': ['vla_unpack']},
}


class TransferRoot(StrictModel):
    template: Literal['transfer_once', 'transfer_each', 'unpack_once', 'unpack_each']
    target_id: str
    destination_id: str
    destination_kind: Literal['container', 'support_region']
    release_mode: Literal['container_release', 'surface_setdown']


def destination_arguments(goal):
    box = goal['placement_position'] == IN_BOX
    return {'destination_id': goal['destination_ref'], 'destination_kind': 'container' if box else 'support_region',
            'release_mode': 'container_release' if box else 'surface_setdown'}


def insert_steps(root, incoming, steps):
    """Splice skill or template calls into one declared success/empty route."""
    index = next(i for i, node in enumerate(root['nodes']) if node['id'] == incoming['target'])
    for call in steps:
        name = call['id']
        if 'template' in call:
            scope_id = name + '_scope'
            root['subgraphs'].append({**call, 'id': scope_id})
            node = {'type': 'subgraph', 'id': name, 'subgraph_id': scope_id}
        else:
            node = {'type': 'skill', **call}
        root['nodes'].insert(index, node)
        outgoing = {'sources': [name], 'outcomes': ['success'], 'target': incoming['target'],
                    'max_traversals': incoming['max_traversals']}
        incoming['target'] = name
        root['edges'].append(outgoing)
        incoming = outgoing
        index += 1


def expand_transfer_root(graph, task, *, selectors, initial_facts=None):
    """Expand an explicitly chosen transfer topology, then use normal graph validation."""
    # The standalone demonstration owns its transfer and physical acceptance, even for an explicit graph.
    demo = pink_box_demo(task, selectors)
    sequence = task.get('then_transfers', ())
    if sequence and (demo or graph != {'template': 'from_task'}):
        raise ValueError('sequence_requires_compiled_transfers')
    if demo:
        once = task['scope'] == 'ids'
        if task.get('visual_completion_conditions') or (once and len(task['target_refs']) != 1):
            raise ValueError('pink_demo_source_or_scope_mismatch')
        choice = TransferRoot(template='transfer_once' if once else 'transfer_each',
            target_id=task['target_refs'][0] if once else '$selected', destination_id=TABLE_POSITION,
            destination_kind='support_region', release_mode='surface_setdown')
    elif graph == {'template': 'from_task'}:
        once = task['scope'] == 'ids'
        if not task.get('destination_ref') or not task.get('target_refs') or task.get('visual_completion_conditions'):
            raise ValueError('transfer_root_requires_delivery')
        choice = TransferRoot(template='transfer_once' if once else 'transfer_each',
            target_id=task['target_refs'][0] if once else '$selected', **destination_arguments(task))
    elif 'template' in graph:
        choice = TransferRoot.model_validate(graph)
    else:
        return graph
    rule = DELIVERY_ROOTS[choice.template]
    unpack = bool(rule['processing'])
    once = rule['scope'] == ['ids']
    if task.get('scope') not in rule['scope'] or list(task.get('processing', ())) != rule['processing']:
        raise ValueError('transfer_root_does_not_cover_task')
    if unpack and set(task.get('allowed_intermediate_refs', ())) - {task.get('work_area_ref')}:
        raise ValueError('unpack_root_requires_declared_processing_and_optional_input_transfer')
    if ((not unpack and (task.get('work_area_ref') or task.get('allowed_intermediate_refs')))
            or task.get('completion_pose') not in (None, 'observation') or choice.destination_id != task.get('destination_ref')):
        raise ValueError('transfer_root_does_not_cover_task')
    if (choice.destination_kind == 'container') != (choice.release_mode == 'container_release'):
        raise ValueError('transfer_root_destination_release_mismatch')
    if once:
        if list(task.get('target_refs', ())) != [choice.target_id]:
            raise ValueError('transfer_root_requires_single_bound_target')
    elif choice.target_id != '$selected':
        raise ValueError('transfer_root_requires_collection')
    path = PROJECT_ROOT / 'config/task-graphs/transfer_roots.json'
    template = 'transfer_once' if once else 'transfer_each'
    if task.get('scope') == 'count' and task.get('quantity') == 1:
        template = 'transfer_one_from_collection'
    root = json.loads(path.read_text(encoding='utf-8'))[template]
    delivery = next(scope for scope in root['subgraphs'] if not scope['arguments']
                    and scope['template'] in {'single_arm_transfer_v1', 'transfer_from_observation_v1'})
    delivery['arguments'] = choice.model_dump(exclude={'template'})
    pose_ready = (initial_facts or {}).get('observation_pose_ready') is True
    direct_unpack = unpack and not task.get('work_area_ref')
    ground_edge = next(edge for edge in root['edges'] if edge['sources'] == ['ground'])
    if demo and not pose_ready:
        insert_steps(root, ground_edge, [
            {'id': 'current_map', 'template': 'observe_map_v1', 'arguments': {}},
            {'id': 'input_view', 'skill': 'move_to_observe', 'arguments': {}}])
    elif template == 'transfer_one_from_collection' and not unpack and not pose_ready:
        # A single-transfer capture with no selected item cannot fulfil a positive count.
        empty = next(edge for edge in root['edges'] if edge['sources'] == ['select'] and edge['outcomes'] == ['empty'])
        empty['target'] = root['on_failure']['target']
    elif not once and not pose_ready and task.get('completion_pose') == 'observation':
        # A visible first item can proceed here. Only an empty first selection needs an
        # observation-pose census before accepting the empty route to completion.
        first = next(edge for edge in root['edges'] if edge['sources'] == ['survey'])
        selected = next(edge for edge in root['edges'] if edge['sources'] == ['select'] and edge['outcomes'] == ['success'])
        root['nodes'].append({'type': 'skill', 'id': 'initial_select', 'skill': 'select_target', 'arguments': {}})
        first['target'] = 'initial_select'
        root['edges'].append({**selected, 'sources': ['initial_select'], 'max_traversals': 1})
        empty = {'sources': ['initial_select'], 'outcomes': ['empty'], 'target': 'select', 'max_traversals': 1}
        root['edges'].append(empty)
        insert_steps(root, empty, [
            {'id': 'empty_view', 'skill': 'move_to_observe', 'arguments': {}},
            {'id': 'empty_survey', 'template': 'observe_map_v1', 'arguments': {}}])

    if sequence:
        # Only a verified phase can produce a new $selected. The empty-source route
        # also enters the guard, so an empty inventory cannot satisfy an event.
        finish = next(n['id'] for n in root['nodes'] if n.get('skill') == 'verify_task_completion')
        incoming = [edge for edge in root['edges'] if edge['target'] == finish]
        steps = []
        for phase, goal in enumerate(sequence, 2):
            steps.extend([
                {'id': f'bind_phase_{phase}', 'skill': 'bind_next_transfer', 'arguments': {'phase': phase}},
                {'id': f'transfer_{phase}', 'template': 'single_arm_transfer_v1',
                 'arguments': {'target_id': '$selected', **destination_arguments(goal)}},
                {'id': f'confirm_{phase}', 'skill': 'verify_placement', 'arguments': {}}])
        insert_steps(root, incoming[0], steps)
        for edge in incoming[1:]:
            edge['target'] = steps[0]['id']

    # The demo already returns after every release, including the last one.
    if not demo and task.get('completion_pose') == 'observation':
        # Verify the ledger and any missing visual facts before the final arm-only return.
        terminal = next(edge for edge in root['edges'] if edge['target'] == 'done')
        insert_steps(root, terminal, [{'id': 'final_view', 'template': 'return_observe_v1', 'arguments': {}}])

    if demo:
        # Collections already have the selection frame. A named item still needs its first measurement.
        if once:
            pickup = next(edge for edge in root['edges'] if edge['target'] == 'transfer')
            insert_steps(root, pickup, [{'id': 'pickup_view', 'skill': 'observe_scene',
                                              'arguments': {'capture_mode': 'reuse_current'}}])
        call = next(n for n in root['nodes'] if n.get('subgraph_id') == delivery['id'])
        call['subgraph_id'] = 'demo'
        delivery.update(id='demo', template='demo', arguments={'target_id': choice.target_id})
        # The root only needs the census and the task ledger after this delivery.
        review = next(edge for edge in root['edges'] if edge['sources'] == ['placement_review'])
        next(edge for edge in root['edges'] if edge['target'] == 'placement_review')['target'] = review['target']
        root['edges'].remove(review)
        root['nodes'] = [node for node in root['nodes'] if node['id'] != 'placement_review']
    if not unpack:
        return root

    root['id'] = choice.template
    delivery.update(template='single_arm_transfer_v1', arguments={**delivery['arguments'], 'target_id': '$product'})
    steps = []
    if once:
        steps.append({'id': 'survey', 'template': 'observe_map_v1', 'arguments': {}})
    if direct_unpack:
        steps.append({'id': 'input', 'skill': 'identify_target', 'arguments': {'target_id': choice.target_id}})
    else:
        steps.append({'id': 'stage', 'template': 'transfer_from_observation_v1', 'arguments': {
            'target_id': choice.target_id, 'destination_id': '$work_area',
            'destination_kind': 'support_region', 'release_mode': 'surface_setdown'}})
    steps.append({'id': 'unpack', 'template': 'unpack_v1',
                  'arguments': {'input_mode': 'observed' if direct_unpack else 'released'}})
    delivery_node = next(node['id'] for node in root['nodes'] if node.get('subgraph_id') == delivery['id'])
    # All selection routes to this delivery share its one input-processing chain.
    incoming = [edge for edge in root['edges'] if edge['target'] == delivery_node]
    loop = max(incoming, key=lambda edge: edge['max_traversals'])
    insert_steps(root, loop, steps)
    for edge in incoming:
        edge['target'] = steps[0]['id']
    return root


class RouteGroup(StrictModel):
    sources: tuple[Identifier, ...] = Field(min_length=1, max_length=512,
        description='Exact local source node IDs sharing the same declared routing and traversal limit.')
    outcomes: tuple[str, ...] = Field(min_length=1, max_length=64,
        description='Each listed SOURCE outcome routes to target for EVERY listed source. '
                    'Group failure and unknown only when both use the same terminal error node. '
                    'Each source/outcome pair must be declared exactly once.')
    target: Identifier
    max_traversals: int = Field(ge=1, strict=True,
        description='Independent finite limit on EACH expanded source/outcome edge within one scope invocation.')

    @model_validator(mode='after')
    def distinct_members(self):
        if (len(set(self.sources)) != len(self.sources) or len(set(self.outcomes)) != len(self.outcomes)
                or any(not outcome.strip() for outcome in self.outcomes)):
            raise ValueError('route_group_requires_distinct_sources_and_outcomes')
        return self


class ScopeFailureRoute(StrictModel):
    target: Identifier
    max_traversals: int = Field(ge=1, strict=True)


def expand_scope_routes(scope, *, catalog=None):
    """Compile route declarations and retain already-expanded edges in revision bases."""
    if not isinstance(scope, dict) or not isinstance(scope.get('edges', []), list):
        raise ValueError('graph_route_invalid:scope_requires_object_and_edge_array')  # noqa: TRY004 - authoring validation
    result = deepcopy(scope)
    defaults = {outcome: result.pop('on_' + outcome, None) for outcome in ('failure', 'unknown')}
    edges = []
    for index, declaration in enumerate(scope.get('edges', [])):
        try:
            if not isinstance(declaration, dict):
                raise ValueError('route_requires_object')  # noqa: TRY004 - authoring validation
            if 'sources' in declaration or 'outcomes' in declaration:
                group = RouteGroup.model_validate(declaration)
                if len(edges) + len(group.sources) * len(group.outcomes) > 1536:
                    raise ValueError('expanded_edge_limit_exceeded')
                for source_index, source in enumerate(group.sources):
                    for outcome_index, outcome in enumerate(group.outcomes):
                        edges.append(Edge(id=f'route_{index}_{source_index}_{outcome_index}', source=source,
                            on=outcome, target=group.target, max_traversals=group.max_traversals).model_dump(mode='json'))
            else:
                edges.append(Edge.model_validate(declaration).model_dump(mode='json'))
        except (ValidationError, ValueError, TypeError) as error:
            raise ValueError(f'graph_route_invalid:{scope.get("id")}:{index}:{error}') from None
    unique = {}
    for edge in edges:
        key = (edge['source'], edge['on'], edge['target'], edge['max_traversals'])
        unique.setdefault(key, edge)
    edges = list(unique.values())
    explicit = {(edge['source'], edge['on']) for edge in edges}
    for outcome, declaration in defaults.items():
        if declaration is None:
            continue
        try:
            route = ScopeFailureRoute.model_validate(declaration)
        except ValidationError as error:
            raise ValueError(f'graph_route_invalid:{scope.get("id")}:on_{outcome}:{error}') from None
        if route.target not in {node.get('id') for node in scope.get('nodes', [])}:
            raise ValueError(f'graph_route_invalid:{scope.get("id")}:on_{outcome}:unknown_target={route.target}')
        for index, node in enumerate(scope.get('nodes', [])):
            if node.get('type') not in {'skill', 'subgraph'} or (node['id'], outcome) in explicit:
                continue
            outcomes = (catalog or {}).get(node.get('skill'), {}).get('outcomes', ['success', 'failure', 'unknown'])
            if outcome in outcomes:
                edges.append(Edge(id=f'default_{outcome}_{index}', source=node['id'], on=outcome,
                    target=route.target, max_traversals=route.max_traversals).model_dump(mode='json'))
    result['edges'] = edges
    return result


def expand_subgraph_routes(scopes, *, catalog=None, single_transfer=False):
    """Collapse identical repeated definitions while preserving conflicting bodies."""
    if not isinstance(scopes, list):
        raise ValueError('graph_route_invalid:subgraphs_requires_array')  # noqa: TRY004 - authoring validation
    from .subgraph_library import expand_templates

    definitions = {}
    for scope in expand_templates(scopes, catalog=catalog, single_transfer=single_transfer):
        expanded = expand_scope_routes(scope, catalog=catalog)
        signature = json.dumps(expanded, sort_keys=True, separators=(',', ':'), allow_nan=False)
        definitions.setdefault(signature, expanded)
    return list(definitions.values())


def expand_graph_routes(graph, *, catalog=None, single_transfer=False):
    result = expand_scope_routes(graph, catalog=catalog)
    result['subgraphs'] = expand_subgraph_routes(graph.get('subgraphs', []), catalog=catalog, single_transfer=single_transfer)
    return result
