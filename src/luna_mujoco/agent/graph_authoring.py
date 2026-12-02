"""Expand explicitly authored route groups into the runtime's ordinary edges."""
import json
from copy import deepcopy
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from ..core.graph import Edge, Identifier, StrictModel


class TransferRoot(StrictModel):
    template: Literal['transfer_once', 'transfer_each']
    target_id: str
    destination_id: str
    destination_kind: Literal['container', 'support_region']
    release_mode: Literal['container_release', 'surface_setdown']


def expand_transfer_root(graph, task):
    """Expand an explicitly chosen transfer topology, then use normal graph validation."""
    if 'template' not in graph:
        return graph
    choice = TransferRoot.model_validate(graph)
    if (task.get('processing') or task.get('work_area_ref') or task.get('allowed_intermediate_refs')
            or task.get('completion_pose') not in (None, 'observation') or choice.destination_id != task.get('destination_ref')):
        raise ValueError('transfer_root_does_not_cover_task')
    if (choice.destination_kind == 'container') != (choice.release_mode == 'container_release'):
        raise ValueError('transfer_root_destination_release_mismatch')
    if choice.release_mode == 'container_release' and task.get('visual_completion_conditions'):
        raise ValueError('container_transfer_root_cannot_add_visual_completion')
    if choice.template == 'transfer_once':
        if task.get('scope') != 'ids' or list(task.get('target_refs', ())) != [choice.target_id]:
            raise ValueError('transfer_root_requires_single_bound_target')
    elif task.get('scope') not in {'all', 'count'} or choice.target_id != '$selected':
        raise ValueError('transfer_root_requires_collection')
    path = Path(__file__).resolve().parents[3] / 'resources/policy/transfer_roots.json'
    root = json.loads(path.read_text(encoding='utf-8'))[choice.template]
    for scope in root['subgraphs']:
        if scope['template'] == 'single_arm_transfer_v1':
            scope['arguments'] = choice.model_dump(exclude={'template'})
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
