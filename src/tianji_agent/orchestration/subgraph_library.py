"""Expand reviewed, parameterized policy scopes before ordinary graph validation.

No runtime actions or model calls occur here. Expanded bodies remain ordinary
nodes and edges, including every action and finite traversal budget.
"""
from ..paths import PROJECT_ROOT
import hashlib
import json
from copy import deepcopy

from jsonschema import Draft202012Validator
from pydantic import Field

from ..task_graph.graph import StrictModel

LIBRARY_PATH = PROJECT_ROOT / 'config/task-graphs/subgraphs.json'


class TemplateDeclaration(StrictModel):
    id: str = Field(pattern=r'^[A-Za-z][A-Za-z0-9_-]{0,95}$')
    template: str
    arguments: dict


def _library():
    templates = json.loads(LIBRARY_PATH.read_text(encoding='utf-8'))['templates']
    # The fixed demo owns its original body. Resolve its two call sites before cataloging or expansion.
    demo = {node['id']: node for node in templates['demo']['body']['nodes']}
    demo['map_selected']['skill'] = 'global_map'
    demo['map_here']['skill'] = 'local_map'
    return templates


def library_catalog(catalog=None):
    """Publish interfaces and allowed skills; exclude unavailable capabilities."""
    templates = _library()
    for name, template in templates.items():
        if not template['call_when'].strip():
            raise ValueError('missing_subgraph_invocation_condition:' + name)
    fingerprint = hashlib.sha256(json.dumps(templates, sort_keys=True).encode()).hexdigest()

    def skills(name):
        template = templates[name]
        result = {node['skill'] for node in template['body']['nodes'] if node['type'] == 'skill'}
        for dependency in template['dependencies']:
            result |= skills(dependency['template'])
        return result

    def steps(template):
        dependencies = {row['id']: row['template'] for row in template['dependencies']}
        return [node['skill'] if node['type'] == 'skill' else dependencies[node['subgraph_id']]
                for node in template['body']['nodes'] if node['type'] in {'skill', 'subgraph'}]

    return {name: {key: deepcopy(template[key]) for key in (
                'call_when', 'description', 'arguments', 'requires', 'success', 'failure', 'unknown')}
            | {'steps': steps(template), 'allowed_skills': sorted(skills(name)),
               'fingerprint': fingerprint}
            for name, template in templates.items() if catalog is None or skills(name) <= catalog.keys()}


def template_schemas(catalog):
    return [{'type': 'object', 'properties': {
        'id': {'type': 'string', 'pattern': r'^[A-Za-z][A-Za-z0-9_-]{0,39}$'},
        'template': {'type': 'string', 'const': name},
        'arguments': deepcopy(template['arguments'])},
        'required': ['id', 'template', 'arguments'], 'additionalProperties': False}
        for name, template in library_catalog(catalog).items()]


def expand_templates(scopes, *, catalog=None, single_transfer=False):
    templates = _library()
    available = library_catalog(catalog)

    def instantiate(declaration):
        declaration = TemplateDeclaration.model_validate(declaration)
        if declaration.template not in available:
            raise ValueError('unknown_or_unavailable_subgraph_template:' + declaration.template)
        template = templates[declaration.template]
        errors = list(Draft202012Validator(template['arguments']).iter_errors(declaration.arguments))
        if errors:
            raise ValueError('invalid_subgraph_inputs:' + declaration.id + ':' + errors[0].message)
        arguments = declaration.arguments
        if (arguments.get('release_mode') == 'container_release'
                and arguments.get('destination_kind') != 'container'):
            raise ValueError('container_release_requires_container')

        def bind(value):
            if isinstance(value, dict):
                if set(value) == {'$parameter'}:
                    return deepcopy(arguments[value['$parameter']])
                return {key: bind(item) for key, item in value.items()}
            if isinstance(value, list):
                return [bind(item) for item in value]
            return value

        scope = bind(template['body'])
        dependencies = template['dependencies']
        if single_transfer and declaration.template == 'observe_map_v1':
            for node in scope['nodes']:
                if node.get('skill') == 'observe_scene':
                    node['arguments'] = {**node['arguments'], 'capture_mode': 'reuse_current'}
        prefix = declaration.id + '__'
        ids = {node['id']: prefix + node['id'] for node in scope['nodes']}
        dependency_ids = {row['id']: declaration.id + '_' + row['id'] for row in dependencies}
        scope['template_id'] = declaration.template
        scope['id'], scope['entry'] = declaration.id, ids[scope['entry']]
        for node in scope['nodes']:
            node['id'] = ids[node['id']]
            if node['type'] == 'subgraph':
                node['subgraph_id'] = dependency_ids[node['subgraph_id']]
        for edge in scope['edges']:
            if 'sources' in edge:
                edge['sources'] = [ids[source] for source in edge['sources']]
            else:
                edge['source'] = ids[edge['source']]
            edge['target'] = ids[edge['target']]
        for outcome in ('failure', 'unknown'):
            if scope.get('on_' + outcome):
                scope['on_' + outcome]['target'] = ids[scope['on_' + outcome]['target']]
        result = [scope]
        for row in dependencies:
            result.extend(instantiate({**bind(row), 'id': dependency_ids[row['id']]}))
        return result

    result = []
    for scope in scopes:
        if isinstance(scope, dict) and 'template' in scope and len(str(scope.get('id', ''))) > 40:
            raise ValueError('subgraph_template_id_too_long')
        result.extend(instantiate(scope) if isinstance(scope, dict) and 'template' in scope else [deepcopy(scope)])
    return result
