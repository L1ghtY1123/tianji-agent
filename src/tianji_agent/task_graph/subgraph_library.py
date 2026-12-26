"""Expand reviewed, parameterized policy scopes before ordinary graph validation.

No runtime actions or model calls occur here. Expanded bodies remain ordinary
nodes and edges, including every action and finite traversal budget.
"""
from ..paths import PROJECT_ROOT
import hashlib
import json
from copy import deepcopy
from typing import get_args

from jsonschema import Draft202012Validator
from pydantic import Field

from .graph import StrictModel
from .registry import SkillFact, argument_contract, missing_alternatives, required_facts

LIBRARY_PATH = PROJECT_ROOT / 'config/task-graphs/subgraphs.json'


class TemplateDeclaration(StrictModel):
    id: str = Field(pattern=r'^[A-Za-z][A-Za-z0-9_-]{0,95}$')
    template: str
    arguments: dict


def _library():
    return json.loads(LIBRARY_PATH.read_text(encoding='utf-8'))['templates']


def contract_entry(scope):
    """The approach router is local. Its required task input belongs to prepare_unpack."""
    entry = next(node for node in scope['nodes'] if node['id'] == scope['entry'])
    if entry.get('rule') == 'unpack_approach':
        return next(node for node in scope['nodes'] if node.get('skill') == 'prepare_unpack')
    return entry


def library_catalog(catalog):
    """Publish interfaces and allowed skills; exclude unavailable capabilities."""
    templates = _library()
    for name, template in templates.items():
        if not template['call_when'].strip():
            raise ValueError('missing_subgraph_invocation_condition:' + name)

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

    result = {}
    for name, template in templates.items():
        members = skills(name)
        if not members <= catalog.keys():
            continue
        body = template['body']
        entry = contract_entry(body)
        # Fixed inputs resolve here. Parameterised conditions resolve after expansion.
        inputs = entry.get('arguments', {})
        # A router entry declares its own evidence. Only its moving branch needs a map.
        first = argument_contract(catalog[entry['skill']], inputs) if entry['type'] == 'skill' else {'requires': {}}
        interface = {k: v for k, v in template.items() if k not in ('body', 'dependencies', 'failure', 'unknown')}
        interface['outcomes'] = [node['status'] for node in body['nodes'] if node['type'] == 'end']
        interface['outcome_contract'] = {
            'success': 'Return with planning_effects established. The caller must resolve effects in verify_by.',
            'failure': template['failure'], 'unknown': template['unknown']}
        for key in ('preconditions', 'requires_any', 'requires_after'):
            if first.get(key):
                interface[key] = first[key]
        if not interface.get('preconditions') or set(interface['preconditions']) - set(get_args(SkillFact)):
            raise ValueError('invalid_subgraph_preconditions:' + name)
        if any(key in first['requires'] and first['requires'][key] != value
               for key, value in template['requires'].items()):
            raise ValueError('conflicting_subgraph_requirement:' + name)
        interface['requires'] = first['requires'] | template['requires']
        rules = [rule for rule in first.get('argument_rules', ())
                 if any(inputs.get(k) == {'$parameter': k} for k in rule['when_arguments'])]
        if rules:
            interface['argument_rules'] = rules
        # Export only effects that survive the last step, with the original verifier.
        owners = {effect: catalog[skill] for skill in sorted(members)
                  for effect in catalog[skill]['expected_effects'] if effect in interface['expected_effects']}
        if set(owners) != set(interface['expected_effects']):
            raise ValueError('missing_subgraph_effect_producer:' + name)
        checks = {effect: contract['verify_by'][effect] for effect, contract in owners.items()
                  if effect in contract.get('verify_by', {})}
        if checks:
            interface['verify_by'] = checks
        result[name] = dict(interface, steps=steps(template), allowed_skills=sorted(members))
    fingerprint = hashlib.sha256(json.dumps([templates, result], sort_keys=True).encode()).hexdigest()
    for interface in result.values():
        interface['fingerprint'] = fingerprint
    return result


def bound_template(scope, templates):
    """Resolve the same input-dependent contract for graph validation and execution."""
    if not scope.get('template_id'):
        return None
    entry = contract_entry(scope)
    return argument_contract(templates[scope['template_id']], entry.get('arguments', {}))


def template_checks(contract, phase, facts):
    if contract is None:
        return {}
    required = required_facts(contract, facts) if phase == 'requires' else contract['planning_effects']
    checks = {key: facts.get(key, False) == expected for key, expected in required.items()}
    if phase == 'requires' and missing_alternatives(contract, facts):
        checks['requires_any'] = False
    return checks


def template_schemas(catalog):
    return [{'type': 'object', 'properties': {
        'id': {'type': 'string', 'pattern': r'^[A-Za-z][A-Za-z0-9_-]{0,39}$'},
        'template': {'type': 'string', 'const': name},
        'arguments': deepcopy(template['arguments'])},
        'required': ['id', 'template', 'arguments'], 'additionalProperties': False}
        for name, template in library_catalog(catalog).items()]


def bind_parameters(value, arguments):
    """Substitute declared inputs without modifying the stored graph or template."""
    if isinstance(value, dict):
        if set(value) == {'$parameter'}:
            return deepcopy(arguments[value['$parameter']])
        return {key: bind_parameters(item, arguments) for key, item in value.items()}
    if isinstance(value, list):
        return [bind_parameters(item, arguments) for item in value]
    return value


def expand_templates(scopes, *, catalog=None):
    templates = _library()
    available = library_catalog(catalog) if catalog is not None else templates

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

        scope = bind_parameters(template['body'], arguments)
        dependencies = template['dependencies']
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
            result.extend(instantiate({**bind_parameters(row, arguments), 'id': dependency_ids[row['id']]}))
        return result

    result = []
    for scope in scopes:
        if isinstance(scope, dict) and 'template' in scope and len(str(scope.get('id', ''))) > 40:
            raise ValueError('subgraph_template_id_too_long')
        result.extend(instantiate(scope) if isinstance(scope, dict) and 'template' in scope else [deepcopy(scope)])
    return result
