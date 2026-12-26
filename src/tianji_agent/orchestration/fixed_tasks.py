"""Stored task graphs. Bind current roles and evidence without authoring control flow."""
from copy import deepcopy
import json
import re

from ..paths import PROJECT_ROOT
from ..task_graph.subgraph_library import bind_parameters
from ..task_graph.task_instruction import task_text
from ..workcell.named_positions import IN_BOX, ON_OBJECT
from .scene_grounding import SOURCE_STATES, _array, _choice, _record, initial_inventory_schema, visible_category_schema
from ..perception.errors import VisualDecisionError


SINGLE_TRANSFER_POSITIONS = (IN_BOX, '普通桌面', ON_OBJECT)


def fixed_graphs():
    graphs = json.loads((PROJECT_ROOT / 'config/task-graphs/graphs.json').read_text(encoding='utf-8'))
    if any(key in ('online', 'unknown') or entry['graph']['id'] != key for key, entry in graphs.items()):
        raise ValueError('invalid_fixed_graph_id')
    return graphs


def resolve_route(graphs, decision, instruction):
    """A fixed policy may be declined for an explicit constraint, never inferred from keywords."""
    entry = None if decision == 'online' else graphs[decision]
    conflict = None
    if entry:
        text = task_text(instruction)
        # A fixed transfer cannot rank candidates or add relative placement constraints.
        conflict = re.search(r'最[大小高低远近里外前]|靠[里内外前后左右]|[左右]臂|'
                             r'(?:盒|箱)子?的?(?:外[面侧部]?|旁边|上方|下方)', text)
        if not conflict and entry['task']['quantity'] == 1:
            conflict = re.search(r'所有|全部|逐[件一个]|连续取件|清空|循环|[两二三四五六七八九十2-9]\s*[个件只]|拆包|VLA', text, re.I)
        elif not conflict and entry['task']['processing']:
            conflict = re.search(r'(?:集中|统一)(?:用\s*VLA\s*)?拆包', text, re.I)
    if conflict:
        entry = None
    return entry, {'decision': decision, 'choice': entry['graph']['id'] if entry else 'online',
                   'incompatible_clause': conflict.group() if conflict else None,
                   'name': entry['name'] if entry else '在线编排',
                   'source_run_id': entry['source_run_id'] if entry else None}


def scene_request(entry, entities):
    """Only the binding contract goes to Responses. The graph and recovery routes stay local."""
    protocol = {
        'task_contract': entry['description'],
        'scope': entry['task']['scope'],
        'initial_scene': (
            'Check the complete action against the contract, independently of visibility. '
            'For a different source, goal, quantity, order, processing or extra requirement return '
            'instruction_mismatch quoting the conflicting clause. An unspecified single-transfer count means one. '
            'For a required input absent in all views return missing_required_subjects in the exact user words. '
            'An empty all-source is valid. Do not declare a future unpack product as an initial input. '
            'Use the head image for robot left and right. Quote each role verbatim including location, '
            'and the final placement clause including verb and destination, without later actions. '
            'Use class-local instance numbers. Mark ambiguous subjects uncertain. Never infer unseen objects.'),
    }
    definitions = {}
    binding = {'instruction_quote': {'type': 'string'}, 'instances': _array({'type': 'integer', 'minimum': 1}),
               'initial_visibility': _choice(('visible', 'uncertain'))}
    fields = {
        'scene_inventory': _array(initial_inventory_schema(definitions, entities)),
        'placement_quote': {'type': 'string'},
        'source_state': _choice(SOURCE_STATES[:3] if entry['task']['scope'] == 'all' else ('NOT_REQUESTED',)),
        'source_match_count': {'type': ['integer', 'null'], 'minimum': 0},
    }
    if entry['graph']['id'] == 'single_transfer':
        protocol['role_binding'] = (
            'Declare all distinct visible workcell categories with observed color and a short English SAM3 noun phrase '
            'without location. Reuse one category for both identical bins. scene_index indexes declared_objects '
            'from 1. Bind one target object, its source if named (else null), and the physical destination. '
            'Reuse the same instance for a shared table. '
            'Use robot_left or robot_right for an explicit side, true otherwise. requested_attributes and '
            'color on a role are only user constraints, unknown for unspecified color. '
            'Use 盒内 for a bin, 普通桌面 for a table, 物体上 for an object top. '
            'Return instruction_mismatch for any station A request. Never replace A with an ordinary table.')
        text = {'type': 'string'}
        fields['declared_objects'] = _array(visible_category_schema())
        definitions['TransferRole'] = _record({**binding, 'scene_index': {'type': 'integer', 'minimum': 1},
            'requested_attributes': text, 'color': text, 'side': _choice(('true', 'robot_left', 'robot_right'))})
        role = {'$ref': '#/$defs/TransferRole'}
        fields['bindings'] = _record({'target': role, 'source': {'anyOf': [role, {'type': 'null'}]}, 'destination': role})
        fields['placement_position'] = _choice(SINGLE_TRANSFER_POSITIONS)
    else:
        roles = {f's{i}': role for i, role in enumerate(entry['task_selectors'], 1)}
        protocol.update(declared_objects=entry['declared_objects'], selectors=roles)
        protocol['additional_subjects'] = (
            'Use the listed categories for all matching instances, including both bins. Append other visible '
            'workcell categories after declared_objects, using continuing scene_index numbers and a short '
            'English segmentation_prompt. Return [] when none. These have no task selector.')
        fields['additional_subjects'] = _array(visible_category_schema())
        fields['bindings'] = _record(dict.fromkeys(roles, _record(binding)))
    if entry['graph']['id'] == 'task1_transfer':
        fields['point_quote'] = {'type': ['string', 'null'], 'description': 'Exact station point words like A点, else null.'}
    return protocol, {**_record(fields), '$defs': definitions}


def _bind_transfer(entry, answer):
    """One pick, optional source and one physical destination. Only the arguments vary."""
    categories = answer['declared_objects']
    roles = answer['bindings']
    position = answer['placement_position']
    if position not in SINGLE_TRANSFER_POSITIONS:
        raise ValueError('invalid_single_transfer_destination')
    selectors, tables = [], []

    def select(name, role):
        bound = roles[name]
        index = bound['scene_index']
        if not 1 <= index <= len(categories):
            raise ValueError('unknown_scene_declaration_index')
        if categories[index - 1]['kind'] == 'table':
            tables.append(f's{len(selectors) + 1}')
        selector = {key: bound[key] for key in ('scene_index', 'instances', 'instruction_quote',
                                                'requested_attributes', 'color')}
        selector['options'] = {'initial_visibility': bound['initial_visibility']}
        side = bound['side']
        predicate = {'op': 'true'} if side == 'true' else {'op': side, 'at': 'initial'}
        selector['selection'] = {'role': role, 'quantifier': 'one', 'predicate': predicate}
        selectors.append(selector)
        return f's{len(selectors)}'

    select('target', 'target')
    source = select('source', 'source') if roles['source'] else None
    if source:
        kind = categories[roles['source']['scene_index'] - 1]['kind']
        relation = {'op': 'inside' if kind == 'bin' else 'on', 'ref': source, 'at': 'initial'}
        target = selectors[0]['selection']
        side = target['predicate']
        target['predicate'] = relation if side['op'] == 'true' else {'op': 'and', 'terms': [side, relation]}
        categories[roles['target']['scene_index'] - 1]['initially_on_table'] = kind == 'table'
    destination = select('destination', 'destination')
    task = dict(entry['task'], source_ref=source, destination_ref=destination,
                placement_position=position, target_selector=roles['target']['instruction_quote'])
    graph = bind_parameters(entry['graph'], {
        'destination_id': destination,
        'destination_kind': 'container' if position == IN_BOX else 'support_region',
        'release_mode': 'container_release' if position == IN_BOX else 'surface_setdown'})
    return dict(task=task, graph=graph, task_selectors=selectors, declared_objects=categories,
                destination_regions=[], support_table_refs=tables)


def bind_fixed_graph(entry, answer):
    """Join current evidence to trusted selectors before normal plan validation and ID registration."""
    if 'instruction_mismatch' in answer:
        clause = answer['instruction_mismatch']
        raise VisualDecisionError('fixed_task_instruction_mismatch', evidence={
            'graph_id': entry['graph']['id'], 'clause': clause, 'message': f'固化 Graph 无法满足“{clause}”'})
    if entry['graph']['id'] == 'single_transfer':
        data = _bind_transfer(entry, answer)
    else:
        data = deepcopy({k: entry[k] for k in ('task', 'declared_objects', 'task_selectors',
                                               'destination_regions', 'support_table_refs', 'graph')})
        data['declared_objects'].extend(answer['additional_subjects'])
        for i, role in enumerate(data['task_selectors'], 1):
            binding = answer['bindings'][f's{i}']
            role.update(instruction_quote=binding['instruction_quote'], instances=binding['instances'],
                        options={'initial_visibility': binding['initial_visibility']})
    data.update(scene_inventory=answer['scene_inventory'], source_state=answer['source_state'],
                source_match_count=answer['source_match_count'], initial_hold=None)
    task = data['task']
    task['placement_quote'] = answer['placement_quote']
    if entry['graph']['id'] == 'task1_transfer' and answer.get('point_quote'):
        task['placement_pose_requests'] = [dict(destination_ref=task['destination_ref'], visit=1,
            placement_quote=task['placement_quote'], point_kind='registered_point', point_quote=answer['point_quote'],
            keep_orientation_quote=None)]
    return data
