"""Resolve natural-language task roles over permanently registered, currently measured IDs."""
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from .core.grounding import confirmed_declaration, relation_refs
from .decision_conditions import parse_answers
from .head_relations import head_position_text
from .raw_visual_input import capture_content
from .role_constraints import uses_history
from .visual_api import VisualDecisionError
from .visual_identity import choice


def initial_observation(entity):
    first = entity.get('initial_reference') or {}
    return {key: first[key] for key in ('reference_observation_id', 'capture_time_s', 'declaration',
            'position_world_m', 'visible_bounds_world_m', 'head_bounds') if key in first}


def historical_role_observations(references, entities):
    by_role = {}
    for ref, binding in references.items():
        observations = []
        for identifier in binding if isinstance(binding, (list, tuple)) else [binding]:
            first = initial_observation(entities.get(identifier, {}))
            if first.get('reference_observation_id'):
                observations.append({'id': identifier, **first})
        if observations:
            by_role[ref] = observations
    return by_role


def current_subjects(grounding, group_ids, entities, *, history=False):
    subjects, masks, unresolved = {}, {}, []
    for group in grounding.groups:
        identifier = group_ids.get(group.group_id)
        if group.geometry_evidence.get('physical_status') == 'invalid':
            continue
        rows = [grounding.observation.candidates[i] for i in group.candidate_indices]
        if identifier is None or entities[identifier].get('status', 'active') != 'active':
            label = 'U' + str(len(unresolved) + 1)
            unresolved.append(label)
        else:
            label = 'ID' + identifier
            entity = entities[identifier]
            quotes = {r['scene_quote'] for r in rows if r.get('scene_quote')}
            subjects[identifier] = {key: entity[key] for key in (
                'kind', 'color', 'description', 'observed_support', 'processing_history',
                'last_motion_receipt', 'current_region', 'input_entity_id', 'output_entity_id') if key in entity}
            support = subjects[identifier].pop('observed_support', None)
            if support:
                current = (support.get('observation_id') == grounding.observation.observation_id
                           and support.get('generation') == grounding.observation.generation)
                subjects[identifier]['current_measured_relation' if current and support.get('source') == 'measured_rgbd_geometry'
                                     else 'dated_support_observation'] = support
            declaration = confirmed_declaration(rows)
            if declaration:
                subjects[identifier]['matched_declaration_color'] = declaration['color']
            subjects[identifier]['head_bounds'] = group.geometry_evidence.get('head_bounds')
            if history:
                subjects[identifier]['initial_observation'] = initial_observation(entity)
                for key in ('first_head_relations', 'last_head_relations'):
                    if key in entity:
                        subjects[identifier][key] = entity[key]
            subjects[identifier].update(label=label, scene_quotes=sorted(quotes),
                center_world_m=group.geometry_evidence.get('visible_surface_center_world_m'),
                visible_bounds_world_m=group.geometry_evidence.get('full_visible_bounds_world_m'))
        for row in rows:
            masks.setdefault(row['camera_id'], {})[label] = row['silhouette_mask']
    return subjects, masks, unresolved


def proposal_overlaps(hints, masks, offered):
    from .association_geometry import bounds_iou
    from .visual_identity import mask_box

    comparisons = []
    for hint in hints:
        box, camera = hint['bbox'], hint['camera_id']
        values = {}
        for identifier in offered:
            mask = masks.get(camera, {}).get('ID' + identifier)
            bounds = mask_box(mask) if mask is not None else None
            if bounds:
                values[identifier] = round(bounds_iou((box[:2], box[2:]), (bounds[:2], bounds[2:])), 3)
        if values:
            comparisons.append({'proposal_id': hint['proposal_id'], 'camera_id': camera, 'iou_by_id': values})
    return comparisons


def subject_label(identifier, subject):
    return ' '.join(filter(None, ('ID' + identifier, subject.get('description') or subject['kind'],
                                  head_position_text(subject.get('head_bounds')))))


def choose_role(client, capture, selector, offered, subjects, images, state, records):
    rule = selector.selection
    collection = rule.binding_mode == 'each_selection'
    selected = []
    if not offered:
        return ([], None) if collection and not state['unregistered_labels'] else (None, 'requested_subject_not_observed')
    for start in range(0, len(offered), 2):
        batch = list(offered[start:start+2])
        while batch:
            name = 'bind_' + hashlib.sha256(selector.ref.encode()).hexdigest()[:12]
            options = [{'value': i, 'description': subject_label(i, subjects[i])}
                       for i in batch]
            question = choice(name, f'用户原话「{selector.instruction_quote or selector.scene_quote}」。'
                '核对当前全场标注图、已绑定角色、实测几何与有日期的历史。按头相机方向判断序数。'
                '头图 x 从画面左边的 0% 增至右边的 100%。每个选项列出该实例当帧的实测头图位置。按指定角色选择本组唯一符合者。'
                '已给出的几何关系注明观测时刻，只作为选择依据。本组没有可确认的匹配时选 none_of_listed。', [*options, 'none_of_listed'])
            details = {**state, 'selection': rule.model_dump(mode='json'), 'role': rule.role,
                'user_phrase': selector.instruction_quote, 'required_attributes': selector.requested_attributes,
                'required_color': selector.color, 'appearance_constraints': list(selector.appearance_constraints),
                'offered_ids_this_round': batch, 'already_selected_ids': selected}
            payload = {'model': 'gpt-6-luna', 'input': [{'role': 'user', 'content': [
                {'type': 'input_text', 'text': json.dumps(details, ensure_ascii=False)}, *images]}], 'questions': [question]}
            try:
                body, evidence = client.request(payload, capture, 'task_role_binding', lambda b, e: (b, e))
                value = parse_answers(body, [question])[0][name]
            except VisualDecisionError as error:
                records.append({**error.evidence, 'ref': selector.ref, 'error': str(error)})
                return None, 'role_decision_unavailable'
            records.append({**evidence, 'ref': selector.ref, 'selected_value': value, 'answers': body['answers']})
            if value == 'none_of_listed':
                break
            selected.append(value)
            batch.remove(value)
            if not collection:
                break
    if collection:
        return (None, 'unregistered_request_candidates') if state['unregistered_labels'] else (selected, None)
    return (selected[0], None) if len(selected) == 1 else (None, 'requested_subject_absent_or_nonunique')


def physical_choices(selector, subjects):
    categories = {'table', 'bin', 'marker'}
    kind = selector.kind if selector.kind in categories else 'object'
    return [i for i, row in subjects.items()
            if (row['kind'] if row['kind'] in categories else 'object') == kind]


def joint_roles(client, capture, selectors, subjects, masks, state, inventory, proposal_observation_id):
    """Select related scalar roles together when all bindings fit one Decisions choice."""
    pools = [physical_choices(s, subjects) for s in selectors]
    if (len(selectors) < 2 or not all(s.selection.binding_mode == 'once' for s in selectors)
            or not all(pools) or math.prod(map(len, pools)) > 2):
        return None
    refs = [s.ref for s in selectors]
    options, mappings = [], {}
    for index, ids in enumerate(product(*pools), 1):
        key = 'B' + str(index)
        mapping = dict(zip(refs, ids, strict=True))
        mappings[key] = mapping
        options.append({'value': key, 'description': ', '.join(
            f"{ref}={subject_label(i, subjects[i])}" for ref, i in mapping.items())})
    if not options:
        return None
    roles = []
    for selector, ids in zip(selectors, pools, strict=True):
        hints = [p.model_dump(mode='json') for p in inventory if p.proposal_id in selector.proposal_refs
                 and capture['observation_id'] == proposal_observation_id]
        roles.append({'ref': selector.ref, 'role': selector.selection.role, 'user_phrase': selector.instruction_quote,
            'declaration': selector.scene_quote, 'appearance': selector.requested_attributes,
            'appearance_constraints': list(selector.appearance_constraints), 'color': selector.color,
            'selection': selector.selection.model_dump(mode='json'), 'offered_ids': ids,
            'unverified_responses_hints': hints, 'same_camera_hint_box_iou': proposal_overlaps(hints, masks, ids)})
    q = choice('bind_task_roles', '用用户原话、当前三视角标注、同类比较对象和所列条件，一次选出完整的角色与实例 ID 对应。'
        '请同时核对实际要抓的物体、来源、目的地及其相互关系。图上的 ID 只是编号。同类有多个个体时，以用户限定的对象为准。'
        '方位按头部相机的画面，前为靠近头相机。含历史条件时要看注明时刻的记录。初始提案只是线索。'
        '只有完全符合指令的组合才可选。没有一组满足全部要求选 absent。',
        [*options, {'value':'absent','description':'None of the proposed bindings satisfies all required roles.'}])
    images = capture_content(capture, masks=masks, camera_order=('3','2','1'), modalities=('rgb',))
    payload = {'model': 'gpt-6-luna', 'input': [{'role': 'user', 'content': [
        {'type':'input_text', 'text':json.dumps({**state, 'roles':roles}, ensure_ascii=False)}, *images]}], 'questions':[q]}
    try:
        body, evidence = client.request(payload, capture, 'task_role_binding', lambda b, e: (b, e))
        answers, raw = parse_answers(body, [q])
        value = answers[q['name']]
        bindings = mappings.get(value, {})
        record = {**evidence, 'refs': refs, 'selected_value': value, 'role_bindings': bindings, 'answers': raw}
        reason = 'role_combination_unmatched' if value == 'absent' else 'role_identity_unknown'
    except VisualDecisionError as error:
        bindings, reason = {}, 'role_decision_unavailable'
        record = {**error.evidence, 'refs': refs, 'error':str(error)}
    target_ids = {bindings[s.ref] for s in selectors if s.selection.role == 'target' and s.ref in bindings}
    membership = {i: 'required' if i in target_ids else 'excluded' for i in subjects} if target_ids else {}
    missing = [] if bindings else [{'proposal': {'ref': s.ref, 'scene_quote': s.scene_quote,
        'instruction_quote': s.instruction_quote}, 'reason': reason} for s in selectors]
    return {'identifiers': bindings, 'membership': membership, 'unresolved_proposals': missing, 'decision_records': [record]}


def bind_task_roles(client, capture, grounding, group_ids, entities, selectors, *, instruction,
                    bound_refs, initial, inventory=(), proposal_observation_id=None):
    if grounding.observation.observation_id != capture['observation_id'] or grounding.observation.generation != capture['generation']:
        raise ValueError('role_binding_capture_mismatch')
    history = any(uses_history(s.selection.predicate) for s in selectors)
    subjects, masks, unresolved = current_subjects(grounding, group_ids, entities, history=history)
    state = {'user_instruction': instruction, 'observation_id': capture['observation_id'],
             'direction_frame': 'head camera 3: normalized x right, y down, optical depth z away (metres)',
             'world_measurement_frame': 'Link_Base (metres)',
             'registered_current_instances': subjects, 'unregistered_labels': unresolved,
             'coverage': grounding.observation.coverage}
    if not bound_refs:
        joint = joint_roles(client, capture, selectors, subjects, masks, state, inventory, proposal_observation_id)
        if joint is not None:
            return joint
    images = None
    identifiers, records, missing, membership = {}, [], [], {}
    pending = list(selectors)
    # A completed object may still be the live spatial reference of a later selector.
    dependencies = set().union(*(relation_refs(s.selection.predicate) for s in pending))
    active_refs = {s.ref for s in pending}
    for ref in dependencies - active_refs:
        previous = bound_refs.get(ref)
        if isinstance(previous, str) and previous in subjects:
            identifiers[ref] = previous
    def resolve(selector, bound):
        rule = selector.selection
        previous = bound_refs.get(selector.ref)
        if rule.binding_mode == 'once' and previous is not None:
            if isinstance(previous, str) and previous in subjects:
                return previous, None, []
            return None, 'bound_instance_not_observed', []
        hints = [p.model_dump(mode='json') for p in inventory if p.proposal_id in selector.proposal_refs
                 and proposal_observation_id == capture['observation_id']]
        role_state = {**state, 'bound_roles': bound, 'unverified_responses_hints': hints}
        if uses_history(rule.predicate):
            role_state['initial_observations_by_role'] = historical_role_observations({**bound_refs, **bound}, entities)
        offered = physical_choices(selector, subjects)
        role_state['comparison_set_ids'] = offered
        if hints:
            role_state['same_camera_hint_box_iou'] = proposal_overlaps(hints, masks, offered)
        decisions = []
        value, error = choose_role(client, capture, selector, offered, subjects, images, role_state, decisions)
        if not error and initial and rule.quantifier == 'count' and len(value) < rule.quantity:
            error = 'requested_count_not_observed'
        return value, error, decisions

    while pending:
        bound = dict(identifiers)
        ready = [s for s in pending if relation_refs(s.selection.predicate) <= bound.keys()]
        if not ready:
            missing.extend({'proposal': {'ref': s.ref, 'scene_quote': s.scene_quote}, 'reason': 'unresolved_reference'} for s in pending)
            break
        if images is None and any(s.selection.binding_mode != 'once' or bound_refs.get(s.ref) is None for s in ready):
            images = capture_content(capture, masks=masks, camera_order=('3', '2', '1'), modalities=('rgb',))
        if len(ready) == 1:
            results = [resolve(ready[0], bound)]
        else:
            # All prerequisites are committed. Each request sees the same frozen role and image evidence.
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(resolve, selector, bound) for selector in ready]
                results = [future.result() for future in futures]
        for selector, (value, error, decisions) in zip(ready, results, strict=True):
            pending.remove(selector)
            records.extend(decisions)
            if error:
                missing.append({'proposal': {'ref': selector.ref, 'scene_quote': selector.scene_quote,
                                             'instruction_quote': selector.instruction_quote}, 'reason': error})
                continue
            identifiers[selector.ref] = value
            if selector.selection.role == 'target':
                membership.update(dict.fromkeys(value if isinstance(value, list) else [value], 'required'))
    if not missing and any(s.selection.role == 'target' for s in selectors):
        for i in subjects:
            membership.setdefault(i, 'excluded')
    return {'identifiers': identifiers, 'membership': membership, 'unresolved_proposals': missing,
            'decision_records': records}
