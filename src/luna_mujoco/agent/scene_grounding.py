"""Bind a three-camera exposure to task roles and history, locating instances when boxes are needed."""
import json

import numpy as np
from jsonschema import Draft202012Validator

from ..raw_visual_input import draw_subject_annotations
from ..visual_api import VisualDecisionError
from ..visual_identity import image_part, mask_box

CAMERAS = {'3': 'H', '2': 'L', '1': 'R'}
SOURCE_STATES = ('HAS_MATCH', 'EMPTY_CONFIRMED', 'NOT_COVERED', 'NOT_REQUESTED')


def _record(fields):
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}


def _array(item):
    return {'type': 'array', 'items': item}


def _choice(values):
    return {'type': 'string', 'enum': list(values)} if values else {'type': 'string'}


def _text(value):
    return {'type': 'input_text', 'text': value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(',', ':'))}


def _history(content, reference, entities):
    images = {}
    for key, dated in reference.get('identity_references', {}).items():
        if key not in entities:
            continue
        for camera, view in dated.get('views', {}).items():
            mask = view.get('mask')
            if view.get('rgb') is None:
                continue
            box = mask_box(mask) if mask is not None and np.any(mask) else view.get('bbox')
            if box is None:
                continue
            index = (dated['observation_id'], camera)
            _, _, masks, boxes = images.setdefault(index, (dated.get('time'), view['rgb'], {}, {}))
            boxes[key] = box
            if mask is not None and np.any(mask):
                masks[key] = mask
    for (frame, camera), (stamp, rgb, masks, boxes) in images.items():
        content.extend([_text({'historical_frame': frame, 'time': stamp, 'camera': camera, 'ids': list(boxes)}),
                        image_part(draw_subject_annotations(rgb, masks, boxes))])


def initial_inventory_schema(definitions):
    """One physical instance can describe several independently visible camera boxes."""
    box = {'type': 'array', 'items': {'type': 'integer', 'minimum': 0, 'maximum': 1000},
           'minItems': 4, 'maxItems': 4}
    definitions['InitialImageBox'] = box
    box_ref = {'$ref': '#/$defs/InitialImageBox'}
    nullable_box = {'anyOf': [box_ref, {'type': 'null'}]}
    visibility = ('visible', 'partial', 'uncertain')
    definitions['InitialCameraView'] = {'anyOf': [{'type': 'null'}, *[_record({kind: box_ref}) for kind in visibility],
        _record({'visibility': _choice(visibility), 'bbox': nullable_box, 'description': {'type': 'string'}})]}
    return _record({'scene_index': {'type': 'integer', 'minimum': 1},
                    'instance': {'type': ['integer', 'null'], 'minimum': 1},
                    'description': {'type': 'string'}, 'views': _record(dict.fromkeys(
                        CAMERAS, {'$ref': '#/$defs/InitialCameraView'}))})


def expand_initial_inventory(groups, selectors):
    """Convert class-local instance numbers to frame-wide IDs for normal validation."""
    rows = []
    instance_ids = {}
    for group in groups:
        instance = group['instance']
        if instance is not None:
            instance = instance_ids.setdefault((group['scene_index'], instance), len(instance_ids) + 1)
        if all(group['views'][camera] is None for camera in CAMERAS):
            raise ValueError('initial_inventory_group_requires_view')
        for camera in CAMERAS:
            view = group['views'][camera]
            if view is None:
                continue
            if 'visibility' in view:
                visibility, box, description = view['visibility'], view['bbox'], view['description']
            else:
                (visibility, box), = view.items()
                description = group['description']
            rows.append({'camera_id': camera, 'bbox': [v / 1000 for v in box] if box is not None else None,
                         'description': description, 'visibility': visibility,
                         'instance': instance, 'scene_index': group['scene_index']})
    for selector in selectors:
        keys = [(selector['scene_index'], number) for number in selector['instances']]
        if any(key not in instance_ids for key in keys):
            raise ValueError('unknown_initial_role_instance')
        selector['instances'] = [instance_ids[key] for key in keys]
    return rows


def _located_groups(answer, categories, evidence):
    """Convert grouped per-camera boxes to the same frame-local proposals consumed by SAM3."""
    from .schema import SceneProposal

    boxes = {}
    counts = dict.fromkeys(CAMERAS, 0)
    for group in answer['groups']:
        subject = categories[group.pop('category')]
        views = group.pop('views')
        group['members'] = []
        for camera, prefix in CAMERAS.items():
            bbox = views[camera]
            if bbox is None:
                continue
            if (subject.kind == 'table' and camera != '3') or not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
                raise VisualDecisionError('invalid_responses_camera_box', evidence=evidence)
            counts[camera] += 1
            label = prefix + str(counts[camera])
            boxes[label] = SceneProposal(proposal_id='view-' + label, camera_id=camera, scene_quote=subject.scene_quote,
                bbox=[v / 1000 for v in bbox], description=subject.segmentation_prompt)
            group['members'].append(label)
    return boxes


def landing_witness(value, groups, target_id):
    """The released ID already determines the group; a witness must show that group in its view."""
    match = next((g for g in groups if g['history'] == target_id), None)
    group = match['group'] if match else 'NONE'
    if match and value != 'not_confirmed':
        verdict, camera = value.split('_')
        if any(member.startswith(CAMERAS[camera]) for member in match['members']):
            return {'group': group, 'camera': camera, 'verdict': verdict}
    return {'group': group, 'camera': 'NONE', 'verdict': 'not_confirmed'}


def _validate_assignment(answer, current, selector_map, entities, inspect_source, evidence):
    categories, used_ids = {}, set()
    accounted = [*answer['reject'], *answer['hold']]
    for row in answer['groups']:
        name, members, old = row['group'], row['members'], row['history']
        if name in categories or not members or not set(members) <= current.keys():
            raise VisualDecisionError('invalid_responses_instance_group', evidence=evidence)
        if len({current[k].camera_id for k in members}) != len(members) or len({current[k].scene_quote for k in members}) != 1:
            raise VisualDecisionError('incompatible_responses_group_members', evidence=evidence)
        if old in used_ids:
            raise VisualDecisionError('duplicate_responses_history_assignment', evidence=evidence)
        if old in entities:
            used_ids.add(old)
        categories[name] = current[members[0]].scene_quote
        accounted.extend(members)
    if sorted(accounted) != sorted(current):
        raise VisualDecisionError('responses_box_accounting_mismatch', evidence=evidence)
    for key, assigned in answer['selector_groups'].items():
        if not set(assigned) <= categories.keys() or len(set(assigned)) != len(assigned):
            raise VisualDecisionError('invalid_responses_role_group', evidence=evidence)
        if any(categories[name] != selector_map[key].scene_quote for name in assigned):
            raise VisualDecisionError('role_instance_category_mismatch', evidence=evidence)
        if selector_map[key].selection.binding_mode == 'once' and len(assigned) > 1:
            raise VisualDecisionError('ambiguous_responses_single_role', evidence=evidence)
    if inspect_source and answer['source_state'] == 'NOT_REQUESTED':
        raise VisualDecisionError('source_survey_not_answered', evidence=evidence)
    if answer['source_state'] == 'EMPTY_CONFIRMED' and any(answer['selector_groups'][s.ref]
            for s in selector_map.values() if s.selection.role == 'target'):
        raise VisualDecisionError('responses_nonempty_source_declared_empty', evidence=evidence)
    for row in answer['groups']:
        row['proposals'] = [current[k].proposal_id for k in row['members']]


def initial_scene_assignment(plan, capture, evidence, box_instances, role_instances, source_state):
    """Turn the compiler's frame-local instance numbers into checked SAM3 proposal and role bindings."""
    current = {}
    groups = {}
    held = []
    for proposal in plan.scene_inventory:
        number = box_instances[proposal.proposal_id]
        if proposal.bbox is None:
            if number is not None:
                raise VisualDecisionError('initial_instance_requires_camera_box', evidence=evidence)
            continue
        key = proposal.proposal_id
        current[key] = proposal
        if number is None:
            held.append(key)
        else:
            name = f'g{number}'
            group = groups.setdefault(name, {'group': name, 'history': 'NEW', 'members': []})
            group['members'].append(key)
    roles = {s.ref: [f'g{n}' for n in numbers] for s, numbers in zip(plan.task_selectors, role_instances, strict=True)}
    survey = plan.task.scope == 'all'
    if not survey and source_state != 'NOT_REQUESTED':
        raise VisualDecisionError('unexpected_initial_source_survey', evidence=evidence)
    answer = {'groups': list(groups.values()), 'hold': held, 'reject': [], 'selector_groups': roles,
              'source_state': source_state, 'request_hash': evidence['request_hash'], 'purpose': 'compile_task',
              'observation_id': capture['observation_id'], 'generation': capture['generation']}
    _validate_assignment(answer, current, {s.ref: s for s in plan.task_selectors}, {}, survey, evidence)
    return answer


def scene_assignments(client, capture, rows, entities, reference, selectors, *, instruction, task, bound_refs,
                      inspect_source, post_release, landing=None, subjects=(), empty_source_finishes=False, count_hold=False):
    boxes = {}
    for camera, prefix in CAMERAS.items():
        for n, row in enumerate(row for row in rows if row.camera_id == camera and row.bbox):
            boxes[f'{prefix}{n + 1}'] = row
    selector_map = {s.ref: s for s in selectors}
    named_groups = [f'g{i + 1}' for i in range(len(boxes))]
    categories = {f'c{i + 1}': subject for i, subject in enumerate(subjects)}
    history = _choice([*entities, 'NEW', 'NO_BIND'])
    first_assignment = not categories and not entities
    if categories:
        group_name = {'type': 'string', 'pattern': '^g[1-9][0-9]*$'}
        bbox = {'type': ['array', 'null'], 'items': {'type': 'integer', 'minimum': 0, 'maximum': 1000},
                'minItems': 4, 'maxItems': 4}
        group = _record({'category': _choice(categories), 'history': history,
                         'views': _record(dict.fromkeys(CAMERAS, bbox))})
        fields = {'groups': _array(group)}
        rules = (
            'In the CURRENT full RGB views locate every visible instance of the requested categories. '
            'Return one group per physical object, with one tight integer xyxy box (each axis 0..1000) '
            'in each view where that SAME instance is identifiable. Null for an absent or unidentifiable view. '
            'A single-view group is valid. Include instances partially visible at an image edge. '
            'Only camera 3 can box a table; always return null for a table in cameras 2 and 1. '
            'Omit fixtures, robot parts and background. When checking a landing search the entire current view. '
            'The commanded destination is a hint, never evidence of the actual landing. ')
        if empty_source_finishes:
            rules += 'Inspect the entire task source for any remaining matching input first. '
        purpose = 'locate_and_assign_instances'
    else:
        group_name = _choice(named_groups)
        members = _array(_choice(boxes))
        group = members if first_assignment else _record({'members': members, 'history': history})
        fields = {'groups': _array(group), 'reject': _array(_choice(boxes)), 'hold': _array(_choice(boxes))}
        rules = (
            'Group the current numbered boxes that show the same physical instance. A singleton is valid. '
            'Each label occurs exactly once in members, reject (false detection) or hold (ambiguous). '
            'Use at most one supplied box per camera per group. A target without a supplied box cannot be assigned. ')
        purpose = 'scene_identity_and_roles'
    fields['selector_groups'] = _record({s: _array(group_name) for s in selector_map})
    if inspect_source:
        fields['source_state'] = _choice(SOURCE_STATES[:3])
    if count_hold:
        fields['initial_hold'] = _record({'clause': {'type': 'string'}, 'source_covered': {'type': 'boolean'},
            'count': {'type': 'integer', 'minimum': 0, 'maximum': 1024}, 'groups': _array(group_name)})
        rules += (' Independently inspect the original instruction and the whole source in the initial images. '
                  'Copy the exact complete clause that explicitly orders NO movement for a specified initial count, '
                  'with its condition and instruction to leave things where they are. If absent return an empty clause. '
                  'Count is the number the clause requires. List ALL matching physical groups actually seen at the source, '
                  'regardless of compiler selectors. Mark source_covered true only if the entire source is visible '
                  'and every matching subject is confidently accounted for by the numbered boxes. ')
    schema = _record(fields)
    rules += 'Groups are numbered g1, g2, ... by array position. Use those names in role lists. '
    if first_assignment:
        rules += 'There is no prior ID. Each group is a list of labels. Put ambiguous labels and excluded receiving-bin contents in hold. '
    rules += (
        'Match each active prior ID at most once using dated images, motion receipts and current pixels. Missing old IDs are normal. '
        'NEW means a currently measured instance without a match in active_history. Previously registered batch members '
        'retain their own ID before and after another member is moved. Use NO_BIND for genuinely ambiguous identity or an item in the receiving bin. '
        'The head view establishes left/right. The wrist name does not identify a bin. '
        'Assign groups to requested roles according to source, containment and order. For a collection rank eligible inputs '
        'for all matches, best pick first. For an explicit count respect the requested quantity. Exclude the receiving bin contents. Keep a once-bound role matched to the same old ID. '
        'When checking the landing of a specific target, look for its moved ID anywhere. An absent or ambiguous role has an empty list. '
        'HAS_MATCH means a source target is visible even if it cannot be localized. EMPTY_CONFIRMED requires the entire '
        'source to be visible and empty of matching inputs. Otherwise use NOT_COVERED. Return compact JSON.')
    # Relate current pixels to the compiled phase and active roles. Motion planning and
    # gripper settings do not affect a visual grouping or its source/count decision.
    task_fields = {'scope', 'quantity', 'target_refs', 'target_selector', 'source_ref', 'destination_ref',
                   'work_area_ref', 'selection_order', 'placement_conditions', 'constraints'}
    role_fields = {'ref', 'scene_quote', 'selection', 'requested_attributes', 'instruction_quote',
                   'kind', 'color', 'appearance_constraints'}
    state = {'instruction': instruction, 'task': task.model_dump(mode='json', include=task_fields, exclude_none=True),
        'roles': [s.model_dump(mode='json', include=role_fields, exclude_none=True, exclude_defaults=True)
                  for s in selectors], 'previous_bindings': bound_refs,
        'inspect_source': inspect_source, 'after_release': post_release,
        'active_history': {key: {k: entity.get(k) for k in (
            'description', 'color', 'kind', 'last_motion_receipt', 'current_region')} for key, entity in entities.items()}}
    if categories:
        from .responses import BOXED_OBJECT_RULE, boxed_object_hints
        state['categories'] = {key: {'phrase': s.scene_quote, 'appearance': s.segmentation_prompt, 'color': s.color,
                                     'kind': s.kind} for key, s in categories.items()}
        regions = reference.get('completed_box_regions', ())
        if regions:
            state['receiving_bin_interiors'] = boxed_object_hints(capture, regions)
            rules += ' ' + BOXED_OBJECT_RULE
    if landing:
        choices = [f'{verdict}_{camera}' for camera in landing['regions'] for verdict in ('inside', 'outside')]
        schema['properties']['landing'] = _choice([*choices, 'not_confirmed'])
        schema['required'].append('landing')
        state['released_target_and_region'] = {k: v for k, v in landing.items() if k != 'regions'}
        rules += (' In the annotated CURRENT views decide whether material of the released target occupies or touches the marked '
                  'region A. Compare visible object pixels to the outline, not its detection rectangle. '
                  'Select the verdict and numbered witness camera. That camera must show the group assigned the released ID. '
                  'Clear separation is outside; if identity, patch or contact cannot be established use not_confirmed.')
    content = [_text(state)]
    _history(content, reference, entities)
    for camera in CAMERAS:
        selected = {k: r for k, r in boxes.items() if r.camera_id == camera}
        rgb = capture['views'][camera]['rgb']
        if selected:
            rgb = draw_subject_annotations(rgb, {}, {k: r.bbox for k, r in selected.items()})
        patches = landing['regions'].get(camera, []) if landing else []
        if patches:
            from ..observation_labels import raster_visual_annotations
            rgb = raster_visual_annotations(rgb, [], regions=patches, label_layout='near_box')
        content.extend([_text({'current_camera': camera, 'frame': capture['observation_id'],
                               'labels': {k: r.scene_quote for k, r in selected.items()}, 'marked_region': bool(patches)}),
                        image_part(rgb)])
    short_empty = bool(categories and inspect_source and empty_source_finishes and not landing)
    if short_empty:
        # The caller requested just closure if empty. No current instances, roles or boxes exist in that answer.
        schema['properties']['source_state'] = _choice(('HAS_MATCH', 'NOT_COVERED'))
        schema = _record({'result': {'anyOf': [_choice(('EMPTY_CONFIRMED',)), schema]}})
        rules += (' For a fully covered empty source return only {"result":"EMPTY_CONFIRMED"}. '
                  'For a visible target or incomplete coverage, result is the full instance/role object.')

    payload = {'model': client.model, 'reasoning': {'effort': client.reasoning_effort},
               'input': [{'role': 'developer', 'content': [_text(rules)]}, {'role': 'user', 'content': content}],
               'text': {'format': {'type': 'json_schema', 'name': purpose, 'strict': True, 'schema': schema}}}

    def parse(body, evidence):
        if body.get('status') != 'completed':
            raise VisualDecisionError('responses_scene_assignment_incomplete', evidence=evidence)
        raw = ''.join(p['text'] for m in body.get('output', ()) for p in m.get('content', ()) if p.get('type') == 'output_text')
        answer = json.loads(raw)
        Draft202012Validator(schema).validate(answer)
        if short_empty:
            answer = answer['result']
            if answer == 'EMPTY_CONFIRMED':
                answer = {'groups': [], 'selector_groups': {ref: [] for ref in selector_map}, 'source_state': 'EMPTY_CONFIRMED'}
        if not inspect_source:
            answer['source_state'] = 'NOT_REQUESTED'
        if first_assignment:
            answer['groups'] = [{'members': members, 'history': 'NEW'} for members in answer['groups']]
        for index, row in enumerate(answer['groups'], start=1):
            row['group'] = f'g{index}'
        current = _located_groups(answer, categories, evidence) if categories else boxes
        if categories:
            answer.update(reject=[], hold=[], camera_boxes=[row.model_dump(mode='json') for row in current.values()])
        _validate_assignment(answer, current, selector_map, entities, inspect_source, evidence)
        if landing:
            answer['landing'] = landing_witness(answer['landing'], answer['groups'], landing['target_id'])
            answer['landing_context'] = landing
        return {**answer, 'purpose': purpose, 'request_hash': evidence['request_hash'], 'observation_id': capture['observation_id'],
                'generation': capture['generation']}

    return client.request(payload, capture, purpose, parse)


def task_role_groups(assignments, selectors, remaining_count=None):
    """Return the measured candidates named by each role in their requested order."""
    groups = {}
    for selector in selectors:
        names = assignments['selector_groups'][selector.ref]
        if selector.selection.quantifier == 'count':
            limit = selector.selection.quantity
            if remaining_count is not None:
                limit = min(limit, remaining_count)
            names = names[:limit]
        groups[selector.ref] = names
    return groups


def resolved_roles(assignments, selectors, group_ids, bound_refs):
    identifiers, missing, membership = {}, [], {}
    for selector in selectors:
        ref, rule = selector.ref, selector.selection
        names = assignments['selector_groups'][ref]
        ranked = [group_ids[name] for name in names if name in group_ids]
        previous = bound_refs.get(ref)
        if rule.binding_mode == 'once':
            if len(ranked) != 1 or previous is not None and ranked[0] != previous:
                missing.append({'proposal': {'ref': ref, 'scene_quote': selector.scene_quote},
                                'reason': 'once_bound_instance_missing_or_changed'})
                continue
            identifiers[ref] = ranked[0]
        else:
            identifiers[ref] = ranked
        if rule.role == 'target':
            membership.update(dict.fromkeys(ranked, 'required'))
    return {'identifiers': identifiers, 'membership': membership, 'unresolved_proposals': missing}
