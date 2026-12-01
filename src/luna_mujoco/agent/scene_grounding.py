"""One Responses call binds a numbered three-camera exposure to history and task roles."""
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
    return {'type': 'input_text', 'text': value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}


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


def scene_assignments(client, capture, rows, entities, reference, selectors, *, instruction, task, bound_refs,
                      inspect_source, post_release, landing=None):
    boxes = {}
    for camera, prefix in CAMERAS.items():
        for n, row in enumerate(row for row in rows if row.camera_id == camera and row.bbox):
            boxes[f'{prefix}{n + 1}'] = row
    selector_map = {s.ref: s for s in selectors}
    labels = list(boxes)
    named_groups = [f'g{i + 1}' for i in range(len(boxes))]
    group = _record({'group': _choice(named_groups), 'members': _array(_choice(labels)),
                     'history': _choice([*entities, 'NEW', 'NO_BIND'])})
    schema = _record({'groups': _array(group), 'reject': _array(_choice(labels)), 'hold': _array(_choice(labels)),
                      'selector_groups': _record({s: _array(_choice(named_groups)) for s in selector_map}),
                      'source_state': _choice(SOURCE_STATES if inspect_source else ('NOT_REQUESTED',))})
    rules = (
        'Group current numbered boxes that visibly show the same physical instance across cameras. A singleton is valid. '
        'Each current label occurs exactly once across members, reject (false detection) or hold (ambiguous). '
        'At most one member per camera in a group. Never create a box, borrow a box from a neighbour or guess an identity. '
        'Match each active prior ID at most once using dated images, motion receipts and current pixels. Missing old IDs are normal. '
        'NEW means an observed instance without a matching ID in active_history. It may have appeared in an earlier image. '
        'In each_selection batches, eligible inputs are registered as selected. Previously visible unselected inputs may still lack IDs. '
        'For a clearly localized, eligible source item, return its matching active ID or NEW if none matches. '
        'Use NO_BIND for genuinely ambiguous identity or an item in the receiving bin. '
        'The head view establishes left/right. The name of a wrist does not establish the identity of a bin. '
        'Return existing group labels for the requested task roles. Respect source containment and task order. For a collection '
        'rank eligible inputs only, best pick first. Never select the contents of the receiving bin as source inputs. '
        'For an individual once-bound role keep that ID. Only when checking the landing of that specific target, '
        'search for its moved ID anywhere. A new collection selection always uses the requested source. '
        'An absent or ambiguous role has an empty list. A visible target lacking a supplied box cannot be assigned. '
        'When source inspection is requested, HAS_MATCH means you see a source target, even if its box is missing. '
        'EMPTY_CONFIRMED requires the entire relevant source to be visible and empty of matching inputs. '
        'Otherwise report NOT_COVERED; use NOT_REQUESTED only when source inspection is off.')
    state = {'instruction': instruction, 'task': task.model_dump(mode='json'), 'roles': [
        s.model_dump(mode='json') for s in selectors], 'previous_bindings': bound_refs,
        'inspect_source': inspect_source, 'after_release': post_release,
        'active_history': {key: {k: entity.get(k) for k in (
            'description', 'color', 'kind', 'last_motion_receipt', 'current_region')} for key, entity in entities.items()}}
    if landing:
        schema['properties']['landing'] = _record({'group': _choice([*named_groups, 'NONE']),
            'camera': _choice([*landing['regions'], 'NONE']), 'verdict': _choice(['inside', 'outside', 'not_confirmed'])})
        schema['required'].append('landing')
        state['released_target_and_region'] = {k: v for k, v in landing.items() if k != 'regions'}
        rules += (' In the annotated CURRENT views decide whether material of the released target occupies or touches the marked '
                  'region A. Compare visible object pixels to the outline, not its detection rectangle. '
                  'Return the group that is the released ID and the camera witnessing your answer. '
                  'Clear separation is outside; if identity, patch or contact cannot be established use not_confirmed.')
    content = [_text(state)]
    _history(content, reference, entities)
    for camera in CAMERAS:
        selected = {k: r for k, r in boxes.items() if r.camera_id == camera}
        rgb = draw_subject_annotations(capture['views'][camera]['rgb'], {}, {k: r.bbox for k, r in selected.items()})
        patches = landing['regions'].get(camera, []) if landing else []
        if patches:
            from ..observation_labels import raster_visual_annotations
            rgb = raster_visual_annotations(rgb, [], regions=patches, label_layout='near_box')
        content.extend([_text({'current_camera': camera, 'frame': capture['observation_id'],
                               'labels': {k: r.scene_quote for k, r in selected.items()}, 'marked_region': bool(patches)}),
                        image_part(rgb)])
    payload = {'model': client.model, 'reasoning': {'effort': client.reasoning_effort},
               'input': [{'role': 'developer', 'content': [_text(rules)]}, {'role': 'user', 'content': content}],
               'text': {'format': {'type': 'json_schema', 'name': 'scene_identity_and_roles', 'strict': True, 'schema': schema}}}

    def parse(body, evidence):
        if body.get('status') != 'completed':
            raise VisualDecisionError('responses_scene_assignment_incomplete', evidence=evidence)
        raw = ''.join(p['text'] for m in body.get('output', ()) for p in m.get('content', ()) if p.get('type') == 'output_text')
        answer = json.loads(raw)
        Draft202012Validator(schema).validate(answer)
        names, used_ids = set(), set()
        accounted = [*answer['reject'], *answer['hold']]
        for row in answer['groups']:
            name, members, old = row['group'], row['members'], row['history']
            if name not in named_groups or name in names or not members or not set(members) <= boxes.keys():
                raise VisualDecisionError('invalid_responses_instance_group', evidence=evidence)
            if len({boxes[k].camera_id for k in members}) != len(members) or len({boxes[k].scene_quote for k in members}) != 1:
                raise VisualDecisionError('incompatible_responses_group_members', evidence=evidence)
            if old in used_ids:
                raise VisualDecisionError('duplicate_responses_history_assignment', evidence=evidence)
            if old in entities:
                used_ids.add(old)
            names.add(name)
            accounted.extend(members)
        if sorted(accounted) != sorted(labels):
            raise VisualDecisionError('responses_box_accounting_mismatch', evidence=evidence)
        for key, assigned in answer['selector_groups'].items():
            if not set(assigned) <= names or len(set(assigned)) != len(assigned):
                raise VisualDecisionError('invalid_responses_role_group', evidence=evidence)
            if selector_map[key].selection.binding_mode == 'once' and len(assigned) > 1:
                raise VisualDecisionError('ambiguous_responses_single_role', evidence=evidence)
        if inspect_source and answer['source_state'] == 'NOT_REQUESTED':
            raise VisualDecisionError('source_survey_not_answered', evidence=evidence)
        if answer['source_state'] == 'EMPTY_CONFIRMED' and any(answer['selector_groups'][s.ref]
                for s in selectors if s.selection.role == 'target'):
            raise VisualDecisionError('responses_nonempty_source_declared_empty', evidence=evidence)
        for row in answer['groups']:
            row['proposals'] = [boxes[k].proposal_id for k in row['members']]
        if landing:
            answer['landing_context'] = landing
        return {**answer, 'request_hash': evidence['request_hash'], 'observation_id': capture['observation_id'],
                'generation': capture['generation']}

    return client.request(payload, capture, 'scene_identity_and_roles', parse)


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
    return {'identifiers': identifiers, 'membership': membership, 'unresolved_proposals': missing, 'decision_records': []}
