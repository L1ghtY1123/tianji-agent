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


def scene_assignments(client, capture, rows, entities, reference, selectors, *, instruction, task, bound_refs,
                      inspect_source, post_release, landing=None, subjects=(), empty_source_finishes=False):
    boxes = {}
    for camera, prefix in CAMERAS.items():
        for n, row in enumerate(row for row in rows if row.camera_id == camera and row.bbox):
            boxes[f'{prefix}{n + 1}'] = row
    selector_map = {s.ref: s for s in selectors}
    named_groups = [f'g{i + 1}' for i in range(len(boxes))]
    categories = {f'c{i + 1}': subject for i, subject in enumerate(subjects)}
    history = _choice([*entities, 'NEW', 'NO_BIND'])
    if categories:
        group_name = {'type': 'string', 'pattern': '^g[1-9][0-9]*$'}
        bbox = {'type': ['array', 'null'], 'items': {'type': 'integer', 'minimum': 0, 'maximum': 1000},
                'minItems': 4, 'maxItems': 4}
        group = _record({'group': group_name, 'category': _choice(categories), 'history': history,
                         'views': _record(dict.fromkeys(CAMERAS, bbox))})
        fields = {'groups': _array(group)}
        rules = (
            'In the CURRENT full RGB views locate every visible instance of the requested categories. '
            'Return one group g1, g2, ... per physical object, with one tight integer xyxy box (each axis 0..1000) '
            'in each view where that SAME instance is identifiable. Null for an absent or unidentifiable view. '
            'A single-view group is valid. Include instances partially visible at an image edge. '
            'Only camera 3 can box a table; always return null for a table in cameras 2 and 1. '
            'Omit fixtures, robot parts and background. When checking a landing search the entire current view. '
            'The commanded destination is a hint, never evidence of the actual landing. ')
        if empty_source_finishes:
            rules += ('Inspect the full task source first. If it is entirely visible and contains no matching input, '
                      'return EMPTY_CONFIRMED with groups=[] and every role empty. Otherwise return the usual localization and roles. ')
        purpose = 'locate_and_assign_instances'
    else:
        group_name = _choice(named_groups)
        group = _record({'group': group_name, 'members': _array(_choice(boxes)), 'history': history})
        fields = {'groups': _array(group), 'reject': _array(_choice(boxes)), 'hold': _array(_choice(boxes))}
        rules = (
            'Group the current numbered boxes that show the same physical instance. A singleton is valid. '
            'Each label occurs exactly once in members, reject (false detection) or hold (ambiguous). '
            'Use at most one supplied box per camera per group. A target without a supplied box cannot be assigned. ')
        purpose = 'scene_identity_and_roles'
    schema = _record({**fields, 'selector_groups': _record({s: _array(group_name) for s in selector_map}),
                      'source_state': _choice(SOURCE_STATES if inspect_source else ('NOT_REQUESTED',))})
    rules += (
        'Match each active prior ID at most once using dated images, motion receipts and current pixels. Missing old IDs are normal. '
        'NEW means an observed instance without a matching ID in active_history. Previously visible unselected batch inputs '
        'may still lack IDs. Use NO_BIND for genuinely ambiguous identity or an item in the receiving bin. '
        'The head view establishes left/right. The wrist name does not identify a bin. '
        'Assign groups to requested roles according to source, containment and order. For a collection rank eligible inputs '
        'only, best pick first. Exclude the receiving bin contents. Keep a once-bound role matched to the same old ID. '
        'When checking the landing of a specific target, look for its moved ID anywhere. An absent or ambiguous role has an empty list. '
        'HAS_MATCH means a source target is visible even if it cannot be localized. EMPTY_CONFIRMED requires the entire '
        'source to be visible and empty of matching inputs. Otherwise use NOT_COVERED. Use NOT_REQUESTED when source inspection is off.')
    state = {'instruction': instruction, 'task': task.model_dump(mode='json'), 'roles': [
        s.model_dump(mode='json') for s in selectors], 'previous_bindings': bound_refs,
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
        schema['properties']['landing'] = _record({'group': {'type': 'string'} if categories else _choice([*named_groups, 'NONE']),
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
    payload = {'model': client.model, 'reasoning': {'effort': client.reasoning_effort},
               'input': [{'role': 'developer', 'content': [_text(rules)]}, {'role': 'user', 'content': content}],
               'text': {'format': {'type': 'json_schema', 'name': purpose, 'strict': True, 'schema': schema}}}

    def parse(body, evidence):
        if body.get('status') != 'completed':
            raise VisualDecisionError('responses_scene_assignment_incomplete', evidence=evidence)
        raw = ''.join(p['text'] for m in body.get('output', ()) for p in m.get('content', ()) if p.get('type') == 'output_text')
        answer = json.loads(raw)
        Draft202012Validator(schema).validate(answer)
        current = _located_groups(answer, categories, evidence) if categories else boxes
        if categories:
            answer.update(reject=[], hold=[], camera_boxes=[row.model_dump(mode='json') for row in current.values()])
        names, used_ids = set(), set()
        accounted = [*answer['reject'], *answer['hold']]
        for row in answer['groups']:
            name, members, old = row['group'], row['members'], row['history']
            if name in names or not members or not set(members) <= current.keys():
                raise VisualDecisionError('invalid_responses_instance_group', evidence=evidence)
            if len({current[k].camera_id for k in members}) != len(members) or len({current[k].scene_quote for k in members}) != 1:
                raise VisualDecisionError('incompatible_responses_group_members', evidence=evidence)
            if old in used_ids:
                raise VisualDecisionError('duplicate_responses_history_assignment', evidence=evidence)
            if old in entities:
                used_ids.add(old)
            names.add(name)
            accounted.extend(members)
        if sorted(accounted) != sorted(current):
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
            row['proposals'] = [current[k].proposal_id for k in row['members']]
        if landing:
            verdict = answer['landing']
            if (verdict['group'] != 'NONE' and verdict['group'] not in names
                    or verdict['verdict'] != 'not_confirmed' and (verdict['group'] not in names or verdict['camera'] == 'NONE')):
                raise VisualDecisionError('invalid_responses_landing_witness', evidence=evidence)
            answer['landing_context'] = landing
        return {**answer, 'purpose': purpose, 'request_hash': evidence['request_hash'], 'observation_id': capture['observation_id'],
                'generation': capture['generation']}

    return client.request(payload, capture, purpose, parse)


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
