"""Bind a three-camera exposure to task roles and history, locating instances when boxes are needed."""
import json
import re

import numpy as np
from PIL import Image
from jsonschema import Draft202012Validator

from ..perception.instances.image_masks import mask_box
from ..perception.instances.visual_input import draw_subject_annotations, image_content, image_part
from ..perception.errors import VisualDecisionError

CAMERAS = {'3': 'H', '2': 'L', '1': 'R'}
SOURCE_STATES = ('HAS_MATCH', 'EMPTY_CONFIRMED', 'NOT_COVERED', 'NOT_REQUESTED')


VIEW_RULE = (
    ' Give each instance a tight xyxy box around its visible portion in each CURRENT RGB, including '
    'objects cut by the image edge or viewed at an angle. Use null if absent. Never extrapolate hidden '
    'boundaries. Cropping and camera angle do not disqualify a target. ')


BIN_SITES = {'anyOf': [{'type': 'null'}, {'type': 'array', 'minItems': 4, 'maxItems': 4,
    'items': {'type': 'array', 'minItems': 2, 'maxItems': 2,
              'items': {'type': 'integer', 'minimum': 0, 'maximum': 1000}}}]}


SURVEY_RULE = (
    'Box ONLY the physical subjects explicitly named in the operator instruction. Restrict instances '
    'by role, side and source, retaining identified task objects after motion. Do not box other bins, '
    'liners, contents, furniture, supports or electronics solely because they are visible. '
    'Only link a support when it is also in scope. Other surfaces contribute anonymous head depth. '
    'Mark head_fragment true only when an occluder hides enough of the head view to make '
    'shape or pose measurement unreliable. Keep the visible boxes. Normal perspective is not occlusion. '
    'Task roles, quantities and source membership select only from this inventory. Omit robot '
    'parts, background furnishings and indistinguishable regions. '
    'For an unconstrained drop into a task destination bin on this triplet, give bin_sites on that '
    'bin group only: four distinct, ranked, well-separated free centers inside the visible opening '
    'in the CURRENT head image, [x,y] scaled to 0..1000 like its box. Otherwise use null, including '
    'uncertain or obstructed destinations. This does not affect the verdict of the preceding action. ')


CAD_RULE = (
    'Choose cad_asset_id per physical instance by comparing CURRENT visible shape and kind with the '
    'canonical known_assets visible_signature fields. If exactly one signature matches, return its ID even if '
    'the prompt gives no model code. Use visible gross features. Do not require hidden faces, tiny details '
    'or identical viewpoint. Multiple objects can share a model. Use null for tables, unbound groups, '
    'no match or ambiguity. Never match by color, category or the word CAD alone.')


SUPPORT_RULE = (
    ' For each possible pickup (including dropped items and new products), use CURRENT pixels only for '
    'immediate support: in its bin or on the surface it directly rests on. Never cite a table under a bin. '
    'Null if unclear, ungrouped or irrelevant. Do not infer support from task, action or history. ')


def _support_schema(reference):
    return {'anyOf': [_record({'relation': _choice(('in', 'on')), **reference}), {'type': 'null'}]}


BOXED_OBJECT_RULE = (
    'The xy points (0..1000) in receiving_bin_interiors locate the bins. Separate the requested bin from requested contents. '
    'Keep identifiable deliveries with their original IDs. Contents of the requested destination are not source inputs.')

DELIVERY_RULE = (
    ' Group visible delivery_ids with their original ID, even on empty source. NO_BIND if ambiguous. '
    'Never infer identity from a receipt alone, issue a new ID, pick or count a delivery as input.')


def boxed_object_hints(capture, regions):
    """Locate the recorded receiving bins in this exposure without looking for their contents."""
    from ..perception.geometry.projection import project_samples

    by_bin = {}
    for entry in regions:
        identifier = entry['destination_id']
        if identifier in by_bin:
            continue
        region = entry.get('placement_region') or {}
        bounds = entry.get('container_geometry') or {}
        polygon = region.get('polygon_world_xy_m')
        if not polygon or region.get('floor_z_m') is None or not bounds.get('maximum_world_m'):
            continue
        center = [sum(axis) / len(polygon) for axis in zip(*polygon)]
        samples = [[x, y, z] for x, y in [center, *polygon]
                   for z in (region['floor_z_m'], bounds['maximum_world_m'][2])]
        centers = {}
        for camera, view in capture['views'].items():
            _, rows, cols, _ = project_samples(samples, view)
            if len(rows):
                height, width = view['depth_m'].shape
                centers[camera] = [round(1000 * cols.mean() / width), round(1000 * rows.mean() / height)]
        if centers:
            by_bin[identifier] = centers
    return list(by_bin.values())


def _record(fields):
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}


def _array(item):
    return {'type': 'array', 'items': item}


def _choice(values):
    return {'type': 'string', 'enum': list(values)} if values else {'type': 'string'}


def visible_category_schema():
    text = {'type': 'string'}
    return _record({'scene_quote': text, 'kind': _choice(('object', 'bin', 'table')),
                    'color': text, 'segmentation_prompt': text})


def _text(value):
    return {'type': 'input_text', 'text': value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(',', ':'))}


def _identity_context(entity):
    # Dated images establish identity. The full release transform and joint samples stay in memory.
    identity = {k: entity[k] for k in ('description', 'color', 'kind', 'current_region') if entity.get(k)}
    receipt = entity.get('last_motion_receipt')
    if receipt:
        motion = {k: receipt[k] for k in ('kind', 'arm', 'feedback_time_s') if receipt.get(k) is not None}
        destination = (receipt.get('evidence') or {}).get('destination_id')
        if destination:
            motion['destination_id'] = destination
        identity['last_motion_receipt'] = motion
    return identity


def _history(content, reference, entities, table_ids):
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
    # A wrist showing only the same historical table adds no object identity.
    # Keep every current camera, all object views and any wrist-only table reference.
    for (frame, camera), (stamp, rgb, masks, boxes) in images.items():
        if camera != '3' and (frame, '3') in images:
            head_boxes = images[frame, '3'][3]
            if boxes.keys() <= head_boxes.keys() & table_ids:
                continue
        content.extend([_text({'historical_frame': frame, 'time': stamp, 'camera': camera, 'ids': list(boxes)}),
                        image_part(draw_subject_annotations(rgb, masks, boxes))])


def named_assets(text, known_assets):
    """Only complete catalog IDs or source aliases are explicit instructions."""
    return [code for code in known_assets
            if re.search(r'(?<![A-Za-z0-9_])' + re.escape(code) + r'(?![A-Za-z0-9_])', text)]


def catalog_references(asset_ids, *, thumbnail=False):
    """One model reference per canonical CAD ID, separate from all current camera evidence."""
    from ..cad.catalog import CadCatalog

    if not asset_ids:
        return []
    catalog = CadCatalog.from_file()
    content = []
    for asset_id in asset_ids:
        asset = catalog.record(asset_id)
        metadata = {'modality': 'catalog_reference', 'reference': asset['asset_id'],
                    'appearance': asset['description'], 'scope': 'appearance only, no scene position or identity'}
        preview = catalog.preview(asset)
        if preview is None:
            content.append(_text(metadata))
            continue
        if thumbnail:
            preview = Image.fromarray(preview)
            preview.thumbnail((936, 416), Image.Resampling.LANCZOS)
        content.extend(image_content(preview, **metadata))
    return content


def initial_inventory_schema(definitions, entities):
    """One physical instance can describe several independently visible camera boxes."""
    box = {'type': 'array', 'items': {'type': 'integer', 'minimum': 0, 'maximum': 1000},
           'minItems': 4, 'maxItems': 4}
    definitions['InitialImageBox'] = box
    box_ref = {'$ref': '#/$defs/InitialImageBox'}
    nullable_box = {'anyOf': [box_ref, {'type': 'null'}]}
    definitions['InitialCameraView'] = {'anyOf': [box_ref, {'type': 'null'},
        _record({'bbox': nullable_box, 'description': {'type': 'string'}})]}
    fields = {'scene_index': {'type': 'integer', 'minimum': 1}, 'instance': {'type': ['integer', 'null'], 'minimum': 1},
              'description': {'type': 'string'}, 'views': _record(dict.fromkeys(CAMERAS, {'$ref': '#/$defs/InitialCameraView'}))}
    fields['cad_asset_id'] = {'$ref': '#/$defs/InitialCadAsset'}
    fields['head_fragment'] = {'type': 'boolean'}
    fields['bin_sites'] = BIN_SITES
    fields['support'] = _support_schema({key: {'type': 'integer', 'minimum': 1}
                                         for key in ('scene_index', 'instance')})
    if entities:
        fields['history'] = _choice([*entities, 'NEW', 'NO_BIND'])
    return _record(fields)


def initial_hold_schema():
    group = _record({k: {'type': 'integer', 'minimum': 1} for k in ('scene_index', 'instance')})
    return {'anyOf': [{'type': 'null'}, _record({'clause': {'type': 'string'}, 'source_covered': {'type': 'boolean'},
            'count': {'type': 'integer', 'minimum': 0, 'maximum': 1024}, 'groups': _array(group)})]}


def expand_initial_inventory(groups, selectors, initial_hold):
    """Convert class-local instance numbers to frame-wide IDs for normal validation."""
    # A class can cover both bins even when the instruction selects only one.
    requested = {(s['scene_index'], n) for s in selectors for n in s['instances']}
    if initial_hold:
        requested.update((g['scene_index'], g['instance']) for g in initial_hold['groups'])
    groups = [g for g in groups if (g['scene_index'], g['instance']) in requested]
    rows = []
    instance_ids, histories, models, fragments, sites = {}, {}, {}, {}, {}
    for group in groups:
        instance = group['instance']
        if instance is not None:
            instance = instance_ids.setdefault((group['scene_index'], instance), len(instance_ids) + 1)
            if models.setdefault(instance, group['cad_asset_id']) != group['cad_asset_id']:
                raise ValueError('conflicting_initial_instance_cad')
            if fragments.setdefault(instance, group['head_fragment']) != group['head_fragment']:
                raise ValueError('conflicting_initial_instance_visibility')
            sites[instance] = group['bin_sites']
            history = group.get('history', 'NEW')
            if histories.setdefault(instance, history) != history:
                raise ValueError('conflicting_initial_instance_history')
        if all(group['views'][camera] is None for camera in CAMERAS):
            raise ValueError('initial_inventory_group_requires_view')
        for camera in CAMERAS:
            view = group['views'][camera]
            if view is None:
                continue
            box = view['bbox'] if isinstance(view, dict) else view
            rows.append({'camera_id': camera, 'bbox': [v / 1000 for v in box] if box is not None else None,
                         'description': view['description'] if isinstance(view, dict) else group['description'],
                         'instance': instance, 'scene_index': group['scene_index']})
    for selector in selectors:
        keys = [(selector['scene_index'], number) for number in selector['instances']]
        if any(key not in instance_ids for key in keys):
            raise ValueError('unknown_initial_role_instance')
        selector['instances'] = [instance_ids[key] for key in keys]
    if initial_hold is not None:
        keys = [(group['scene_index'], group['instance']) for group in initial_hold['groups']]
        if any(key not in instance_ids for key in keys):
            raise ValueError('unknown_initial_counted_instance')
        initial_hold['groups'] = [f'g{instance_ids[key]}' for key in keys]
    supports = {}
    for group in groups:
        link = group['support']
        if group['instance'] is None:
            if link is not None:
                raise ValueError('unbound_initial_instance_support')
            continue
        number = instance_ids[group['scene_index'], group['instance']]
        if link is not None:
            ref = instance_ids.get((link['scene_index'], link['instance']))
            if ref is None:
                raise ValueError('unknown_initial_support_instance')
            link = {'relation': link['relation'], 'group': f'g{ref}'}
        if supports.setdefault(number, link) != link:
            raise ValueError('conflicting_initial_instance_support')
    return rows, histories, supports, models, fragments, sites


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
            if not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
                raise VisualDecisionError('invalid_responses_camera_box', evidence=evidence)
            counts[camera] += 1
            label = prefix + str(counts[camera])
            boxes[label] = SceneProposal(proposal_id='view-' + label, camera_id=camera, scene_quote=subject.scene_quote,
                bbox=[v / 1000 for v in bbox], description=subject.segmentation_prompt)
            group['members'].append(label)
    return boxes


def _validate_assignment(answer, current, selector_map, entities, inspect_source, evidence, delivery_ids):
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
    links = {row['group']: row['support']['group'] for row in answer['groups'] if row['support']}
    checked = set()
    for name in links:
        path = set()
        while name not in checked and name in links:
            if name in path or links[name] not in categories:
                raise VisualDecisionError('invalid_responses_support_group', evidence=evidence)
            path.add(name)
            name = links[name]
        checked.update(path)
    if sorted(accounted) != sorted(current):
        raise VisualDecisionError('responses_box_accounting_mismatch', evidence=evidence)
    reserved = {row['group'] for row in answer['groups'] if row['history'] in delivery_ids}
    for key, assigned in answer['selector_groups'].items():
        if selector_map[key].selection.role == 'target' and reserved.intersection(assigned):
            raise VisualDecisionError('delivered_instance_selected_for_pickup', evidence=evidence)
        if not set(assigned) <= categories.keys() or len(set(assigned)) != len(assigned):
            raise VisualDecisionError('invalid_responses_role_group', evidence=evidence)
        if any(categories[name] != selector_map[key].scene_quote for name in assigned):
            raise VisualDecisionError('role_instance_category_mismatch', evidence=evidence)
        if selector_map[key].selection.binding_mode == 'once' and len(assigned) > 1:
            raise VisualDecisionError('ambiguous_responses_single_role', evidence=evidence)
    if any(row['history'] == 'NO_BIND' and any(row['group'] in names for names in answer['selector_groups'].values())
           for row in answer['groups']):
        raise VisualDecisionError('unbound_instance_assigned_to_role', evidence=evidence)
    if inspect_source and answer['source_state'] == 'NOT_REQUESTED':
        raise VisualDecisionError('source_survey_not_answered', evidence=evidence)
    if answer['source_state'] == 'EMPTY_CONFIRMED' and any(answer['selector_groups'][s.ref]
            for s in selector_map.values() if s.selection.role == 'target'):
        raise VisualDecisionError('responses_nonempty_source_declared_empty', evidence=evidence)
    for row in answer['groups']:
        row['proposals'] = [current[k].proposal_id for k in row['members']]


def initial_scene_assignment(plan, capture, evidence, box_instances, role_instances, histories, entities,
                             source_state, source_match_count, initial_hold, supports, models, fragments, sites, known_assets, delivery_ids):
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
            group = groups.setdefault(name, {'group': name, 'history': histories[number],
                                              'members': [], 'support': supports[number], 'head_fragment': fragments[number],
                                              'bin_sites': sites[number]})
            group['members'].append(key)
    declarations = {d.scene_quote: d for d in plan.declared_objects}
    explicit_models = {}
    for role, numbers in zip(plan.task_selectors, role_instances, strict=True):
        codes = named_assets(role.instruction_quote, known_assets)
        for code in codes:
            record = known_assets[code]
            if declarations[role.scene_quote].kind in record['kinds']:
                for number in numbers:
                    if explicit_models.setdefault(number, record['asset_id']) != record['asset_id']:
                        raise VisualDecisionError('ambiguous_instruction_cad_binding', evidence=evidence)
    for number, model in models.items():
        group = groups.get(f'g{number}')
        if group is None:
            continue
        subject = declarations[current[group['members'][0]].scene_quote]
        # A catalog code quoted by the operator takes precedence over visual similarity.
        explicit = explicit_models.get(number) or subject.asset_id
        if explicit:
            model = known_assets[explicit]['asset_id']
        if model and subject.kind not in known_assets[model]['kinds']:
            raise VisualDecisionError('cad_subject_kind_mismatch', evidence=evidence)
        prior = entities.get(group['history'], {}).get('asset_id')
        if prior and model and prior != model:
            raise VisualDecisionError('instance_cad_binding_conflict', evidence=evidence)
        group.update(cad_asset_id=model, asset_source='instruction' if explicit else 'responses_initial_scene')
    roles = {s.ref: [f'g{n}' for n in numbers] for s, numbers in zip(plan.task_selectors, role_instances, strict=True)}
    survey = plan.task.scope == 'all'
    if not survey and source_state != 'NOT_REQUESTED':
        raise VisualDecisionError('unexpected_initial_source_survey', evidence=evidence)
    answer = {'groups': list(groups.values()), 'hold': held, 'reject': [], 'selector_groups': roles,
              'source_state': source_state, 'source_match_count': source_match_count, 'initial_hold': initial_hold,
              'request_hash': evidence['request_hash'], 'purpose': evidence['stage'],
              'observation_id': capture['observation_id'], 'generation': capture['generation']}
    # A new task can explicitly take a previous delivery from its observed source.
    targets = {name for s in plan.task_selectors if s.selection.role == 'target' for name in roles[s.ref]}
    sources = set(roles.get(plan.task.source_ref, ()))
    selected = {g['history'] for g in groups.values() if g['group'] in targets and g['history'] in delivery_ids
                and (g.get('support') or {}).get('group') in sources}
    _validate_assignment(answer, current, {s.ref: s for s in plan.task_selectors}, entities, survey, evidence,
                         set(delivery_ids) - selected)
    answer['reselected_ids'] = sorted(selected)
    return answer


def scene_assignments(client, capture, rows, entities, reference, selectors, *, instruction, task, bound_refs,
                      inspect_source, post_release, trigger, subjects=(), empty_source_finishes=False, collection_census=False):
    boxes = {}
    for camera, prefix in CAMERAS.items():
        for n, row in enumerate(row for row in rows if row.camera_id == camera and row.bbox):
            boxes[f'{prefix}{n + 1}'] = row
    selector_map = {s.ref: s for s in selectors}
    named_groups = [f'g{i + 1}' for i in range(len(boxes))]
    categories = {f'c{i + 1}': subject for i, subject in enumerate(subjects)}
    product = reference.get('current_unpack_product') or {}
    before = reference.get('before_unpack')
    verify_unpack = product.get('verify_result') is True
    history = _choice([*entities, 'NEW', 'NO_BIND'])
    first_assignment = not categories and not entities
    if verify_unpack and (before is None or not categories):
        raise VisualDecisionError('unpack_reference_frame_mismatch')
    if categories:
        group_name = {'type': 'string', 'pattern': '^g[1-9][0-9]*$'}
        bbox = {'type': ['array', 'null'], 'items': {'type': 'integer', 'minimum': 0, 'maximum': 1000},
                'minItems': 4, 'maxItems': 4}
        group_fields = {'category': _choice(categories),
                        'views': _record(dict.fromkeys(CAMERAS, bbox)), 'head_fragment': {'type': 'boolean'}}
        models = {k: v for k, v in client.known_assets.items() if k == v['asset_id'] and v['kinds']}
        group_fields['cad_asset_id'] = ({'anyOf': [_choice(models), {'type': 'null'}]} if models else {'type': 'null'})
        group_fields['history'] = history
        group_fields['bin_sites'] = BIN_SITES
        if entities:
            group_fields['position_changed'] = {'type': 'boolean'}
        group_fields['support'] = _support_schema({'group': group_name})
        group = _record(group_fields)
        fields = {'groups': _array(group)}
        rules = (
            SURVEY_RULE + CAD_RULE +
            ' Use CURRENT full RGB only for current facts. Survey visible known instances even for an action '
            'review. Do not infer removal from occlusion. Include all plausible matches when uncertain. '
            'Use only supplied category codes. Each group must match a task role or known task ID. '
            'For unpack review also include comparison workpieces as specified below. '
            'For an existing ID mark position_changed only on positive evidence of movement since the '
            'dated reference. A new viewpoint, occlusion and a missing box cannot establish movement. '
            'One group per physical instance. One view suffices for identity. '
            'Use integer box coordinates (0..1000). ' + VIEW_RULE)
        if empty_source_finishes:
            rules += ('Inspect the entire source. On EMPTY_CONFIRMED still locate visible instances, '
                      'including deliveries and their containers for the collision scene. ')
        purpose = 'locate_and_assign_instances'
    else:
        group_name = _choice(named_groups)
        members = _array(_choice(boxes))
        group_fields = {'members': members, 'support': _support_schema({'group': group_name})}
        if not first_assignment:
            group_fields['history'] = history
        group = _record(group_fields)
        fields = {'groups': _array(group), 'reject': _array(_choice(boxes)), 'hold': _array(_choice(boxes))}
        rules = (
            'Group the current numbered boxes that show the same physical instance. A singleton is valid. '
            'Each label occurs exactly once in members, reject (false detection) or hold (ambiguous). '
            'Use at most one supplied box per camera per group. A target without a supplied box cannot be assigned. ')
        purpose = 'scene_identity_and_roles'
    fields['selector_groups'] = _record({s: _array(group_name) for s in selector_map})
    delivery_ids = reference.get('delivery_ids', ())
    recovery_id = reference.get('recovery_target_id')
    if recovery_id:
        rules += (f' The unfinished item {recovery_id} may now be outside its original source. Look across the '
                  'visible table and bins. Match this exact prior ID using the current images and dated '
                  'references. A shared color or proximity to the arm is insufficient. If indistinguishable, '
                  'use NO_BIND. Keep new objects and previously delivered items distinct. ')
    if inspect_source:
        fields['source_state'] = _choice(SOURCE_STATES[:3])
        if 'vla_unpack' in task.processing:
            rules += 'For unpacking, count intact packages only. Loose pink foam is not a remaining input. '
    if collection_census:
        fields['source_match_count'] = {'type': ['integer', 'null'], 'minimum': 0}
        rules += ('Count distinct matching inputs across CURRENT source views, including unboxable matches. '
                  'Exclude deliveries and items elsewhere. Return null on incomplete coverage or uncertain '
                  'total. Count independently of requested quantity and groups. Box every identifiable match. ')
    if verify_unpack:
        group_or_null = {'type': ['string', 'null'], 'pattern': '^g[1-9][0-9]*$'}
        purpose = 'verify_unpacking'
        comparison_fields = {
            'before_parts': _array(_record({'views': _record(dict.fromkeys(CAMERAS, bbox)),
                                           'current_group': group_or_null})),
            'new_product_group': group_or_null,
            'verdict': _choice(('PASS', 'FAIL', 'REOBSERVE')),
            'reason': {'type': 'string'}}
        rules += (' Compare the selected pink input in BEFORE_UNPACK with CURRENT images captured after confirmed policy stop. Viewpoints may differ. '
                  'When selected_input_xyxy is provided it marks this input in that BEFORE image in normalized coordinates. '
                  'PASS only if one newly exposed, separate black CAD workpiece from THIS input is visible '
                  'resting on the work table. Exclude pre-existing parts, bin contents and other packages. '
                  'Discarded pink foam may be visible anywhere or entirely absent. Neither is evidence for or '
                  'against success. Do not require seeing its removal. '
                  'FAIL only if this same workpiece is clearly still wrapped or only partly freed. '
                  'Use REOBSERVE for occlusion, uncertain identity, unclear tabletop location or no clear new part. '
                  'Elapsed time, a stop receipt and an expected effect do not establish success. '
                  'One clear wrist or head view is sufficient. ')
        fields['unpack_comparison'] = _record(comparison_fields)
        rules += (' In unpack_comparison first inventory every loose black workpiece visible in BEFORE_UNPACK, '
                  'including ones without an ID. For each, give its before boxes and its current g-number if '
                  'identifiable, even when other cameras now see it. Then name one current group as new_product_group '
                  'only if a separate exposed workpiece can be distinguished from those old parts, black fingers, '
                  'dark markings on the wrapping and bin contents. Otherwise return null. Camera motion, '
                  'occlusion or proximity to pink material alone cannot distinguish an old workpiece from a new one. '
                  'For PASS reserve this one group for registration. Set its history to NO_BIND and omit it '
                  'from all selector_groups. Never give it an input ID. If the table is a requested category, '
                  'include the table group and link the new part to it with support relation on. '
                  'For FAIL or REOBSERVE use null. NO_BIND without an explicit verified selection '
                  'never creates a product. Cite the decisive visible detail and camera in reason. ')
    sites = reference.get('departure_sites', {}) if categories else {}
    if sites:
        fields['departures'] = _array(_record({
            'entity_id': _choice(sites), 'camera_id': _choice(CAMERAS),
            'event': _choice(['carried_out', 'conveyed_out']), 'site_fully_visible_and_clear': {'type': 'boolean'},
            'outside_workspace': {'type': 'boolean'}, 'visible_evidence': {'type': 'string'}}))
        rules += (' Return departures=[] unless a current camera directly shows a previously delivered item '
                  'completely outside the robot work area after an external handoff or conveyor exit. '
                  'Its delivery site must be fully visible and clear in that same camera. Describe the direct '
                  'exit evidence. Absence, a clear source, an empty site alone, a move within the work area '
                  'or uncertainty never establish departure. Do not list a departed ID in current groups. ')
    schema = _record(fields)
    rules += SUPPORT_RULE + 'Use the current g-number of the support group in support.group. '
    rules += 'Groups are numbered g1, g2, ... by array position. Use those names in role lists. '
    if first_assignment:
        rules += 'There is no prior ID. Each group has a members list of labels. Hold ambiguous labels. Group identifiable contents separately from their bins. '
    if not first_assignment:
        rules += ('Match each active_history ID at most once using dated references, motion history and current '
                  'pixels. Keep known batch IDs. previous_bindings may include retired IDs. NEW is an identified '
                  'unmatched instance. Use NO_BIND for ambiguous IDs or reserved products and omit these from roles. ')
    if selectors:
        rules += ('Assign groups to roles by source, containment and order. Keep once-bound IDs. '
                  'Dated predicates identify an instance in that earlier view. Report only CURRENT support. '
                  'An absent or ambiguous role is []. Use the head convention for left/right, never the wrist '
                  'name. A wrist alone can identify a bin. For a receiving bin assign the bin itself, excluding '
                  'its contents from pickup and source count. Rank all eligible targets in selector_groups. ')
        if task.selection_order in ('left_to_right', 'right_to_left'):
            rules += 'Use current head-frame horizontal centers in the requested order, also for explicit counts. '
        elif task.selection_order == 'visual':
            rules += 'Prefer easy access for visual order. '
    if inspect_source:
        rules += ('HAS_MATCH means at least one visible source match, even if unlocalized. EMPTY_CONFIRMED '
                  'requires a fully visible source with no matches. Otherwise use NOT_COVERED. ')
    rules += 'Return compact JSON.'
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
        'active_history': {key: _identity_context(entity) for key, entity in entities.items()}}
    if reference.get('current_unpack_product'):
        state['current_unpack_product'] = product
        if not verify_unpack:
            rules += ('Locate the previously verified product using its current pixels and dated references. '
                      'Match its product_id once or leave it unmatched when uncertain. It can have moved. '
                      'Exclude other parts and receiving-bin contents from product selection. Do not rejudge unpacking or create a product. ')
        if product.get('transfer_destination_id'):
            rules += ('Give the product boxes and its immediate support. Separately locate transfer_destination_id '
                      'in each current view where visible, using its existing ID. For an unconstrained drop, give '
                      'bin_sites for this destination if visible and clear, even before a new product ID is assigned. '
                      'Do not judge delivery or '
                      'select another input now. ')
    if sites:
        state['departure_sites'] = sites
    if delivery_ids:
        state['delivery_ids'] = delivery_ids
        rules += DELIVERY_RULE
    if categories:
        state['known_assets'] = models
        state['categories'] = {key: {'phrase': s.scene_quote, 'appearance': s.segmentation_prompt, 'color': s.color,
                                     'kind': s.kind} for key, s in categories.items()}
        regions = reference.get('completed_box_regions', ())
        if regions:
            state['receiving_bin_interiors'] = boxed_object_hints(capture, regions)
            rules += ' ' + BOXED_OBJECT_RULE
    if verify_unpack or 'placement_review' in reference:
        state['review_context'] = reference['review_context']
        rules += (' Review only the current effect and the explicit questions. confirmed is dated history, '
                  'not evidence of current position. input_goal belongs to this specific input and its products. '
                  'Use CURRENT images to associate each visible delivery with its own ID and immediate support. '
                  'Use downstream requirements to locate needed objects, supports and destinations in this same '
                  'frame. Keep deliveries out of source roles even when referenced by a later transfer. '
                  'Never infer a fresh fact from a planned action, choose a route, treat a later goal as due now '
                  'or assume the current effect succeeded. The program resolves event ordinals and action order. ')
    review_key = 'task_conditions' if verify_unpack else 'placement_review'
    review = reference.get(review_key)
    if review:
        state[review_key] = {k: review[k] for k in ('subject', 'questions', 'condition_subjects')
                                     if review.get(k)}
        rules += (' Answer all questions on CURRENT images, including when the source is empty. '
                  'For placement and input_on_table use PASS for confirmed, FAIL for clearly contradicted, '
                  'REOBSERVE for insufficient evidence. For other conditions use yes, no or unknown. ')
        if not verify_unpack:
            rules += (' Use placement_review.subject for this transfer even when task names a later destination. '
                      'If placement is PASS, include the same released ID as history '
                      'of one current group, with boxes in every identifiable view. Reserve it for review, '
                      'never for source selection. If it cannot be identified answer REOBSERVE. ')
    content = [_text(state)]
    reference_ids = set(entities)
    if review and not verify_unpack:
        reference_ids.add(review['subject']['target_id'])
    _history(content, reference, reference_ids, {key for key, entity in entities.items() if entity.get('kind') == 'table'})
    if verify_unpack:
        content.extend(catalog_references([product['asset_id']]))
    if before is not None:
        for camera in CAMERAS:
            content.extend([_text({'before_unpack_camera': camera, 'frame': before['observation_id'],
                                   'input_entity_id': state['current_unpack_product']['input_entity_id'],
                                   'selected_input_xyxy': before.get('input_boxes', {}).get(camera)}),
                            image_part(before['rgb'][camera])])
    for camera in CAMERAS:
        selected = {k: r for k, r in boxes.items() if r.camera_id == camera}
        rgb = capture['views'][camera]['rgb']
        if selected:
            rgb = draw_subject_annotations(rgb, {}, {k: r.bbox for k, r in selected.items()})
        content.extend([_text({'current_camera': camera, 'frame': capture['observation_id'],
                               'labels': {k: r.scene_quote for k, r in selected.items()}}),
                        image_part(rgb)])
    if review:
        checks = {q['name']: _choice(('PASS', 'FAIL', 'REOBSERVE') if q['name'] in ('placement', 'input_on_table')
                                     else ('yes', 'no', 'unknown')) for q in review['questions']}
        schema = _record({'scene': schema, 'visual_checks': _record(checks)})

    payload = {'reasoning': {'effort': client.reasoning_effort},
               'input': [{'role': 'developer', 'content': [_text(rules)]}, {'role': 'user', 'content': content}],
               'text': {'format': {'type': 'json_schema', 'name': purpose, 'strict': True, 'schema': schema}}}

    def parse(body, evidence):
        if body.get('status') != 'completed':
            raise VisualDecisionError('responses_scene_assignment_incomplete', evidence=evidence)
        raw = ''.join(p['text'] for m in body.get('output', ()) for p in m.get('content', ()) if p.get('type') == 'output_text')
        answer = json.loads(raw)
        Draft202012Validator(schema).validate(answer)
        if review:
            from .visual_contracts import condition_result
            from ..task_graph.decisions import JudgmentRequest

            questions = [JudgmentRequest.model_validate(q) for q in review['questions']]
            checks = condition_result(questions, answer['visual_checks'], evidence)
            checks['condition_subjects'] = review['condition_subjects']
            answer = answer['scene']
            answer[review_key] = checks
        if not inspect_source:
            answer['source_state'] = 'NOT_REQUESTED'
        if first_assignment:
            for row in answer['groups']:
                row['history'] = 'NEW'
        for index, row in enumerate(answer['groups'], start=1):
            row['group'] = f'g{index}'
            if categories:
                model = row.pop('cad_asset_id')
                subject = categories[row['category']]
                previous = entities.get(row['history'], {})
                if row.get('position_changed') and not previous:
                    raise VisualDecisionError('movement_requires_known_instance', evidence=evidence)
                if row['history'] == 'NO_BIND':
                    continue
                explicit = client.known_assets.get(subject.asset_id, {}).get('asset_id')
                asset = explicit or model
                if (subject.asset_id and not explicit) or (asset and subject.kind not in models.get(asset, {}).get('kinds', ())):
                    raise VisualDecisionError('cad_subject_kind_mismatch', evidence=evidence)
                if asset and previous.get('asset_id') and previous['asset_id'] != asset:
                    raise VisualDecisionError('instance_cad_binding_conflict', evidence=evidence)
                if asset and not previous.get('asset_id'):
                    source = 'instruction' if explicit else 'responses_scene_assignment'
                    row.update(cad_asset_id=asset, asset_source=source)
        if verify_unpack:
            comparison = answer['unpack_comparison']
            groups_by_name = {g['group']: g for g in answer['groups']}
            old_groups = [p['current_group'] for p in comparison['before_parts'] if p['current_group'] is not None]
            before_views = [p['views'] for p in comparison['before_parts']]
            valid_old = (len(set(old_groups)) == len(old_groups) and set(old_groups) <= groups_by_name.keys()
                         and all(any(views.values()) for views in before_views)
                         and all(box[0] < box[2] and box[1] < box[3]
                                 for views in before_views for box in views.values() if box))
            choice = comparison['new_product_group']
            group = groups_by_name.get(choice)
            verified = (comparison['verdict'] == 'PASS' and valid_old and group is not None
                        and choice not in old_groups and group['history'] == 'NO_BIND'
                        and categories[group['category']].asset_id == product['asset_id']
                        and any(group['views'].values()))
            # A table may be visible without being a named task entity. In that case
            # its location is part of the verdict, with no new object to register.
            tables = {key for key, subject in categories.items() if subject.kind == 'table'}
            support = (group or {}).get('support')
            if tables or support:
                verified = (verified and support is not None and support['relation'] == 'on'
                            and groups_by_name.get(support['group'], {}).get('category') in tables)
            comparison['accepted_group'] = choice if verified else None
        if categories:
            # Motion surveys can refresh known IDs, but cannot register an unrelated lookalike
            # or pre-empt the reviewer's decision about a new product.
            requested = {name for names in answer['selector_groups'].values() for name in names}
            if verify_unpack:
                requested.update(old_groups)
                requested.add(choice)
            answer['groups'] = [g for g in answer['groups']
                                if g['history'] in entities or g['group'] in requested]
        current = _located_groups(answer, categories, evidence) if categories else boxes
        if categories:
            answer.update(reject=[], hold=[], camera_boxes=[row.model_dump(mode='json') for row in current.values()])
        _validate_assignment(answer, current, selector_map, entities, inspect_source, evidence, delivery_ids)
        return {**answer, 'purpose': purpose, 'request_hash': evidence['request_hash'], 'observation_id': capture['observation_id'],
                'generation': capture['generation']}

    return client.request(payload, capture, purpose, parse, model_call=trigger)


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
            unmeasured = [name for name in names if name not in group_ids]
            if unmeasured or len(set(ranked)) != len(ranked):
                missing.append({'proposal': {'ref': ref, 'scene_quote': selector.scene_quote},
                                'reason': 'collection_member_not_uniquely_measured',
                                'unmeasured_groups': unmeasured, 'measured_ids': ranked})
            identifiers[ref] = ranked
        if rule.role == 'target':
            membership.update(dict.fromkeys(ranked, 'required'))
    return {'identifiers': identifiers, 'membership': membership, 'unresolved_proposals': missing}
