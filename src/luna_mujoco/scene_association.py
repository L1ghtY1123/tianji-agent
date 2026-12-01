"""Associate each new exposure with the experiment's permanent IDs through Decisions."""
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .association_geometry import CROSS_VIEW_TOLERANCE_M
from .core.grounding import HistoryMatch
from .current_instances import group_current_candidates
from .decision_conditions import parse_answers
from .delivery_tracking import last_delivery
from .head_relations import head_position_text
from .raw_visual_input import capture_content, subject_detail_content
from .temporal_geometry import release_changes_in_view, unchanged_mask_rgbd
from .visual_api import VisualDecisionError
from .visual_identity import choice, mask_box


def _details(frame, masks, label, role):
    best = max(masks, key=lambda camera: np.count_nonzero(masks[camera]))
    return subject_detail_content(frame, best, label, masks[best], role=role)


def recorded_moves(entities, capture):
    """Provide executed manipulations before the new image, including releases awaiting landing."""
    moves = {}
    for identifier, entity in entities.items():
        motion = entity.get('last_motion_receipt') or {}
        stamp = motion.get('feedback_time_s')
        if (motion.get('entity_id') != identifier or motion.get('source') != 'robot_feedback'
                or motion.get('kind') != 'release_commanded' or motion.get('generation') != capture['generation']
                or not isinstance(stamp, (float, int)) or not np.isfinite(stamp) or stamp >= capture['time']):
            continue
        move = {k: motion[k] for k in ('entity_id', 'kind', 'arm', 'generation', 'feedback_time_s')}
        move['description'] = entity.get('description')
        held = motion.get('evidence', {}).get('carried_geometry_at_open') or {}
        if held.get('grasp_verification_observation_id') and held.get('source_observation_id'):
            move['carried_geometry_at_open'] = {k: held[k] for k in ('source_observation_id',
                'grasp_verification_observation_id', 'object_reference_world_m', 'source', 'scope') if k in held}
        delivery = last_delivery(entity)
        if delivery:
            move['transfer'] = delivery[0]
        moves[identifier] = move
    return moves


def release_offsets(current, moves):
    bounds = np.asarray(current['visible_bounds_world_m'], float)
    center = bounds.mean(axis=0)[:2]
    result = {}
    for identifier, move in moves.items():
        position = np.asarray(move.get('carried_geometry_at_open', {}).get('object_reference_world_m', []), float)
        if position.shape == (3,) and np.isfinite(position).all():
            result[identifier] = round(float(np.linalg.norm(center-position[:2])), 3)
    return result


def _comparison(capture, members, priors, references, stationary, moves):
    """Show the one current subject and the dated alternatives in the same camera coordinates."""
    masks = {row['camera_id']: row['silhouette_mask'] for row in members}
    row = members[0]
    current = {'description': row['prompt'], 'declared_color': row['color'],
               'visible_bounds_world_m': row['depth_evidence']['visible_bounds_world_m']}
    if '3' in masks:
        current['head_bbox'] = mask_box(masks['3'])
        box = current['head_bbox']
        current['head_position'] = head_position_text([box[:2], box[2:]])
    prior_rows, alternatives, content, heads, recent_moves = {}, [], [], {}, {}
    for identifier, entity in priors.items():
        dated = references.get(identifier) or {}
        details = {k: entity[k] for k in ('description', 'color', 'last_position_measurement') if entity.get(k)}
        original = (entity.get('initial_reference') or {}).get('declaration') or {}
        initial = entity.get('initial_reference') or {}
        details['initial_description'] = original.get('prompt')
        details['initial_observation'] = {k: initial[k] for k in ('reference_observation_id', 'capture_time_s',
            'position_world_m', 'visible_bounds_world_m', 'head_bounds') if k in initial}
        prior_rows[identifier] = details
        same_world = dated.get('generation') == capture['generation'] or (
            stationary.get('source') == 'stationary_acknowledged_stop'
            and stationary.get('reference_generation') == dated.get('generation')
            and stationary.get('reference_observation_id') == dated.get('observation_id')
            and stationary.get('observation_id') == capture['observation_id']
            and stationary.get('generation') == capture['generation'])
        old = {cam: v['mask'] for cam, v in dated.get('views', {}).items()
               if 'rgb' in v and v.get('mask') is not None and np.any(v['mask'])}
        if not same_world or not old or dated.get('time') is None or dated['time'] > capture['time']:
            details['reference_status'] = 'no eligible dated image'
            continue
        details['unchanged_mask_rgbd_views'] = [m['camera_id'] for m in members if unchanged_mask_rgbd(m, dated)]
        if '3' in old:
            details['head_bbox'] = mask_box(old['3'])
            before, now = dated['views']['3'], capture['views'].get('3', {})
            details['same_head_viewpoint'] = (before.get('intrinsics') == now.get('intrinsics')
                and 'T_world_camera' in before and 'T_world_camera' in now and np.allclose(
                    before['T_world_camera'], now['T_world_camera'], atol=1e-6, rtol=0))
            _, annotated = heads.setdefault(dated['observation_id'], (dated, {}))
            annotated['ID' + identifier] = old['3']
        description = entity.get('description') or entity.get('kind', '')
        box = details.get('head_bbox')
        if box:
            description += '，历史' + head_position_text([box[:2], box[2:]])
        overlap_views = details['unchanged_mask_rgbd_views']
        description += '；与 CURRENT 同位姿比对达到轮廓、颜色、深度重合的相机为' + ('、'.join(overlap_views) or '无')
        move = moves.get(identifier)
        if move and dated['time'] <= move['feedback_time_s'] < capture['time']:
            recent_moves[identifier] = move
            changes = {}
            for member in members:
                cam = member['camera_id']
                evidence = release_changes_in_view(dated['views'].get(cam, {}), member['view'], member['silhouette_mask'])
                if evidence:
                    changes[cam] = evidence
            details['changes_at_previous_and_new_locations'] = changes
            description += '，有本次搬运回执'
        alternatives.append({'value': identifier, 'description': '历史 ID ' + identifier + '，' + description})
        content.extend(_details(dated, old, 'ID' + identifier, 'dated_reference'))
        first = dated.get('first_confirmed_frame') or {}
        if (first.get('generation') == capture['generation'] and first.get('time') is not None
                and first['time'] < dated['time']):
            first_masks = {cam: v['mask'] for cam, v in first.get('views', {}).items()
                           if 'rgb' in v and v.get('mask') is not None and np.any(v['mask'])}
            if first_masks:
                content.extend(_details(first, first_masks, 'ID' + identifier, 'dated_reference'))
    if heads:
        for dated, annotated in heads.values():
            content.extend(capture_content({**dated, 'views': {'3': dated['views']['3']}},
                           masks={'3': annotated}, role='dated_reference'))
        if '3' in masks:
            content.extend(capture_content({**capture, 'views': {'3': capture['views']['3']}},
                                           masks={'3': {'CURRENT': masks['3']}}))
    content.extend(_details(capture, masks, 'CURRENT', 'current'))
    current['xy_distance_to_carried_reference_at_open_m'] = release_offsets(current, recent_moves)
    return {'current': current, 'dated_ids': prior_rows, 'recorded_transfers': recent_moves}, content, alternatives


def _ask(client, capture, group, members, priors, references, stationary, moves, *, existing_ids_only=False):
    records, matches = [], []
    name = 'temporal_' + group.group_id.rsplit(':', 1)[-1]
    ids = list(priors)
    existing_only = (existing_ids_only or group.geometry_evidence['correspondence_status'] == 'history_only'
                     or 'unconfirmed_additional_camera_id' in group.geometry_evidence)

    def ask(question, state, content):
        payload = {'model': 'gpt-6-luna', 'questions': [question], 'input': [{'role': 'user', 'content': [
            {'type': 'input_text', 'text': json.dumps(state, ensure_ascii=False)}, *content]}]}
        body, evidence = client.request(payload, capture, 'instance_temporal', lambda b, e: (b, e))
        values, answers = parse_answers(body, [question])
        value = values[question['name']]
        records.append({**evidence, 'answers': answers, 'identity_stage': 'temporal_assignment',
                        'current_group_id': group.group_id, 'selected_value': value})
        return value

    try:
        unresolved = False
        for start in range(0, len(ids), 2):
            batch = {i: priors[i] for i in ids[start:start+2]}
            state, content, options = _comparison(capture, members, batch, references, stationary, moves)
            if group.geometry_evidence['correspondence_status'] == 'history_only':
                state['current']['cross_view_evidence'] = '其他当帧视角的共同表面样本不足。可用本组视角比对历史 ID。'
            if len(options) != len(batch):
                return 'unknown', [*records, {'error': 'dated_identity_reference_missing', 'current_group_id': group.group_id}]
            location = state['current'].get('head_position') or '本帧头图中缺少定位'
            prompt = (f"CURRENT 是{state['current']['description']}，{location}。比较各选项中的历史位置和相机重合记录。"
                      '结合当前和历史图像、实测三维范围及实际搬运回执。'
                      'unchanged_mask_rgbd_views 表示同一相机位姿下轮廓、颜色和深度至少有80%逐像素重合。')
            if len(options) == 1:
                q = choice(name, prompt + '请选择同一历史 ID、有证据是另一件实物，或证据不足。',
                    [*options, {'value': 'physically_distinct', 'description': '有独立证据表明是两件实物'},
                     {'value': 'unconfirmed', 'description': '无法确认相同或不同'}])
                value = ask(q, state, content)
            else:
                q = choice(name, prompt + 'CURRENT 可唯一确认为本组哪个历史 ID？两者都无法确认时选 unconfirmed。',
                           [*options, 'unconfirmed'])
                value = ask(q, state, content)
                if value == 'unconfirmed':
                    distinguish = choice(name + '_distinct', '当帧实物与列出的两个历史实物是否均能明确区分？'
                        '仅缺少匹配证据或因遮挡无法对照，请选 unconfirmed。',
                        ['physically_distinct', 'unconfirmed'])
                    value = ask(distinguish, state, content)
            if value in batch:
                matches.append(value)
            elif value != 'physically_distinct':
                unresolved = True
        if len(matches) > 1:
            return 'unknown', [*records, {'error': 'multiple_positive_identity_matches', 'matches': matches}]
        if unresolved:
            return 'unknown', records
        if matches:
            return matches[0], records
        if existing_only:
            return 'unknown', [*records, {'reason': 'new_identity_requires_resolved_current_views',
                                         'current_group_id': group.group_id}]
        # Excluding a pair is distinct from confirming a new independent object.
        state, content, _ = _comparison(capture, members, priors, references, stationary, moves)
        state['excluded_dated_ids'] = ids
        q = choice(name + '_new', '结合图像、三维范围、历史与操作回执，有独立证据表明是可单独登记的新实物吗？'
            '碎片、重复分组或证据不足选 reject。', ['new_instance', 'reject'])
        return ('new_instance' if ask(q, state, content) == 'new_instance' else 'unknown'), records
    except VisualDecisionError as error:
        return 'unknown', [*records, {**error.evidence, 'error': str(error), 'identity_stage': 'temporal_assignment',
                                     'current_group_id': group.group_id}]


def _joint_views(jobs, capture, references):
    if len(jobs) != 2 or len(jobs[0][2]) != 2:
        return None
    old = [references.get(i, {}) for i in jobs[0][2]]
    if (not old[0].get('observation_id') or old[0]['observation_id'] != old[1].get('observation_id')
            or any(r.get('generation') != capture['generation'] or r.get('time') is None
                   or r['time'] > capture['time'] for r in old)):
        return None
    current = [{row['camera_id']: row['silhouette_mask'] for row in members} for _, members, _ in jobs]
    historical = [{cam: v['mask'] for cam, v in frame.get('views', {}).items()
                   if 'rgb' in v and v.get('mask') is not None and np.any(v['mask'])} for frame in old]
    # Both current subjects must be visible together, with both dated IDs in the same view.
    common = set.intersection(*(set(m) for m in [*current, *historical]))
    if not common:
        return None
    return old, current, historical, sorted(common, key=lambda cam: (cam != '3', cam))


def _ask_joint(client, capture, jobs, references, moves, views):
    old, current, historical, cameras = views
    labels = ('C1', 'C2')
    ids = list(jobs[0][2])
    def position(masks):
        if '3' not in masks:
            return None
        box = mask_box(masks['3'])
        return head_position_text([box[:2], box[2:]])
    subjects, dated = {}, {}
    recent_moves = {i: moves[i] for i in ids if i in moves and old[0]['time'] <= moves[i]['feedback_time_s'] < capture['time']}
    for label, (_, members, _), masks in zip(labels, jobs, current, strict=True):
        subjects[label] = {'description': members[0]['prompt'], 'head_position': position(masks),
            'xy_distance_to_carried_reference_at_open_m': release_offsets(members[0]['depth_evidence'], recent_moves),
            'bounds_world_m_by_camera': {m['camera_id']: m['depth_evidence']['visible_bounds_world_m'] for m in members},
            'unchanged_mask_rgbd_views_by_dated_id': {i: [m['camera_id'] for m in members
                if unchanged_mask_rgbd(m, references[i])] for i in ids}}
    for i, masks in zip(ids, historical, strict=True):
        dated[i] = {'description': jobs[0][2][i].get('description'), 'head_position': position(masks),
                    'last_position_measurement': jobs[0][2][i].get('last_position_measurement')}
    state = {'current_subjects': subjects, 'dated_instances': dated, 'dated_observation_id': old[0]['observation_id'],
             'current_observation_id': capture['observation_id'], 'recorded_transfers': recent_moves}
    content = []
    for frame, masks, names, role in [(old[0], historical, ['ID'+i for i in ids], 'dated_reference'),
                                      (capture, current, labels, 'current')]:
        marked = {cam: {name: mask[cam] for name, mask in zip(names, masks, strict=True)} for cam in cameras}
        content.extend(capture_content({**frame, 'views': {cam: frame['views'][cam] for cam in cameras}},
                                       masks=marked, camera_order=cameras, modalities=('rgb',), role=role))
    mappings = {'pair_a': ids, 'pair_b': list(reversed(ids))}
    options = []
    for key, pair in mappings.items():
        comparisons = []
        for label, identifier in zip(labels, pair, strict=True):
            now, before = subjects[label], dated[identifier]
            views = now['unchanged_mask_rgbd_views_by_dated_id'][identifier]
            detail = (f"{label} {now['description']}（{now['head_position'] or '头图未见'}）"
                      f" ↔ ID{identifier} {before['description']}（{before['head_position'] or '历史头图未见'}），"
                      f"该配对达到同位姿深度、颜色和轮廓重合的相机为{'、'.join(views) or '无'}")
            offset = now['xy_distance_to_carried_reference_at_open_m'].get(identifier)
            if offset is not None:
                detail += f"，距该 ID 开爪时随爪参考点的水平距离为 {offset:.3f} 米"
            comparisons.append(detail)
        options.append({'value': key, 'description': '。'.join(comparisons)})
    q = choice('temporal_pair', '对照历史全景 ID 和当前全景 C1、C2。选择两个实物的完整一对一对应。'
        '头图 x 从左至右增大。unchanged_mask_rgbd_views_by_dated_id 标明同一相机位姿下两次轮廓、颜色和深度'
        '逐像素重合的相机。核对每个标签的当前与历史外观。执行过搬运的实物可换位置；'
        'xy_distance_to_carried_reference_at_open_m 是当帧目标与对应 ID 实际开爪时随爪参考点的水平距离(米)，'
        '是连续性线索，落点仍由当前图像验证。两个对应都可确认才选择组合。',
        [*options, {'value': 'unconfirmed', 'description': '不能确认完整组合，包括新物体或遮挡'}])
    payload = {'model': 'gpt-6-luna', 'questions':[q], 'input':[{'role':'user','content':[
        {'type':'input_text','text':json.dumps(state,ensure_ascii=False)}, *content]}]}
    try:
        body, evidence = client.request(payload, capture, 'instance_temporal', lambda b,e: (b,e))
        values, answers = parse_answers(body,[q])
        selected = values[q['name']]
        pair = mappings.get(selected)
        return pair, {**evidence, 'answers': answers, 'identity_stage': 'temporal_assignment',
            'current_group_ids': [g.group_id for g,_,_ in jobs], 'selected_value': selected,
            'confirmed_ids': list(pair) if pair else []}
    except VisualDecisionError as error:
        return None, {**error.evidence, 'error': str(error), 'identity_stage': 'temporal_assignment'}


def _primary_history_view(claims, candidates, correspondence, entities, identifier, dated):
    """Keep a dated, unclipped measurement of a single known subject. Never merge the edge mask."""
    if len(claims) != 2 or any(len(g.candidate_indices) != 1
            or g.geometry_evidence['correspondence_status'] != 'history_only' for g in claims):
        return None
    indices = sorted(g.candidate_indices[0] for g in claims)
    pair = next((r for r in correspondence if r['candidate_indices'] == indices), None)
    if (not pair or not pair['limited_coverage']
            or pair['spatial'].get('visible_bounds_gap_m', float('inf')) > CROSS_VIEW_TOLERANCE_M):
        return None
    first, second = sorted(claims, key=lambda g: bool(candidates[g.candidate_indices[0]].get('clipped')))
    primary, edge = candidates[first.candidate_indices[0]], candidates[second.candidate_indices[0]]
    if primary.get('clipped') is not False or edge.get('clipped') is not True:
        return None
    quote = primary['scene_quote']
    declarations = {i: (e.get('initial_reference') or {}).get('declaration') or {} for i, e in entities.items()}
    if (edge['scene_quote'] != quote or sum(c['scene_quote'] == quote for c in candidates) != 2
            or declarations[identifier].get('declared_count') != 1
            or [i for i, row in declarations.items() if row.get('scene_quote') == quote] != [identifier]):
        return None
    old = dated.get('views', {}).get(primary['camera_id'], {})
    if old.get('rgb') is None or old.get('mask') is None or not np.any(old['mask']):
        return None
    return first.group_id


def associate_scene(client, capture, observation, *, entities, reference, initial_exposure=False):
    groups, correspondence = group_current_candidates(observation, capture['views']['3'],
        retain_confirmed_views=bool(entities) and not initial_exposure)
    candidates = observation.candidates
    metadata, matches, pending, records = {}, {}, defaultdict(list), []
    # A committed group identifies the exact same masks of the exact same exposure (idempotent replay).
    committed = {}
    for i, entity in entities.items():
        proposal = entity.get('current_identity_proposal') or {}
        if (proposal.get('source') == 'confirmed_rgbd_group' and proposal.get('observation_id') == capture['observation_id']
                and proposal.get('generation') == capture['generation']):
            committed[proposal['group_id']] = i
    for group in groups:
        key = group.group_id
        row = candidates[group.candidate_indices[0]]
        matches[key] = HistoryMatch(key, 'unknown', None, {'source': 'unresolved_identity', 'records': []})
        correspondence_status = group.geometry_evidence['correspondence_status']
        if correspondence_status != 'confirmed' and not (entities and correspondence_status == 'history_only'):
            continue
        metadata[key] = {'kind': row['kind'], 'color': row['color'], 'description': row['prompt'],
            'segmentation_query': row['retrieval_hypotheses'][0],
            'attribute_evidence': {'category_source': row['physical_kind_evidence']['source'],
                'color_source': 'declared_sam3_prompt' if row['color'] != 'unknown' else 'unspecified'}}
        if initial_exposure and not entities:
            matches[key] = HistoryMatch(key, 'new', None, {'source': 'empty_registry_and_confirmed_current_group', 'records': []})
        elif key in committed:
            identifier = committed[key]
            matches[key] = HistoryMatch(key, 'existing', identifier, {'source': 'same_committed_capture', 'records': [],
                'original_source': entities[identifier].get('identity_source'),
                'original_request_hash': entities[identifier].get('identity_request_hash')})
        else:
            pending[row['kind']].append(group)
    stationary = reference.get('stationary_capture')
    if stationary and pending:
        # Carry an ID only across a verified stationary transition and a unique
        # same-camera current mask. Competing groups, moved or occluded surfaces stay unresolved.
        changed = set(reference.get('temporal_track_ids', ()))
        claims = defaultdict(list)
        dated_views = reference.get('identity_references', {})
        for current in pending.values():
            for group in current:
                members = [candidates[n] for n in group.candidate_indices]
                quote = members[0]['scene_quote']
                prior = [i for i, entity in entities.items()
                         if (entity.get('segmentation_query') or {}).get('scene_quote') == quote]
                if not prior and not reference.get('existing_ids_only') and group.geometry_evidence['correspondence_status'] == 'confirmed':
                    matches[group.group_id] = HistoryMatch(group.group_id, 'new', None,
                        {'source': 'first_confirmed_stationary_declaration', 'records': []})
                    continue
                eligible = []
                for identifier in prior:
                    dated = dated_views.get(identifier, {})
                    if dated.get('observation_id') != stationary['reference_observation_id']:
                        continue
                    move = entities[identifier].get('last_motion_receipt') or {}
                    if move.get('feedback_time_s', -1) >= dated['time']:
                        continue
                    if identifier not in changed and any(unchanged_mask_rgbd(row, dated, stationary=True) for row in members):
                        eligible.append(identifier)
                if len(eligible) == 1:
                    claims[eligible[0]].append(group)
        for identifier, groups_claiming in claims.items():
            if len(groups_claiming) == 1 and not any(m.entity_id == identifier for m in matches.values()):
                group = groups_claiming[0]
                matches[group.group_id] = HistoryMatch(group.group_id, 'existing', identifier, {
                    'source': 'stationary_same_camera_rgbd', 'records': [],
                    'reference_observation_id': stationary['reference_observation_id']})
        changed_quotes = {(entities[i].get('segmentation_query') or {}).get('scene_quote') for i in changed}
        for kind, current in pending.items():
            pending[kind] = [g for g in current if matches[g.group_id].outcome == 'unknown'
                             and candidates[g.candidate_indices[0]]['scene_quote'] in changed_quotes]
    jobs, answers = [], {}
    reserved = {m.entity_id for m in matches.values() if m.entity_id is not None}
    moves = recorded_moves(entities, capture)
    for kind, current in pending.items():
        prior = {i: e for i, e in entities.items() if i not in reserved and
                 ('object' if e.get('kind') in {'cube', 'sphere', 'cylinder'} else e.get('kind')) == kind}
        for group in current:
            members = [candidates[n] for n in group.candidate_indices]
            jobs.append((group, members, prior))
    references = dict(reference.get('identity_references', {}))
    if jobs:
        # The first and latest can be the same exposure. Fetch older RGBD only for a distinct first view.
        first_ids = {i: e['initial_reference']['reference_observation_id']
                     for _, _, priors in jobs for i, e in priors.items()
                     if (e.get('initial_reference') or {}).get('reference_observation_id')
                     and i in references and e['initial_reference']['reference_observation_id'] != references[i]['observation_id']}
        load_archive = getattr(client, 'load_identity_archive', None)
        if first_ids and load_archive:
            archive = load_archive({i: entities[i] for i in first_ids})
            for key, owner in archive['archive_owners'].items():
                i = owner['entity_id']
                if owner['observation_id'] == first_ids[i]:
                    references[i] = {**references[i], 'first_confirmed_frame': archive['identity_references'][key]}
        with ThreadPoolExecutor(max_workers=min(5, len(jobs))) as pool:
            buckets = defaultdict(list)
            for job in jobs:
                buckets[tuple(job[2])].append(job)
            separate, paired = [], []
            for subset in buckets.values():
                views = _joint_views(subset, capture, references)
                if views is None:
                    separate.extend(subset)
                else:
                    paired.append((subset, pool.submit(_ask_joint, client, capture, subset, references, moves, views)))
            def submit_single(job):
                group, members, prior = job
                return group, pool.submit(_ask, client, capture, group, members, prior,
                                          references, reference.get('stationary_capture') or {}, moves,
                                          existing_ids_only=reference.get('existing_ids_only', False))
            singles = [submit_single(job) for job in separate]
            for subset, future in paired:
                pair, record = future.result()
                records.append(record)
                if pair is None:
                    # Individual close-ups can still corroborate one ID or establish a new instance.
                    singles.extend(submit_single(job) for job in subset)
                    continue
                for (group, _, _), identifier in zip(subset, pair, strict=True):
                    answers[group.group_id] = identifier, [record]
            for group, future in singles:
                value, record = future.result()
                records.extend(record)
                answers[group.group_id] = value, record
    claims = defaultdict(list)
    for group in groups:
        value, _ = answers.get(group.group_id, ('unknown', ()))
        if value in entities:
            claims[value].append(group)
    primary = {i: _primary_history_view(rows, candidates, correspondence, entities, i, references.get(i, {}))
               for i, rows in claims.items() if len(rows) > 1}
    for key, (value, record) in answers.items():
        source = 'openai_decisions_rgbd_grounding'
        if value == 'unknown':
            outcome, identifier = 'unknown', None
        elif value == 'new_instance':
            outcome, identifier = 'new', None
        elif len(claims[value]) == 1 or primary.get(value) == key:
            outcome, identifier = 'existing', value
        else:
            outcome, identifier = 'unknown', None
            source = 'unconfirmed_edge_view' if primary.get(value) else 'conflicting_decisions_for_same_id'
        evidence = {'source': source, 'records': record}
        if primary.get(value):
            evidence['primary_measured_group_id'] = primary[value]
        matches[key] = HistoryMatch(key, outcome, identifier, evidence)
    owners = {m.entity_id for m in matches.values() if m.entity_id}
    return groups, tuple(matches[g.group_id] for g in groups), {
        'current_correspondence': correspondence, 'decision_records': records, 'physical_metadata': metadata,
        'coverage': observation.coverage, 'missing_tracks': sorted(set(entities) - owners),
        'unresolved_groups': [m.group_id for m in matches.values() if m.outcome == 'unknown']}

