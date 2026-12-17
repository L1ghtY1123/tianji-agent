"""Attach SAM masks and independently measured surfaces to Responses instance groups."""
import hashlib

import numpy as np

from ..geometry.cameras import ranked_mask_views
from ...task_graph.grounding import CurrentGroup, GroundingResult, HistoryMatch, with_declared_color


def ground_assigned_instances(capture, observation, assignments, entities, proposals, subjects, *, existing_only=False):
    """Responses owns membership and history. Per-view masks and metric surfaces are optional evidence."""
    if (assignments['generation'], assignments['observation_id']) != (observation.generation, observation.observation_id):
        raise ValueError('responses_assignment_frame_mismatch')
    rows = observation.candidates
    by_proposal = {source['proposal_id']: n for n, row in enumerate(rows) for source in row['retrieval_sources']}
    declared = {subject.scene_quote: subject for subject in subjects}
    boxes = {p.proposal_id: p for p in proposals if p.bbox and p.scene_quote in declared}
    groups, matches, metadata, names = [], [], {}, {}
    role_groups = {name for assigned in assignments['selector_groups'].values() for name in assigned}
    # A shared SAM mask cannot provide either object's surface. Both visual IDs still stand.
    mask_owners = {}
    for group in assignments['groups']:
        for proposal in group['proposals']:
            if proposal in by_proposal:
                mask_owners.setdefault(by_proposal[proposal], set()).add(group['group'])
    for item in assignments['groups']:
        visible = [boxes[p] for p in item['proposals'] if p in boxes]
        if not visible:
            continue
        subject = declared[visible[0].scene_quote]
        image_boxes = {p.camera_id: list(p.bbox) for p in visible}
        members = tuple(dict.fromkeys(by_proposal[p.proposal_id] for p in visible if p.proposal_id in by_proposal
                                      and len(mask_owners[by_proposal[p.proposal_id]]) == 1))
        old = item['history']
        anonymous = item['group'] not in role_groups and old in {'NEW', 'NO_BIND'}
        measured = [i for i in members if rows[i]['depth_evidence']['status'] == 'measured']
        frame_id = observation.observation_id + ':group:' + hashlib.sha256(
            '|'.join(sorted(item['proposals'])).encode()).hexdigest()[:16]
        geometry = {'frame': 'Link_Base', 'visible_surface_only': True,
                    'metric_camera_ids': [rows[i]['camera_id'] for i in measured],
                    'visual_camera_ids': list(image_boxes), 'status': 'measured' if measured else 'insufficient',
                    'correspondence_status': 'confirmed'}
        if measured:
            counts = {rows[i]['camera_id']: rows[i]['count'] for i in measured}
            camera = '3' if subject.kind == 'table' and '3' in counts else ranked_mask_views(counts)[0]
            evidence = next(rows[i]['depth_evidence'] for i in measured if rows[i]['camera_id'] == camera)
            geometry.update(primary_camera_id=camera,
                full_visible_bounds_world_m=evidence['full_visible_bounds_world_m'],
                visible_surface_center_world_m=np.mean(evidence['visible_bounds_world_m'], axis=0).tolist())
        if anonymous:
            # Keep current visual evidence for disambiguation; its depth stays in the anonymous world.
            outcome, identifier = 'reject', None
        elif old == 'NO_BIND' or existing_only and old == 'NEW':
            outcome, identifier = 'unknown', None
        elif old == 'NEW':
            outcome, identifier = 'new', None
        else:
            if old not in entities:
                raise ValueError('responses_history_not_active')
            outcome, identifier = 'existing', old
        names[item['group']] = frame_id
        groups.append(CurrentGroup(frame_id, observation.observation_id, members, geometry))
        matches.append(HistoryMatch(frame_id, outcome, identifier, {
            'source': 'responses_scene_assignment', 'request_hash': assignments['request_hash'],
            'proposals': item['proposals'], 'scene_quote': subject.scene_quote, 'boxes': image_boxes, 'records': []}))
        hint = {'kind': subject.kind, 'color': subject.color, 'scene_quote': subject.scene_quote,
                'asset_id': subject.asset_id, 'prompt': with_declared_color(subject.segmentation_prompt, subject.color)}
        metadata[frame_id] = {'kind': subject.kind, 'color': subject.color, 'description': hint['prompt'],
            'segmentation_query': hint, 'attribute_evidence': {'category_source': 'responses_scene_assignment',
                'color_source': 'declared_visual_subject' if subject.color != 'unknown' else 'unspecified'}}
    pending = [m.group_id for m in matches if m.outcome == 'unknown']
    scene = {'physical_metadata': metadata, 'group_names': names, 'missing_tracks': sorted(
        set(entities) - {m.entity_id for m in matches}), 'unresolved_groups': pending}
    return GroundingResult('success', observation, tuple(groups), history_matches=tuple(matches), evidence={
        'scene': scene, 'assignments': assignments, 'registration_basis': 'responses_scene_assignment',
        'scene_coverage': observation.coverage, 'current_correspondence': [], 'mask_pairs': [],
        'queries': observation.query_evidence, 'proposal_overlap': observation.proposal_overlap_evidence})
