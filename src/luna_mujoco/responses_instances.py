"""Attach SAM masks and independently measured surfaces to Responses instance groups."""
import hashlib

import numpy as np

from .core.grounding import CurrentGroup, GroundingResult, HistoryMatch
from .head_relations import head_bounds, head_bounds_from_world
from .placement import region_contains_xy


def _inside_receiving_bin(members, receipts):
    if not members or members[0]['kind'] != 'object':
        return False
    centers = np.array([np.median(row['points'], axis=0) for row in members])
    for receipt in receipts:
        polygon = (receipt.get('placement_region') or {}).get('polygon_world_xy_m')
        shape = receipt.get('container_geometry') or {}
        if not polygon or not shape.get('minimum_world_m') or not shape.get('maximum_world_m'):
            continue
        height = (receipt.get('release_endpoint') or {}).get('object_height_m', 0.)
        if (np.all(centers[:, 2] >= shape['minimum_world_m'][2])
                and np.all(centers[:, 2] <= shape['maximum_world_m'][2] + height)
                and np.all(region_contains_xy(centers[:, :2], polygon))):
            return True
    return False


def ground_assigned_instances(capture, observation, assignments, entities, *, existing_only=False, batch_refs=(), completed_bins=()):
    if (assignments['generation'], assignments['observation_id']) != (observation.generation, observation.observation_id):
        raise ValueError('responses_assignment_frame_mismatch')
    rows = observation.candidates
    by_proposal = {source['proposal_id']: n for n, row in enumerate(rows) for source in row['retrieval_sources']}
    groups, matches, metadata, names, claimed = [], [], {}, {}, set()
    collection = {name for ref in batch_refs for name in assignments['selector_groups'][ref]}
    first = {ranked[0] for ref in batch_refs if (ranked := assignments['selector_groups'][ref])}
    for item in assignments['groups']:
        members = tuple(dict.fromkeys(by_proposal[p] for p in item['proposals'] if p in by_proposal))
        if claimed.intersection(members):
            raise ValueError('responses_groups_share_sam_mask')
        claimed.update(members)
        if not members:
            continue
        measured = [i for i in members if rows[i]['depth_evidence']['status'] == 'measured']
        if completed_bins and _inside_receiving_bin([rows[i] for i in measured], completed_bins):
            continue
        frame_id = observation.observation_id + ':group:' + hashlib.sha256(
            '|'.join(sorted(item['proposals'])).encode()).hexdigest()[:16]
        primary = min(measured or members, key=lambda i: (rows[i]['camera_id'] != '3', -rows[i]['count']))
        row = rows[primary]
        geometry = {'frame': 'Link_Base', 'visible_surface_only': True, 'primary_camera_id': row['camera_id'],
                    'metric_camera_ids': [rows[i]['camera_id'] for i in measured],
                    'visual_camera_ids': [rows[i]['camera_id'] for i in members],
                    'status': 'measured' if measured else 'insufficient', 'correspondence_status': 'confirmed'}
        if measured:
            bounds = np.asarray([rows[i]['depth_evidence']['full_visible_bounds_world_m'] for i in measured])
            geometry.update(full_visible_bounds_world_m=[bounds[:, 0].min(axis=0).tolist(), bounds[:, 1].max(axis=0).tolist()],
                visible_surface_center_world_m=np.mean(row['depth_evidence']['visible_bounds_world_m'], axis=0).tolist())
            head = next((rows[i] for i in members if rows[i]['camera_id'] == '3'), None)
            geometry['head_bounds'] = (head_bounds(capture['views']['3'], head['silhouette_mask']) if head
                else head_bounds_from_world(capture['views']['3'], row['depth_evidence']['visible_bounds_world_m']))
        old = item['history']
        # Keep the rest of an interchangeable source batch as this exposure's obstacle points.
        transient = item['group'] in collection - first and old == 'NEW'
        if not measured or old == 'NO_BIND' or transient or existing_only and old == 'NEW':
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
            'proposals': item['proposals'], 'transient_obstacle': transient, 'records': []}))
        metadata[frame_id] = {'kind': row['kind'], 'color': row['color'], 'description': row['prompt'],
            'segmentation_query': row['retrieval_hypotheses'][0],
            'attribute_evidence': {'category_source': 'responses_box_with_sam3_mask',
                'color_source': 'declared_sam3_prompt' if row['color'] != 'unknown' else 'unspecified'}}
    pending = [m.group_id for m in matches if m.outcome == 'unknown']
    scene = {'physical_metadata': metadata, 'group_names': names, 'missing_tracks': sorted(
        set(entities) - {m.entity_id for m in matches}), 'unresolved_groups': pending}
    return GroundingResult('success', observation, tuple(groups), history_matches=tuple(matches), evidence={
        'scene': scene, 'assignments': assignments, 'registration_basis': 'responses_scene_assignment',
        'scene_coverage': observation.coverage, 'current_correspondence': [], 'mask_pairs': [],
        'queries': observation.query_evidence, 'proposal_overlap': observation.proposal_overlap_evidence,
        'decision_records': []})
