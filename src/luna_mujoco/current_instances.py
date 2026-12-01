"""Resolve physical instances from simultaneous, calibrated RGBD masks."""
import hashlib
from collections import defaultdict
from itertools import combinations

import numpy as np

from .association_depth import MINIMUM_DEPTH_POINTS, head_wrist_pair, spatial_relation
from .projection_correspondence import LIMITED_COVERAGE, pair_correspondence
from .core.grounding import CurrentGroup
from .head_relations import head_bounds, head_bounds_from_world
from .observation_overlap import mask_pair_metrics


def group_views_have_measured_depth(rows, members, correspondence):
    """A sparse mask needs a positive calibrated match to another member of this instance."""
    sparse = {i for i in members if rows[i]['depth_evidence'].get('status') != 'measured'}
    if not sparse:
        return bool(members)
    for i in sparse:
        row = rows[i]
        depth = row['depth_evidence']
        if (not row.get('sparse_depth') or depth.get('status') != 'insufficient'
                or depth.get('valid_point_count', 0) < MINIMUM_DEPTH_POINTS):
            return False
    for pair in correspondence:
        if pair.get('stage') != 'cross_camera_projection' or not pair.get('surface_match'):
            continue
        i, j = pair['candidate_indices']
        if i not in members or j not in members:
            continue
        a, b = rows[i], rows[j]
        if head_wrist_pair(a['camera_id'], b['camera_id']) and a['scene_quote'] == b['scene_quote']:
            sparse.difference_update((i, j))
            if not sparse:
                return True
    return False


def group_current_candidates(observation, head_view, *, retain_confirmed_views=False):
    rows = observation.candidates
    neighbors = defaultdict(set)
    possible = []
    separated = set()
    ambiguous = set()
    records = []
    projection_cache = {}
    for (i, a), (j, b) in combinations(enumerate(rows), 2):
        if a['camera_id'] == b['camera_id']:
            if mask_pair_metrics(a['silhouette_mask'], b['silhouette_mask'])['mask_iou'] >= .5:
                ambiguous.update((i, j))
            continue
        if a['kind'] != b['kind'] or (a['color'] != b['color'] and 'unknown' not in (a['color'], b['color'])):
            continue
        if not head_wrist_pair(a['camera_id'], b['camera_id']):
            # Two wrists can share a head-confirmed group, or remain separate hypotheses.
            if a['scene_quote'] == b['scene_quote']:
                possible.append((i, j, True))
            continue
        spatial = spatial_relation(a['depth_evidence'], b['depth_evidence'])
        supported, distinct, directions = pair_correspondence(a, b, spatial, projection_cache)
        limited_coverage = all(e['comparison'] in LIMITED_COVERAGE for e in directions)
        records.append({'stage': 'cross_camera_projection', 'candidate_indices': [i, j],
                        'camera_ids': [a['camera_id'], b['camera_id']], 'limited_coverage': limited_coverage,
                        'surface_match': supported,
                        'distinct_surfaces': distinct, 'spatial': spatial, 'directions': directions})
        if supported and a['scene_quote'] == b['scene_quote']:
            neighbors[i].add(j)
            neighbors[j].add(i)
        elif distinct:
            separated.add((i, j))
        else:
            possible.append((i, j, limited_coverage))

    # A connected component can have at most one distinct silhouette per camera.
    components, owner = [], {}
    remaining = set(range(len(rows)))
    while remaining:
        pending = [min(remaining)]
        members = set()
        while pending:
            i = pending.pop()
            if i in members:
                continue
            members.add(i)
            pending.extend(neighbors[i] - members)
        remaining -= members
        members = tuple(sorted(members))
        cameras = {rows[i]['camera_id'] for i in members}
        if len(cameras) != len(members) or any(pair in separated for pair in combinations(members, 2)):
            ambiguous.update(members)
        components.append(members)
        owner.update(dict.fromkeys(members, members))
    cameras = {g: {rows[i]['camera_id'] for i in g} for g in components}
    unresolved_neighbors = defaultdict(set)
    measured_disagreements = set()
    for i, j, unobservable in possible:
        a, b = owner[i], owner[j]
        if a != b and cameras[a].isdisjoint(cameras[b]):
            unresolved_neighbors[a].add(b)
            unresolved_neighbors[b].add(a)
            if not unobservable:
                measured_disagreements.update((a, b))
    conflicts = frozenset(ambiguous)
    excluded_views = {}
    deferred = set()
    # With an explicitly unique declaration and no measurable common surface,
    # retain one observed silhouette. The other cloud never contributes geometry.
    for group, others in unresolved_neighbors.items():
        if len(others) != 1 or len(group) != 1:
            continue
        other, = others
        if (group >= other or len(other) != 1 or unresolved_neighbors[other] != {group}
                or not conflicts.isdisjoint(group + other)
                or group in measured_disagreements or other in measured_disagreements):
            continue
        a, b = rows[group[0]], rows[other[0]]
        if (a['scene_quote'] != b['scene_quote'] or
                a['retrieval_hypotheses'][0].get('declared_count') != 1 or
                sum(row['scene_quote'] == a['scene_quote'] for row in rows) != 2):
            continue
        best, extra = sorted((group, other), key=lambda g: (
            rows[g[0]].get('clipped', False), -len(rows[g[0]]['points']), rows[g[0]]['camera_id'] != '3'))
        excluded_views[best] = rows[extra[0]]['camera_id']
        deferred.add(extra)
    for group, others in unresolved_neighbors.items():
        if group in excluded_views:
            continue
        if (len(group) > 1 and len(others) == 1
                and group not in measured_disagreements):
            other, = others
            if (len(other) == 1 and len(unresolved_neighbors[other]) == 1
                    and conflicts.isdisjoint(group + other)
                    and rows[group[0]]['scene_quote'] == rows[other[0]]['scene_quote']
                    and all(tuple(sorted((member, other[0]))) not in separated for member in group)):
                # Independent positive matches stand at first exposure and on revisits.
                # Keep the unsupported view out of the group and the registration.
                excluded_views[group] = rows[other[0]]['camera_id']
                deferred.add(other)
                continue
        ambiguous.update(group)

    # An internally coherent observation can still be compared to dated IDs.
    # Do not fuse its unobserved neighbors or use it to register a new identity.
    history_only = {g for g in unresolved_neighbors if retain_confirmed_views
                    and conflicts.isdisjoint(g) and g not in measured_disagreements
                    and g not in excluded_views and g not in deferred}
    by_quote = defaultdict(list)
    for members in components:
        by_quote[rows[members[0]]['scene_quote']].append(members)
    for groups in by_quote.values():
        declared = rows[groups[0][0]]['retrieval_hypotheses'][0].get('declared_count')
        confirmed = [g for g in groups if ambiguous.isdisjoint(g)]
        if declared and len(confirmed) > declared:
            history_only.difference_update(groups)
            for g in confirmed:
                ambiguous.update(g)

    result = []
    for component in components:
        members = sorted(component, key=lambda i: (bool(rows[i].get('sparse_depth')), rows[i]['camera_id'] != '3', -len(rows[i]['points']), i))
        row = rows[members[0]]
        depth = row['depth_evidence']
        key = '|'.join(sorted(rows[i]['candidate_id'] + '|' + rows[i]['scene_quote'] for i in members))
        group_id = observation.observation_id + ':group:' + hashlib.sha256(key.encode()).hexdigest()[:16]
        status = 'confirmed' if ambiguous.isdisjoint(members) else 'unknown'
        if component in history_only:
            status = 'history_only'
        measured = group_views_have_measured_depth(rows, members, records)
        if not measured:
            status = 'unknown'
        result.append(CurrentGroup(group_id, observation.observation_id, tuple(members), {
            'status': 'measured' if measured else 'insufficient', 'frame': 'Link_Base', 'visible_surface_only': True,
            'primary_camera_id': row['camera_id'], 'physical_status': 'candidate',
            'head_bounds': (head_bounds(head_view, row['silhouette_mask']) if row['camera_id'] == '3'
                            else head_bounds_from_world(head_view, depth['visible_bounds_world_m'])),
            'correspondence_status': status,
            **({'unconfirmed_additional_camera_id': excluded_views[component]}
               if component in excluded_views else {}),
            'full_visible_bounds_world_m': depth['full_visible_bounds_world_m'],
            'visible_surface_center_world_m': np.mean(depth['visible_bounds_world_m'], axis=0).tolist()}))
    return tuple(result), records
