"""Collect measured, camera-local candidates before cross-view association."""
import hashlib
from collections import Counter, defaultdict
from itertools import combinations
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import label

from .association_depth import MINIMUM_DEPTH_FRACTION, MINIMUM_DEPTH_POINTS, candidate_depth_evidence, head_wrist_pair, spatial_relation
from .cameras import deproject_view
from .core.grounding import CandidateObservation, InitialSubjectUnconfirmed, with_declared_color
from .delivery_tracking import last_delivery
from .observation_overlap import box_mask_metrics, mask_pair_metrics
from .placement import region_contains_xy
from .temporal_geometry import dated_measurement, in_release_window, release_search_window, unchanged_mask_rgbd

BOX_MASK_COVERAGE = .5
BOX_EXTENT_IOU = .5
MAX_CANDIDATES = 512

REDUNDANT_MASK_IOU = .7


def normalized_query(text):
    return ' '.join(text.casefold().split())


def mask_candidates(view, valid, camera, hint, rows, segment_query, capture, attempts):
    found = []
    for row in rows:
        box = row.bbox if row else None
        origin = getattr(row, 'origin', 'responses_box') if row else 'current_frame_text'
        source = {'origin': origin, 'scene_quote': hint['scene_quote'], 'asset_id': hint['asset_id']}
        if row:
            source['proposal_id'] = row.proposal_id
        proposals, prompt = segment_query(capture, camera, {**hint, 'aliases': [], 'bbox': box, 'sources': [source]})
        attempt = {'camera_id': camera, 'query': hint['prompt'], 'used_prompt': prompt, 'bbox': box,
                   'sources': [source], 'mask_count': len(proposals), 'outside_proposal_count': 0,
                   'absence_proven': False}
        attempts.append(attempt)
        matched_masks = []
        for proposal in proposals:
            raw = np.asarray(proposal['mask'], dtype=bool)
            if raw.shape != valid.shape:
                raise ValueError('candidate_mask_image_mismatch')
            if not raw.any():
                continue
            if box is not None:
                metrics = box_mask_metrics(box, raw)
                if metrics['mask_coverage'] < BOX_MASK_COVERAGE or metrics['box_iou'] < BOX_EXTENT_IOU:
                    attempt['outside_proposal_count'] += 1
                    continue
            matched_masks.append((int(np.count_nonzero(raw)), proposal, raw))
        if box is not None:
            attempt['box_matched_mask_count'] = len(matched_masks)
            if not matched_masks:
                continue
            # Pick by the original silhouette before depth or robot masking changes its size.
            winner = max(matched_masks, key=lambda candidate: candidate[0])
            attempt['selected_area_px'] = winner[0]
            matched_masks = [winner]
        for area_px, proposal, raw in matched_masks:
            # Keep the SAM silhouette. A prompt box is not an object boundary.
            mask = raw & ~np.asarray(view.get('robot_mask', False), dtype=bool)
            depth_mask = valid & mask
            count = int(depth_mask.sum())
            if box is not None:
                attempt.update(non_robot_mask_px=int(mask.sum()), valid_depth_px=count)
            sparse = count < MINIMUM_DEPTH_FRACTION * mask.sum()
            # A partially visible unknown object can have a good RGB mask and sparse depth.
            allow_peer_check = box is not None and hint['kind'] == 'object' and not hint.get('asset_id')
            if count < MINIMUM_DEPTH_POINTS or (sparse and not allow_peer_check):
                if box is not None:
                    attempt['rejection_reason'] = 'insufficient_valid_depth'
                continue
            labels, _ = label(mask)
            largest = np.bincount(labels[mask]).max()
            if largest < .5 * mask.sum():
                if box is not None:
                    attempt['rejection_reason'] = 'disconnected_mask'
                continue
            score = float(proposal['score'])
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError('invalid_sam3_score')
            clipped = any(side.any() for side in (mask[0], mask[-1], mask[:, 0], mask[:, -1]))
            found.append({'sam3_area_px': area_px, 'mask': depth_mask,
                'silhouette_mask': mask, 'raw_sam3_mask': raw,
                'sparse_depth': bool(sparse), 'score': score, 'fraction': count / int(mask.sum()), 'count': count, 'clipped': clipped,
                'prompt': prompt, 'retrieval_sources': [source]})
    # Text retrieval and neighboring boxes can return the same instance in this image.
    distinct = []
    def priority(row):
        boxed_area = row['sam3_area_px'] if row['retrieval_sources'][0].get('proposal_id') else 0
        return boxed_area, row['score'], row['count']

    for item in sorted(found, key=priority, reverse=True):
        duplicate = next((other for other in distinct if
            mask_pair_metrics(other['silhouette_mask'], item['silhouette_mask'])['mask_iou'] >= REDUNDANT_MASK_IOU), None)
        if duplicate is None:
            distinct.append(item)
        else:
            for source in item['retrieval_sources']:
                if source not in duplicate['retrieval_sources']:
                    duplicate['retrieval_sources'].append(source)
    return distinct


def corroborate_sparse_views(capture, candidates, attempts):
    """Use sparse returns only where the other camera measured the same masked surface."""
    from .projection_correspondence import pair_correspondence

    cache = {}
    matches = defaultdict(list)
    for i, j in combinations(range(len(candidates)), 2):
        row, peer = candidates[i], candidates[j]
        if (not (row.get('sparse_depth') or peer.get('sparse_depth'))
                or row['scene_quote'] != peer['scene_quote']
                or not head_wrist_pair(row['camera_id'], peer['camera_id'])):
            continue
        same, _, directions = pair_correspondence(row, peer, spatial_relation(
            row['depth_evidence'], peer['depth_evidence']), cache)
        if same:
            matches[i, peer['camera_id']].append((j, directions[-1]))
            matches[j, row['camera_id']].append((i, directions[-1]))

    retained = []
    for index, row in enumerate(candidates):
        if not row.get('sparse_depth'):
            retained.append(row)
            continue
        camera = row['camera_id']
        measured = np.zeros_like(row['mask'])
        for peer_camera in capture['views']:
            options = matches.get((index, peer_camera), ())
            if len(options) != 1:
                continue
            peer_index, direction = options[0]
            if len(matches[peer_index, camera]) != 1:
                continue
            peer = candidates[peer_index]
            src, dst = direction['source_camera_id'], direction['target_camera_id']
            a, b, _, common = cache[row['observation_id'], row['generation'], src, dst]
            here, there = (a, b) if src == camera else (b, a)
            hits = common & row['mask'].ravel()[here] & peer['mask'].ravel()[there]
            measured.ravel()[here[hits]] = True
        count = int(measured.sum())
        for attempt in attempts:
            if attempt['camera_id'] == camera and any(source in row['retrieval_sources'] for source in attempt['sources']):
                attempt['cross_view_verified_depth_px'] = count
                if count < MINIMUM_DEPTH_POINTS:
                    attempt['rejection_reason'] = 'sparse_depth_without_confirmed_peer'
        if count < MINIMUM_DEPTH_POINTS:
            continue
        row = dict(row)
        keep = measured[tuple(row['pixels_rc'].T)]
        row['mask'] = measured
        for field in ('points', 'pixels', 'pixels_rc'):
            row[field] = row[field][keep]
        row['count'] = count
        row["fraction"] = count / int(row["silhouette_mask"].sum())
        row["depth_evidence"] = candidate_depth_evidence(capture, row)
        retained.append(row)
    return retained


def missing_static_regions(capture, reference, hint, camera, found):
    """Recover missed text detections using a current-verified, same-camera search window."""
    view = capture['views'][camera]
    for identifier, dated in reference.get('identity_references', {}).items():
        entity = reference.get('entities', {}).get(identifier, {})
        if ((entity.get('segmentation_query') or {}).get('scene_quote') != hint['scene_quote']
                or (dated.get('generation') != capture['generation'] and
                    dated.get('observation_id') != (reference.get('stationary_capture') or {}).get('reference_observation_id'))
                or dated.get('time') is None or dated['time'] >= capture['time']):
            continue
        motion = entity.get('last_motion_receipt') or {}
        if motion and (motion.get('feedback_time_s') is None or motion['feedback_time_s'] >= dated['time']):
            continue
        old = dated.get('views', {}).get(camera, {})
        mask = old.get('mask')
        if mask is None or old.get('bbox') is None or mask.shape != view['depth_m'].shape:
            continue
        if any(mask_pair_metrics(mask, row['silhouette_mask'])['mask_iou'] >= BOX_MASK_COVERAGE for row in found):
            continue
        if unchanged_mask_rgbd({'view': view, 'camera_id': camera, 'silhouette_mask': mask}, dated):
            yield SimpleNamespace(bbox=old['bbox'], proposal_id='dated-' + identifier,
                                  origin='current_rgbd_verified_region')


def release_color_regions(view, old, valid, window):
    """Bound current depth-supported connected components by measured former appearance."""
    if old.get('mask') is None or old.get('rgb') is None:
        return []
    sample = old['rgb'][old['mask']]
    if len(sample) < MINIMUM_DEPTH_POINTS:
        return []
    low, high = np.quantile(sample, [.1, .9], axis=0)
    low = np.maximum(0, low - 16).astype(np.uint8)
    high = np.minimum(255, high + 16).astype(np.uint8)
    rgb = view['rgb']
    visible = valid & ~np.asarray(view.get('robot_mask', False), dtype=bool)
    visible &= np.all((rgb >= low) & (rgb <= high), axis=2)
    y, x = np.nonzero(visible)
    if len(y) < MINIMUM_DEPTH_POINTS:
        return []
    near = in_release_window(deproject_view(view, visible), window)
    region = np.zeros_like(visible)
    region[y[near], x[near]] = True
    labels, _ = label(region)
    large = np.flatnonzero(np.bincount(labels.ravel())[1:] >= MINIMUM_DEPTH_POINTS) + 1
    return [labels == i for i in large[:2]]


def missing_release_regions(capture, reference, hint, measured, valid):
    for identifier, dated in reference.get('identity_references', {}).items():
        entity = reference.get('entities', {}).get(identifier, {})
        if (not entity.get('last_motion_receipt') or not dated.get('observation_id')
                or dated.get('generation') != capture['generation'] or dated.get('time') is None
                or (entity.get('segmentation_query') or {}).get('scene_quote') != hint['scene_quote']):
            continue
        previous = dated_measurement(entity, dated)
        if previous is None:
            continue
        window = release_search_window(capture, identifier, entity, dated, np.linalg.norm(previous[1]))
        if window is None or any(in_release_window(np.mean(c['depth_evidence']['visible_bounds_world_m'], axis=0),
                                                    window) for c in measured):
            continue
        for camera in sorted(capture['views'], key=lambda camera: camera != '3'):
            view = capture['views'][camera]
            regions = release_color_regions(view, dated.get('views', {}).get(camera, {}), valid[camera], window)
            if len(regions) > 1:
                break
            if regions:
                pixels = regions[0]
                y, x = np.nonzero(pixels)
                height, width = pixels.shape
                bbox = [int(x.min()) / width, int(y.min()) / height,
                        (int(x.max()) + 1) / width, (int(y.max()) + 1) / height]
                yield camera, SimpleNamespace(bbox=bbox, proposal_id='release-' + identifier,
                                              origin='current_rgbd_release_region'), pixels
                break


def append_measured(candidates, overlaps, capture, camera, hint, found, proposals=()):
    view = capture['views'][camera]
    quote = hint['scene_quote']
    for row in found:
        if len(candidates) >= MAX_CANDIDATES:
            raise ValueError('scene_evidence_budget_exceeded')
        mask = row['mask']
        stamp = hashlib.sha256(row['silhouette_mask'].tobytes()).hexdigest()
        points = deproject_view(view, mask)
        candidate = {**row, 'candidate_id': capture['observation_id'] + ':' + camera + ':' + stamp[:16],
            'camera_id': camera, 'observation_id': capture['observation_id'], 'generation': capture['generation'],
            'calibration_id': view.get('calibration_id'), 'view': view, 'mask_sha256': stamp, 'points': points,
            'raw_identity_mask': row['silhouette_mask'], 'pixels': view['rgb'][mask],
            'pixels_rc': np.column_stack(np.nonzero(mask)), 'query_prompts': [row['prompt']],
            'kind': hint['kind'], 'color': hint['color'], 'retrieval_hypotheses': [hint], 'scene_quote': quote,
            'physical_kind': hint['kind'],
            'physical_kind_evidence': {'source': 'declared_subject_with_measured_sam3_mask', 'scene_quote': quote}}
        candidate['depth_evidence'] = candidate_depth_evidence(capture, candidate)
        candidates.append(candidate)
        for prop in proposals:
            overlaps.append({'proposal_id': prop.proposal_id, 'candidate_id': candidate['candidate_id'],
                'camera_id': camera, 'observation_id': capture['observation_id'], 'bbox': prop.bbox,
                **box_mask_metrics(prop.bbox, row['silhouette_mask'])})


def missing_temporal_subjects(observation, subjects, reference, required_ids, *, head_view=None, excluded_ids=(), capture=None):
    """Ask for boxes only if measured masks cannot account for a required dated subject."""
    quotes = {i: (reference['entities'][i].get('segmentation_query') or {}).get('scene_quote')
              for i in reference.get('identity_references', {}) if i in reference.get('entities', {}) and i not in excluded_ids
              and reference['entities'][i].get('status', 'active') == 'active'}
    requested = {quotes[i] for i in required_ids if i in quotes}
    expected = Counter(quotes.values())
    # Raw view counts are an upper bound. Avoid treating uncertain multi-view
    # correspondence as a segmentation miss.
    observed = Counter(row['scene_quote'] for row in observation.candidates)
    repeated = {q for q in requested if expected[q] > 1 and observed[q] >= expected[q]}
    if repeated:
        from .current_instances import group_current_candidates
        groups, _ = group_current_candidates(observation, head_view, retain_confirmed_views=True)
        for quote in repeated:
            observed[quote] = 0
        for group in groups:
            q = observation.candidates[group.candidate_indices[0]]['scene_quote']
            if q in repeated:
                observed[q] += 1
    missing = {q for q in requested if observed[q] < expected[q]}
    if capture is not None:
        for identifier in required_ids & quotes.keys():
            quote = quotes[identifier]
            dated = reference['identity_references'][identifier]
            entity = reference['entities'][identifier]
            measurement = dated_measurement(entity, dated)
            if measurement is None:
                continue
            window = release_search_window(capture, identifier, entity, dated, np.linalg.norm(measurement[1]))
            if window is None:
                continue
            delivery = last_delivery(entity)
            receipt = delivery[1] if delivery else {}
            polygon = (receipt.get('placement_region') or {}).get('polygon_world_xy_m')
            for row in observation.candidates:
                if row['scene_quote'] != quote:
                    continue
                points = row['points']
                plausible = in_release_window(points, window)
                if receipt.get('source') == 'bound_container_release' and polygon is not None:
                    # The object can slide to the far side of the measured container.
                    above_floor = (points[:, 2] >= window[2]) & (points[:, 2] <= window[3])
                    plausible |= above_floor & region_contains_xy(points[:, :2], polygon)
                if np.count_nonzero(plausible) >= MINIMUM_DEPTH_POINTS:
                    break
            else:
                # This requests retrieval help only. Decisions determines the identity.
                missing.add(quote)
    return [s for s in subjects if s.scene_quote in missing]


def eligible_box_candidate(row, reference):
    """Discard a returned mask of delivered contents before any instance association."""
    if row['kind'] != 'object':
        return True
    points = np.asarray(row['points'])
    if not len(points):
        return False
    center = np.median(points, axis=0)
    for receipt in reference['completed_box_regions']:
        region = receipt.get('placement_region') or {}
        bounds = receipt.get('container_geometry') or {}
        if not region.get('polygon_world_xy_m') or not bounds.get('minimum_world_m') or not bounds.get('maximum_world_m'):
            continue
        height = (receipt.get('release_endpoint') or {}).get('object_height_m', 0.)
        if (center[2] < bounds['minimum_world_m'][2] or center[2] > bounds['maximum_world_m'][2] + height
                or not region_contains_xy([center[:2]], region['polygon_world_xy_m'])[0]):
            continue
        return False
    return True


def collect_candidates(capture, declared_objects, segment_query, *, inventory=(), proposal_observation_id=None,
                       reference=None, initial_probe_quotes=(), current_inventory=None):
    views = capture['views']
    if not views or not declared_objects and not (reference or {}).get('geometry_only'):
        raise ValueError('declared_subjects_and_rgbd_views_required')
    first = capture['observation_id'] == proposal_observation_id
    proposals = inventory if first else current_inventory or ()
    valid = {c: v['valid_depth'] & np.isfinite(v['depth_m']) & (v['depth_m'] > 0) for c, v in views.items()}
    attempts, candidates, overlaps = [], [], []
    if not first and declared_objects:
        provenance = reference or {}
        if (provenance.get('temporal_box_frame') != (capture['generation'], capture['observation_id'])
                or not {s.scene_quote for s in declared_objects} <= set(provenance.get('temporal_box_quotes', ()))):
            raise ValueError('temporal_responses_boxes_required_for_this_frame')
    for subject in declared_objects:
        quote = subject.scene_quote
        hint = {'scene_quote': quote, 'kind': subject.kind, 'color': subject.color, 'asset_id': subject.asset_id,
                'prompt': with_declared_color(subject.segmentation_prompt, subject.color),
                'declared_count': subject.declared_count if first else None}
        boxes = {c: [p for p in proposals if p.camera_id == c and p.scene_quote == quote and p.bbox] for c in views}
        before = len(candidates)
        for camera, view in views.items():
            if subject.kind == 'table' and camera != '3':
                continue
            if first and not boxes[camera] and quote not in initial_probe_quotes:
                continue
            prompts = boxes[camera]
            if first and not prompts and quote in initial_probe_quotes:
                prompts = [None]
            found = mask_candidates(view, valid[camera], camera, hint, prompts, segment_query, capture, attempts)
            append_measured(candidates, overlaps, capture, camera, hint, found, boxes[camera])
        if any(row.get('sparse_depth') for row in candidates[before:]):
            candidates[before:] = corroborate_sparse_views(capture, candidates[before:], attempts)
            ids = {row['candidate_id'] for row in candidates}
            overlaps = [item for item in overlaps if item['candidate_id'] in ids]
        if first and len(candidates) == before and quote in initial_probe_quotes:
            raise InitialSubjectUnconfirmed(quote)
    if (reference or {}).get('completed_box_regions'):
        candidates = [row for row in candidates if eligible_box_candidate(row, reference)]
        kept = {row['candidate_id'] for row in candidates}
        overlaps = [overlap for overlap in overlaps if overlap['candidate_id'] in kept]
    candidates.sort(key=lambda row: row['candidate_id'])
    coverage = {}
    for c in views:
        explained = np.zeros_like(valid[c])
        for row in candidates:
            if row['camera_id'] == c:
                explained |= row['silhouette_mask']
        coverage[c] = {'valid_depth_pixels': int(valid[c].sum()), 'unexplained_depth_pixels': int((valid[c] & ~explained).sum()),
                       'absence_proven': False, 'occluded_space': 'unobserved'}
    return CandidateObservation(capture['observation_id'], capture['generation'], tuple(candidates),
                                tuple(attempts), tuple(overlaps), (), coverage)
