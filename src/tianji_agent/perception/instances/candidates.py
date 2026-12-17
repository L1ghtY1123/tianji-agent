"""Collect measured, camera-local candidates before cross-view association."""
import hashlib

import numpy as np
from scipy.ndimage import label

from .association_depth import MINIMUM_DEPTH_FRACTION, MINIMUM_DEPTH_POINTS, candidate_depth_evidence
from ..geometry.cameras import deproject_pixels
from ...task_graph.grounding import CandidateObservation, with_declared_color
from .observation_overlap import box_mask_metrics, mask_pair_metrics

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
            if not mask.any():
                continue
            sparse = count < MINIMUM_DEPTH_POINTS or count < MINIMUM_DEPTH_FRACTION * mask.sum()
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


def append_measured(candidates, overlaps, capture, camera, hint, found, proposals=()):
    view = capture['views'][camera]
    quote = hint['scene_quote']
    for row in found:
        if len(candidates) >= MAX_CANDIDATES:
            raise ValueError('scene_evidence_budget_exceeded')
        mask = row['mask']
        stamp = hashlib.sha256(row['silhouette_mask'].tobytes()).hexdigest()
        rows, columns = np.nonzero(mask)
        points = deproject_pixels(view, rows, columns)
        candidate = {**row, 'candidate_id': capture['observation_id'] + ':' + camera + ':' + stamp[:16],
            'camera_id': camera, 'observation_id': capture['observation_id'], 'generation': capture['generation'],
            'calibration_id': view.get('calibration_id'), 'view': view, 'mask_sha256': stamp, 'points': points,
            'raw_identity_mask': row['silhouette_mask'], 'pixels': view['rgb'][rows, columns],
            'pixels_rc': np.column_stack((rows, columns)), 'query_prompts': [row['prompt']],
            'kind': hint['kind'], 'color': hint['color'], 'retrieval_hypotheses': [hint], 'scene_quote': quote,
            'physical_kind': hint['kind'],
            'physical_kind_evidence': {'source': 'declared_subject_with_measured_sam3_mask', 'scene_quote': quote}}
        candidate['depth_evidence'] = candidate_depth_evidence(capture, candidate)
        candidates.append(candidate)
        for prop in proposals:
            overlaps.append({'proposal_id': prop.proposal_id, 'candidate_id': candidate['candidate_id'],
                'camera_id': camera, 'observation_id': capture['observation_id'], 'bbox': prop.bbox,
                **box_mask_metrics(prop.bbox, row['silhouette_mask'])})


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
        for camera, view in views.items():
            found = mask_candidates(view, valid[camera], camera, hint, boxes[camera], segment_query, capture, attempts)
            append_measured(candidates, overlaps, capture, camera, hint, found, boxes[camera])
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
