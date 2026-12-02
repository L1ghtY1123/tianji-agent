"""Associate current measured subjects with permanent instance memory."""
import hashlib
import math
from copy import deepcopy

import numpy as np

from .visual_api import VisualDecisionError


def image_part(rgb):
    from .raw_visual_input import image_part as encode
    return encode(rgb)


def mask_box(mask):
    rows, cols = np.nonzero(mask)
    if not len(rows):
        raise VisualDecisionError('visual_candidate_empty_mask')
    height, width = mask.shape
    return [float(cols.min()/width), float(rows.min()/height),
            float((cols.max()+1)/width), float((rows.max()+1)/height)]


def array_stamp(value):
    array = np.ascontiguousarray(value)
    return {'sha256': hashlib.sha256(array.tobytes()).hexdigest(),
            'shape': list(array.shape), 'dtype': array.dtype.str}


def reference_content(reference, *, current_capture=None, per_instance=False):
    from .raw_visual_input import reference_content as raw_reference
    return raw_reference(reference, current_capture=current_capture)


def valid_placement_region(record):
    region = record.get('placement_region') or {}
    if not record.get('region_id') or not region.get('layout_revision'):
        return False
    try:
        polygon = np.asarray(region.get('polygon_world_xy_m'), dtype=float)
        center = np.asarray(region.get('center_world_xy_m'), dtype=float)
        return (polygon.ndim == 2 and polygon.shape[1] == 2 and len(polygon) >= 3
                and np.isfinite(polygon).all() and center.shape == (2,) and np.isfinite(center).all()
                and math.isfinite(region.get('floor_z_m')))
    except (ValueError, TypeError):
        return False


def group_bound_surfaces(detections, entities, evidence):
    """Apply registrar-approved entity IDs to measured masks on this capture."""
    grouped, confirmed_surfaces = {}, []
    for detection in detections:
        identifier = detection['entity_id']
        kind = entities[identifier]['kind']
        if kind not in {'table', 'bin', 'marker'} and np.any(detection['mask']):
            for prior_name, prior_id, prior_detection in confirmed_surfaces:
                if (prior_id != identifier and prior_detection['camera_id'] == detection['camera_id']
                        and np.array_equal(prior_detection['mask'], detection['mask'])):
                    raise VisualDecisionError('visual_identity_conflict', evidence={
                        **evidence, 'camera_id': detection['camera_id'],
                        'candidate_ids': [prior_name, detection['candidate_id']], 'entity_ids': [prior_id, identifier],
                        'shared_pixel_count': int(np.count_nonzero(detection['mask'])),
                        'reason': 'identical_measured_surface_assigned_to_distinct_objects'})
            confirmed_surfaces.append((detection['candidate_id'], identifier, detection))
        entry = {**detection, 'entity_id': identifier, 'kind': kind,
                 'visual_membership': entities[identifier].get('visual_membership', 'unknown'),
                 'successful_prompts': [(detection['kind'], detection['prompt'])],
                 'identity_evidence': deepcopy(detection.get('identity_evidence', []))}
        by_camera = grouped.setdefault(identifier, {})
        camera = detection['camera_id']
        if camera in by_camera:
            raise VisualDecisionError('identity_unresolved_conflict', evidence={
                **evidence, 'entity_id': identifier, 'camera_id': camera,
                'reason': 'multiple_current_masks_for_one_permanent_id'})
        by_camera[camera] = entry
    groups = [list(cameras.values()) for cameras in grouped.values()]
    for group in groups:
        prompts = [item for entry in group for item in entry['successful_prompts']]
        prompt = next((text for kind, text in prompts if kind == group[0]['kind']), prompts[0][1])
        for entry in group:
            entry['prompt'] = prompt
    _assign_surface_pixels(groups)
    required = {key for key, entity in entities.items() if entity.get('kind') not in {'table', 'marker'}
                and entity.get('status') not in {'removed', 'consumed'}}
    coverage = {'source': evidence['source'], 'observation_id': evidence['observation_id'],
                'request_hash': evidence.get('request_hash'), 'purpose': 'associate_objects',
                'selection_rule': 'committed_instance_groups', 'association_digest': evidence['association_digest'],
                'required_entity_ids': sorted(required), 'accepted_entity_ids': sorted(grouped),
                'complete': required <= grouped.keys()}
    return {'groups': groups, 'identity_coverage': coverage, 'evidence': evidence}


def _assign_surface_pixels(groups):
    """One depth pixel represents one surface, never two entity geometries."""
    entries = [entry for group in groups for entry in group]
    original = [entry['mask'].copy() for entry in entries]
    for index, entry in enumerate(entries):
        remove = np.zeros_like(original[index])
        for other_index, other in enumerate(entries):
            if entry['entity_id'] == other['entity_id'] or entry['camera_id'] != other['camera_id']:
                continue
            # A box mask can cover its contents. Keep the confirmed workpiece
            # surface; discard shared pixels between two ordinary objects.
            if entry['kind'] != 'bin' and other['kind'] == 'bin':
                continue
            remove |= original[other_index]
        entry['mask'] = original[index] & ~remove
        entry['silhouette_mask'] = entry['silhouette_mask'] & ~remove
        rows, cols = np.asarray(entry['pixels_rc']).T
        keep = entry['mask'][rows, cols]
        for field in ('points', 'pixels', 'pixels_rc'):
            entry[field] = np.asarray(entry[field])[keep]
